"""Run a bounded synthetic GPU smoke check; not end-to-end or scientific acceptance."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from bids2ai_runtime import sandbox
from bids2ai_runtime.execution_files import copy_file, read_json, sandbox_permissions
from bids2ai_runtime.manifest import hash_file, safe_path

IMAGE_PATTERN = r"[a-zA-Z0-9./:_-]+@sha256:[a-f0-9]{64}"
ENVIRONMENT = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o600)


def validate_result(value, nonce):
    fields = {
        "version",
        "purpose",
        "nonce",
        "device",
        "torchVersion",
        "cudaVersion",
        "cudnnVersion",
        "driverVersion",
        "gpu",
        "inputShape",
        "outputShape",
        "lossBefore",
        "lossAfter",
        "gradientL1",
        "parameterDeltaL1",
        "peakAllocatedBytes",
    }
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or type(value["version"]) is not int
        or value["version"] != 1
        or value["purpose"] != "synthetic-cuda-forward-backward"
        or value["nonce"] != nonce
        or value["device"] != "cuda:0"
        or value["inputShape"] != [2, 9, 16, 16]
        or value["outputShape"] != [2, 61, 16, 16]
    ):
        raise ValueError("GPU probe identity, device or tensor shapes are invalid")
    for key in ("lossBefore", "lossAfter", "gradientL1", "parameterDeltaL1"):
        number = value[key]
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError(
                "GPU probe requires finite loss, gradients and parameter updates"
            )
    if (
        not isinstance(value["torchVersion"], str)
        or not re.fullmatch(
            r"2\.10\.0(?:\+[A-Za-z0-9._-]{1,64})?", value["torchVersion"]
        )
        or not isinstance(value["cudaVersion"], str)
        or not re.fullmatch(r"\d{1,2}\.\d{1,2}(?:\.\d{1,3})?", value["cudaVersion"])
        or not isinstance(value["driverVersion"], str)
        or not re.fullmatch(r"\d{1,4}(?:\.\d{1,4}){1,3}", value["driverVersion"])
        or (
            value["cudnnVersion"] is not None
            and (type(value["cudnnVersion"]) is not int or value["cudnnVersion"] <= 0)
        )
    ):
        raise ValueError("GPU probe software versions are missing or unsupported")
    gpu = value["gpu"]
    if (
        not isinstance(gpu, dict)
        or set(gpu) != {"name", "computeCapability", "totalMemoryBytes"}
        or not isinstance(gpu["name"], str)
        or not 1 <= len(gpu["name"]) <= 256
        or any(ord(character) < 32 for character in gpu["name"])
        or not isinstance(gpu["computeCapability"], list)
        or len(gpu["computeCapability"]) != 2
        or any(
            type(number) is not int or not 0 <= number <= 99
            for number in gpu["computeCapability"]
        )
        or gpu["computeCapability"][0] == 0
        or type(gpu["totalMemoryBytes"]) is not int
        or not 0 < gpu["totalMemoryBytes"] <= 2**50
        or type(value["peakAllocatedBytes"]) is not int
        or not 0
        < value["peakAllocatedBytes"]
        <= min(gpu["totalMemoryBytes"], 512 * 1024**2)
    ):
        raise ValueError("GPU probe device evidence is invalid")
    return value


def run_check(workspace, image, *, seconds=120):
    if not isinstance(image, str) or not re.fullmatch(IMAGE_PATTERN, image):
        raise ValueError(
            "Supply an explicit container image with an immutable SHA-256 digest"
        )
    if type(seconds) is not int or not 30 <= seconds <= 300:
        raise ValueError("GPU smoke execution must be limited to 30–300 seconds")
    workspace = Path(workspace)
    if (
        not workspace.is_absolute()
        or workspace.exists()
        or workspace.is_symlink()
        or any(character in str(workspace) for character in (",", "\r", "\n"))
    ):
        raise ValueError("Choose a fresh absolute smoke workspace directory")
    workspace = workspace.parent.resolve(strict=True) / workspace.name
    workspace.mkdir(mode=0o700)
    for name in ("code", "inputs", "outputs", "logs"):
        (workspace / name).mkdir(mode=0o700)
    nonce = uuid.uuid4().hex
    name = "bids2ai-" + nonce
    limits = sandbox.Limits(seconds=seconds, memory_mb=4096, cpus=2, log_bytes=1024**2)
    probe = workspace / "code/gpu_smoke_probe.py"
    copy_file(
        Path(__file__).with_name("gpu_smoke_probe.py"), probe, max_bytes=64 * 1024
    )
    probe_digest = hash_file(probe, max_bytes=64 * 1024)["sha256"]
    write_json(workspace / "inputs/request.json", {"version": 1, "nonce": nonce})
    sandbox_permissions(workspace)
    write_json(
        workspace / "sandbox-intent.json",
        {
            "version": 1,
            "purpose": "operator-gpu-smoke",
            "containerName": name,
            "image": image,
            "probeSha256": probe_digest,
            "limits": asdict(limits),
            "startedAt": datetime.now(UTC).isoformat(),
        },
    )
    inspected = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=ENVIRONMENT,
        timeout=10,
        check=False,
    )
    if inspected.returncode != 0 or not re.fullmatch(
        rb"sha256:[a-f0-9]{64}\s*", inspected.stdout
    ):
        raise RuntimeError(
            "The pinned image must already be installed locally; no image was pulled"
        )
    image_id = inspected.stdout.decode("ascii").strip()
    exit_code = sandbox.run(workspace, image, probe.name, limits, name=name, gpu=True)
    if exit_code != 0:
        raise RuntimeError(
            f"GPU smoke container exited with status {exit_code}; inspect its bounded log"
        )
    if hash_file(probe, max_bytes=64 * 1024)["sha256"] != probe_digest:
        raise ValueError("The trusted GPU probe source changed during execution")
    output_names = []
    with os.scandir(workspace / "outputs") as entries:
        for entry in entries:
            output_names.append(entry.name)
            if len(output_names) > 1:
                break
    if output_names != ["gpu-smoke.json"]:
        raise ValueError("GPU smoke did not produce its exact expected output")
    result_path = safe_path(workspace / "outputs", "gpu-smoke.json")
    result = validate_result(read_json(result_path, limit=16 * 1024), nonce)
    report = {
        "version": 1,
        "purpose": "operator-gpu-smoke",
        "status": "passed",
        "checkedAt": datetime.now(UTC).isoformat(),
        "image": {"requested": image, "localImageId": image_id},
        "containerName": name,
        "probeSha256": probe_digest,
        "resultSha256": hash_file(result_path, max_bytes=16 * 1024)["sha256"],
        "limits": asdict(limits),
        "result": result,
        "acceptance": {
            "syntheticCudaSmoke": True,
            "endToEnd": False,
            "scientific": False,
        },
    }
    write_json(workspace / "gpu-smoke-report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", required=True, help="Already installed repository@sha256:digest"
    )
    parser.add_argument(
        "--workspace", type=Path, required=True, help="Fresh absolute private directory"
    )
    parser.add_argument(
        "--seconds", type=int, default=120, help="GPU execution limit, 30–300 seconds"
    )
    args = parser.parse_args()
    try:
        result = run_check(args.workspace, args.image, seconds=args.seconds)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "report": str(args.workspace / "gpu-smoke-report.json"),
                    "endToEndAccepted": False,
                }
            )
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(
            2,
            f"GPU smoke failed: {error}\nKeep the workspace for inspection and container reconciliation.\n",
        )


if __name__ == "__main__":
    main()
