"""Execution boundary for generated Python on the dedicated JS2 host.

The trusted adapter calls this outside the container. Inputs, code, and output
directories must already be staged in an isolated, quota-limited workspace.
This does not launch the upstream agent or grant a container storage credentials.
"""

from __future__ import annotations

import os
import re
import selectors
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Limits:
    seconds: int = 3600
    memory_mb: int = 16384
    cpus: int = 4
    log_bytes: int = 64 * 1024 * 1024

    def validate(self) -> None:
        for value, minimum, maximum in (
            (self.seconds, 1, 86400),
            (self.memory_mb, 256, 262144),
            (self.cpus, 1, 64),
            (self.log_bytes, 1024, 1024 * 1024 * 1024),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("Invalid execution limit")


def workspace_directory(workspace: Path, name: str) -> Path:
    root = workspace.resolve(strict=True)
    candidate = workspace / name
    if candidate.is_symlink() or candidate.resolve(strict=True) != root / name:
        raise ValueError("Workspace mount must be a direct directory")
    if not candidate.is_dir() or any(c in str(candidate) for c in (",", "\n", "\r")):
        raise ValueError("Invalid workspace directory")
    return candidate.resolve()


def command(
    workspace: Path,
    image: str,
    script: str,
    limits: Limits,
    name: str,
    gpu: bool = False,
) -> list[str]:
    limits.validate()
    if not re.fullmatch(r"[a-zA-Z0-9./:_-]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("A pinned container image digest is required")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.py", script):
        raise ValueError("Use a Python entrypoint directly inside the code directory")
    if not re.fullmatch(r"bids2ai-[a-f0-9]{32}", name):
        raise ValueError("Invalid container identity")
    mounts = {
        key: workspace_directory(workspace, key)
        for key in ("code", "inputs", "outputs")
    }
    entry = mounts["code"] / script
    if entry.is_symlink() or not entry.is_file():
        raise ValueError("Entrypoint is missing or a symbolic link")
    args = [
        "docker",
        "create",
        "--pull=never",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--user",
        "65532:65532",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "256",
        "--memory",
        f"{limits.memory_mb}m",
        "--memory-swap",
        f"{limits.memory_mb}m",
        "--cpus",
        str(limits.cpus),
        "--log-driver",
        "none",
        "--workdir",
        "/outputs",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=1073741824,mode=1777",
        "--env",
        "HOME=/tmp",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONUNBUFFERED=1",
        "--env",
        "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "--env",
        "CUDA_VISIBLE_DEVICES=0" if gpu else "CUDA_VISIBLE_DEVICES=",
    ]
    for key, path in mounts.items():
        args += [
            "--mount",
            f"type=bind,src={path},dst=/{key}"
            + (",readonly" if key != "outputs" else ""),
        ]
    if gpu:
        args += ["--gpus", "device=0"]
    return args + ["--entrypoint", "python", image, f"/code/{script}"]


def run(
    workspace: Path,
    image: str,
    script: str,
    limits: Limits,
    *,
    name: str,
    gpu: bool = False,
) -> int:
    """Run once, bounding streamed logs and runtime; never retry training here.

    Keep the workspace when this fails. A trusted worker decides recovery using
    its Mongo lease and stored task identity. Logs are files for later archiving.
    """
    # The caller persists this identity before launch and reconciles it after
    # process death. A new random name here would make an orphan invisible.
    args = command(workspace, image, script, limits, name, gpu)
    logs = workspace_directory(workspace, "logs")
    # Do not inherit Brainlife, Mongo, provider, cloud, or Docker connection keys.
    environment = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    log_path = logs / f"{name}.log"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(log_path, flags, 0o600), "wb") as output:
        # Creating separately establishes ownership. A duplicate name must not
        # let this caller's cleanup kill another worker's existing container.
        try:
            created = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=environment,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise RuntimeError(
                f"Container {name} creation is uncertain; reconcile before retrying"
            ) from None
        if created.returncode != 0:
            raise RuntimeError(
                f"Container {name} could not be created; reconcile before retrying"
            )
        if not re.fullmatch(rb"[a-f0-9]{64}\s*", created.stdout):
            raise RuntimeError(
                f"Container {name} creation identity is uncertain; reconcile before retrying"
            )
        container_id = created.stdout.decode("ascii").strip()
        # Names can be reused by recovery. A stale caller may only stop the
        # immutable container it created, never a replacement with the same name.
        try:
            process = subprocess.Popen(
                ["docker", "start", "--attach", container_id],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=environment,
                start_new_session=True,
            )
        except OSError:
            raise RuntimeError(
                f"Container {name} was created but requires reconciliation before starting"
            ) from None
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline, written = time.monotonic() + limits.seconds, 0
        try:
            while selector.get_map():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Sandbox exceeded its execution limit")
                for key, _ in selector.select(
                    timeout=min(1, max(0, deadline - time.monotonic()))
                ):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if written + len(chunk) > limits.log_bytes:
                        raise RuntimeError("Sandbox exceeded its log limit")
                    output.write(chunk)
                    written += len(chunk)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Sandbox exceeded its execution limit")
            attached = process.wait(timeout=remaining)
            if attached != 0:
                return attached
            # Read the container's exit status explicitly; attachment success
            # alone must not be interpreted as successful model execution.
            finished = subprocess.run(
                ["docker", "wait", container_id],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=max(1, deadline - time.monotonic()),
                check=False,
            )
            if finished.returncode != 0 or not re.fullmatch(
                rb"\d{1,3}\s*", finished.stdout
            ):
                raise RuntimeError(
                    f"Container {name} exit status could not be verified"
                )
            exit_code = int(finished.stdout)
            if exit_code > 255:
                raise RuntimeError(f"Container {name} returned an invalid exit status")
            return exit_code
        finally:
            selector.close()
            # Killing only the CLI leaves the container running in the daemon.
            cleanup_failed = False
            try:
                cleanup = subprocess.run(
                    ["docker", "rm", "--force", container_id],
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
                cleanup_failed = cleanup.returncode != 0
            except (OSError, subprocess.TimeoutExpired):
                cleanup_failed = True
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
                process.stdout.close()
            if cleanup_failed:
                raise RuntimeError(
                    f"Container {name} requires reconciliation before the GPU slot can be reused"
                )
