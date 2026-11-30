"""Trusted training loop. Invoke ONLY inside the generated-code sandbox.

The plugin supplies build_model(input_channels, output_channels). Data splits,
loss, evaluation and checkpoint semantics remain in this reviewed runtime.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
import shutil
import time
from pathlib import Path

import torch
from torch import nn

from .data_policy import digest
from .prepare_inputs import verify_prepared_inputs
from .training_checkpoint import file_digest, load_checkpoint, save_checkpoint
from .training_data import batches


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_model(code, channels, labels, device):
    module_spec = importlib.util.spec_from_file_location("generated_model", code)
    if module_spec is None or module_spec.loader is None:
        raise ValueError("Generated module cannot be loaded")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    model = module.build_model(input_channels=channels, output_channels=labels)
    if (
        not isinstance(model, nn.Module)
        or not 1 <= sum(p.numel() for p in model.parameters()) <= 20_000_000
    ):
        raise ValueError(
            "Generated model must have between 1 and 20 million parameters"
        )
    return model.to(device)


def output(model, features, targets):
    value = model(features)
    if (
        not torch.is_tensor(value)
        or value.shape != targets.shape
        or not torch.isfinite(value).all()
    ):
        raise ValueError(
            "Generated model must return finite logits with shape N, labels, H, W"
        )
    return value


class TrainingDeadline(TimeoutError):
    pass


def evaluate(model, prepared, manifest, split, settings, device, deadline=None):
    model.eval()
    loss_sum = elements = 0
    totals = torch.zeros(
        (3, len(manifest["dataPolicy"]["labelNames"])), dtype=torch.float64
    )
    with torch.no_grad():
        for features, targets in batches(
            prepared, manifest, split, settings["batchSize"], settings["seed"]
        ):
            if deadline is not None and time.monotonic() >= deadline:
                raise TrainingDeadline("The training budget ended during evaluation")
            features, targets = features.to(device), targets.to(device)
            logits = output(model, features, targets)
            loss_sum += float(
                nn.functional.binary_cross_entropy_with_logits(
                    logits, targets, reduction="sum"
                )
            )
            elements += targets.numel()
            prediction, truth = logits > 0, targets > 0
            totals[0] += (prediction & truth).sum((0, 2, 3)).cpu()
            totals[1] += prediction.sum((0, 2, 3)).cpu()
            totals[2] += truth.sum((0, 2, 3)).cpu()
    if not elements:
        raise ValueError("An evaluation partition is empty")
    denominator = totals[1] + totals[2]
    dice = torch.where(denominator > 0, 2 * totals[0] / denominator.clamp_min(1), 1)
    return {
        "loss": loss_sum / elements,
        "dice_macro": float(dice.mean()),
        **{
            f"dice_{label}": float(value)
            for label, value in zip(manifest["dataPolicy"]["labelNames"], dice)
        },
    }


def validate_request(request):
    for key in ("bundleId", "manifestId", "preparedManifestDigest", "codeDigest"):
        if not isinstance(request.get(key), str) or not re.fullmatch(
            r"[a-f0-9]{64}", request[key]
        ):
            raise ValueError("Missing immutable runtime identity")
    settings = request["parameters"]
    if set(settings) != {"seed", "epochs", "batchSize", "learningRate"}:
        raise ValueError("Unsupported training parameters")
    for key, maximum in (("seed", 2**31 - 1), ("epochs", 1000), ("batchSize", 256)):
        if (
            type(settings[key]) is not int
            or not (0 if key == "seed" else 1) <= settings[key] <= maximum
        ):
            raise ValueError("Training parameter exceeds its bounds")
    if (
        type(settings["learningRate"]) not in (int, float)
        or not 0 < settings["learningRate"] <= 1
    ):
        raise ValueError("Invalid learning rate")
    if type(request.get("seconds")) is not int or not 1 <= request["seconds"] <= 86400:
        raise ValueError("A bounded runtime is required")
    return settings


def run(
    stage: str,
    code: Path,
    prepared: Path,
    output_dir: Path,
    request: dict,
    resume: Path | None = None,
):
    settings = validate_request(request)
    deadline = time.monotonic() + request["seconds"]
    if stage not in ("validate", "train") or file_digest(code) != request["codeDigest"]:
        raise ValueError("Generated code does not match the approved digest")
    manifest = json.loads((prepared / "manifest.json").read_text())
    verify_prepared_inputs(
        prepared / "inputs",
        manifest,
        expected_sha256=request["preparedManifestDigest"],
        intended_use="training",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Runtime outputs must be fresh")
    if request.get("requireGpu") is True and not torch.cuda.is_available():
        raise ValueError("The pinned GPU runtime has no available CUDA device")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(settings["seed"])
    torch.use_deterministic_algorithms(True)
    model = load_model(
        code,
        manifest["dataPolicy"]["expectedChannels"],
        len(manifest["dataPolicy"]["labelNames"]),
        device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learningRate"])
    if stage == "validate":
        features, targets = next(
            batches(
                prepared, manifest, "train", settings["batchSize"], settings["seed"]
            )
        )
        logits = output(model, features.to(device), targets.to(device))
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets.to(device)
        )
        if not torch.isfinite(loss):
            raise ValueError("Generated model produced a nonfinite loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        if not gradients or any(
            g is None or not torch.isfinite(g).all() for g in gradients
        ):
            raise ValueError("Generated model has missing or nonfinite gradients")
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Generated model update produced nonfinite weights")
        report = {
            "version": 1,
            "kind": "generated-model-validation",
            "identity": {
                key: request[key]
                for key in (
                    "runId",
                    "bundleId",
                    "manifestId",
                    "preparedManifestDigest",
                    "codeDigest",
                )
            },
            "parameters": settings,
            "parameterCount": sum(p.numel() for p in model.parameters()),
            "labelCount": len(manifest["dataPolicy"]["labelNames"]),
            "loss": float(loss.detach()),
        }
        report["sha256"] = digest(report)
        write_json(output_dir / "validation.json", report)
        shutil.copyfile(code, output_dir / "plugin.py")
        return report
    if (
        not isinstance(request.get("validationDigest"), str)
        or len(request["validationDigest"]) != 64
    ):
        raise ValueError("Training requires the approved validation digest")
    epoch, best_dice = 0, -1.0
    best_model = copy.deepcopy(model.state_dict())
    if resume is not None:
        state = load_checkpoint(resume, model, optimizer, request, device)
        epoch, best_dice, best_model = (
            state["epoch"],
            state["best_dice"],
            state["best_model"],
        )
    checkpoint = output_dir / "checkpoint.pt"
    checkpoint_digest = save_checkpoint(
        checkpoint, model, optimizer, epoch, request, best_model, best_dice
    )
    interrupted = False
    while epoch < settings["epochs"]:
        # A checkpoint represents the next complete epoch. A timeout within an
        # epoch retains the prior complete checkpoint; its data order is deterministic.
        model.train()
        for features, targets in batches(
            prepared, manifest, "train", settings["batchSize"], settings["seed"] + epoch
        ):
            if time.monotonic() >= deadline:
                interrupted = True
                break
            optimizer.zero_grad(set_to_none=True)
            logits = output(model, features.to(device), targets.to(device))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, targets.to(device)
            )
            if not torch.isfinite(loss):
                raise ValueError("Training produced a nonfinite loss")
            loss.backward()
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in model.parameters()
            ):
                raise ValueError("Training produced nonfinite gradients")
            optimizer.step()
        if interrupted:
            break
        try:
            scores = evaluate(
                model, prepared, manifest, "validation", settings, device, deadline
            )
        except TrainingDeadline:
            interrupted = True
            break
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("Evaluation produced nonfinite metrics")
        if scores["dice_macro"] > best_dice:
            best_dice = scores["dice_macro"]
            best_model = copy.deepcopy(model.state_dict())
        epoch += 1
        checkpoint_digest = save_checkpoint(
            checkpoint, model, optimizer, epoch, request, best_model, best_dice
        )
    metrics = {"completed_epochs": epoch}
    if not interrupted:
        model.load_state_dict(best_model)
        try:
            scores = evaluate(
                model, prepared, manifest, "test", settings, device, deadline
            )
            metrics.update(
                {
                    **{f"test_{key}": value for key, value in scores.items()},
                    "best_validation_dice_macro": best_dice,
                }
            )
        except TrainingDeadline:
            interrupted = True
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Training produced invalid metrics")
    shutil.copyfile(code, output_dir / "plugin.py")
    shutil.copyfile(prepared / "manifest.json", output_dir / "manifest.json")
    write_json(output_dir / "training_config.json", request)
    write_json(output_dir / "metrics.json", metrics)
    (output_dir / "report.md").write_text(
        "# Pilot training result\n\n"
        + (
            "Interrupted; a compatible checkpoint was preserved."
            if interrupted
            else "Completed. Scientific review remains required."
        )
        + "\n\n"
        + json.dumps(metrics, indent=2)
        + "\n"
    )
    kinds = {
        "plugin.py": "code",
        "checkpoint.pt": "checkpoint",
        "manifest.json": "manifest",
        "metrics.json": "metrics",
        "report.md": "report",
        "training_config.json": "code",
    }
    write_json(
        output_dir / "artifacts.json",
        {
            "status": "complete" if not interrupted else "interrupted",
            "artifacts": [{"path": path, "kind": kind} for path, kind in kinds.items()],
        },
    )
    result = {
        "outcome": "interrupted" if interrupted else "complete",
        "metrics": {
            key: value
            for key, value in metrics.items()
            if key
            in (
                "completed_epochs",
                "test_loss",
                "test_dice_macro",
                "best_validation_dice_macro",
            )
        },
        "checkpointDigest": checkpoint_digest,
    }
    write_json(output_dir / "runtime-result.json", result)
    return result


def main():
    if not Path("/.dockerenv").is_file():
        raise RuntimeError(
            "Generated model execution requires the isolated Docker runtime"
        )
    request = json.loads(Path("/code/request.json").read_text())
    resume = Path("/inputs/resume/checkpoint.pt")
    run(
        request["stage"],
        Path("/code/plugin.py"),
        Path("/inputs/prepared"),
        Path("/outputs"),
        request,
        resume if request["stage"] == "train" and resume.exists() else None,
    )


if __name__ == "__main__":
    main()
