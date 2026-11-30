"""Tensor checkpoints inside the isolated training process, never on the adapter."""

import hashlib
import os
from pathlib import Path

import torch

IDENTITY_KEYS = (
    "runId",
    "bundleId",
    "manifestId",
    "preparedManifestDigest",
    "codeDigest",
    "validationDigest",
)


def identity(request):
    return {key: request[key] for key in IDENTITY_KEYS}


def file_digest(path: Path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save_checkpoint(path, model, optimizer, epoch, request, best_model, best_dice):
    state = {
        "version": 1,
        "identity": identity(request),
        "parameters": request["parameters"],
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "best_model": best_model,
        "best_dice": best_dice,
    }
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return file_digest(path)


def load_checkpoint(path, model, optimizer, request, device):
    if (
        path.is_symlink()
        or path.stat().st_nlink != 1
        or not 0 < path.stat().st_size <= 2 * 1024**3
    ):
        raise ValueError("Unsafe or oversized checkpoint")
    # Explicit weights_only. Loading still happens only inside the sandbox.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state.get("version") != 1
        or state.get("identity") != identity(request)
        or state.get("parameters") != request["parameters"]
        or type(state.get("epoch")) is not int
        or not 0 <= state["epoch"] <= request["parameters"]["epochs"]
    ):
        raise ValueError("Checkpoint does not match the approved training plan")
    for values in (state["model"], state["best_model"]):
        if any(
            not torch.is_tensor(value) or not torch.isfinite(value).all()
            for value in values.values()
        ):
            raise ValueError("Invalid checkpoint weights")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    # Restore Adam moments on the selected execution device.
    for values in optimizer.state.values():
        for key, value in values.items():
            if torch.is_tensor(value) and key != "step":
                values[key] = value.to(device)
    torch.set_rng_state(state["rng"])
    if device.type == "cuda":
        if len(state["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("Checkpoint GPU random state is incompatible")
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state
