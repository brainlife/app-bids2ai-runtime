"""Known synthetic CUDA calculation, executed only inside the GPU sandbox."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path


def main():
    import torch

    request = json.loads(Path("/inputs/request.json").read_text())
    if (
        set(request) != {"version", "nonce"}
        or request["version"] != 1
        or not re.fullmatch(r"[a-f0-9]{32}", request["nonce"])
    ):
        raise ValueError("Invalid synthetic probe request")
    if torch.__version__.split("+")[0] != "2.10.0":
        raise RuntimeError("The reviewed runtime requires PyTorch 2.10.0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU is required")
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    model = torch.nn.Sequential(
        torch.nn.Conv2d(9, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 61, 1),
    ).cuda()
    inputs = torch.randn(2, 9, 16, 16, device="cuda")
    targets = torch.randint(0, 2, (2, 61, 16, 16), device="cuda").float()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    logits = model(inputs)
    if logits.shape != targets.shape or not torch.isfinite(logits).all().item():
        raise RuntimeError("CUDA forward output failed shape/finite checks")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError("CUDA loss is not finite")
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    if any(
        gradient is None
        or not gradient.is_cuda
        or not torch.isfinite(gradient).all().item()
        for gradient in gradients
    ):
        raise RuntimeError("CUDA backward gradients are missing or nonfinite")
    gradient_l1 = sum(gradient.abs().sum().item() for gradient in gradients)
    optimizer.step()
    delta_l1 = sum(
        (parameter.detach() - original).abs().sum().item()
        for parameter, original in zip(model.parameters(), before, strict=True)
    )
    with torch.no_grad():
        after = torch.nn.functional.binary_cross_entropy_with_logits(
            model(inputs), targets
        )
    if not torch.isfinite(after).item() or gradient_l1 <= 0 or delta_l1 <= 0:
        raise RuntimeError("CUDA optimizer update failed its finite/nonzero checks")
    torch.cuda.synchronize()
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
            "--id=0",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    ).stdout.strip()
    if not re.fullmatch(r"\d+(?:\.\d+){1,3}", driver):
        raise RuntimeError("Could not verify the NVIDIA driver version")
    properties = torch.cuda.get_device_properties(0)
    result = {
        "version": 1,
        "purpose": "synthetic-cuda-forward-backward",
        "nonce": request["nonce"],
        "device": "cuda:0",
        "torchVersion": str(torch.__version__),
        "cudaVersion": torch.version.cuda,
        "cudnnVersion": torch.backends.cudnn.version(),
        "driverVersion": driver,
        "gpu": {
            "name": properties.name,
            "computeCapability": list(torch.cuda.get_device_capability(0)),
            "totalMemoryBytes": properties.total_memory,
        },
        "inputShape": list(inputs.shape),
        "outputShape": list(logits.shape),
        "lossBefore": loss.item(),
        "lossAfter": after.item(),
        "gradientL1": gradient_l1,
        "parameterDeltaL1": delta_l1,
        "peakAllocatedBytes": torch.cuda.max_memory_allocated(),
    }
    output = Path("/outputs/gpu-smoke.json")
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    output.chmod(0o444)


if __name__ == "__main__":
    main()
