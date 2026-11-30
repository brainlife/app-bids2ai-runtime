"""Bounded per-case 2-D batches; subject partitions come only from the frozen manifest."""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch


def batches(prepared: Path, manifest: dict, split: str, batch_size: int, seed: int):
    cases = [
        case
        for case in manifest["selection"]["cohort"]["cases"]
        if case["split"] == split
    ]
    generator = np.random.default_rng(seed)
    if split == "train":
        generator.shuffle(cases)
    for case in cases:
        inspected = next(
            row
            for row in manifest["inspection"]["cases"]
            if row["peaksDatasetId"] == case["peaksDatasetId"]
        )
        files = inspected["files"]
        shape = files[0]["shape"]
        # Bound all arrays before loading; only one subject is resident at once.
        if (
            np.prod(shape[:3]) * (shape[3] * 8 + len(files) - 1 + 16)
            + batch_size * shape[0] * shape[1] * (shape[3] + len(files) - 1) * 8
            > 2 * 1024**3
        ):
            raise ValueError("A case exceeds the 2 GiB loading budget")
        peaks = nib.load(str(prepared / "inputs" / files[0]["path"])).get_fdata(
            dtype=np.float32
        )
        targets = np.empty((*shape[:3], len(files) - 1), dtype=np.uint8)
        for channel, item in enumerate(files[1:]):
            values = np.asanyarray(
                nib.load(str(prepared / "inputs" / item["path"])).dataobj
            )
            targets[:, :, :, channel] = values
        del values
        indices = np.arange(shape[2])
        if split == "train":
            generator.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
            selected = indices[offset : offset + batch_size]
            features = np.ascontiguousarray(
                peaks[:, :, selected, :].transpose(2, 3, 0, 1)
            )
            labels = np.ascontiguousarray(
                targets[:, :, selected, :].transpose(2, 3, 0, 1), dtype=np.float32
            )
            yield torch.from_numpy(features), torch.from_numpy(labels)
        del peaks, targets, features, labels
