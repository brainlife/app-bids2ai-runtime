"""Audit staged peaks/masks without loading complete images into memory.

Geometry and finite/binary values are necessary checks, not proof of anatomical
alignment or correct peak-vector conventions. A model recipe must approve those
conventions and tract-label order before training can be approved.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

if __package__:
    from .cohort import PROJECT, build_cohort
    from .manifest import (
        freeze_manifest,
        hash_file,
        safe_path,
        signature,
        write_manifest,
    )
else:
    from cohort import PROJECT, build_cohort
    from manifest import (
        freeze_manifest,
        hash_file,
        safe_path,
        signature,
        write_manifest,
    )


@dataclass(frozen=True)
class InputContract:
    expected_channels: int
    expected_orientation: str | None = None
    label_names: tuple[str, ...] | None = None
    spatial_unit: str = "mm"
    affine_tolerance: float = 1e-4
    chunk_bytes: int = 8 * 1024 * 1024
    max_file_bytes: int = 16 * 1024**3
    max_spatial_voxels: int = 512**3

    def validate(self) -> None:
        if (
            type(self.expected_channels) is not int
            or not 1 <= self.expected_channels <= 64
        ):
            raise ValueError(
                "Declare the channel count required by the selected model recipe"
            )
        if self.expected_orientation is not None and (
            not isinstance(self.expected_orientation, str)
            or len(self.expected_orientation) != 3
            or {
                next(
                    (
                        index
                        for index, pair in enumerate(("LR", "PA", "IS"))
                        if char in pair
                    ),
                    -1,
                )
                for char in self.expected_orientation
            }
            != {0, 1, 2}
        ):
            raise ValueError(
                "Expected orientation must name three distinct anatomical axes"
            )
        if self.spatial_unit not in ("mm", "meter", "micron"):
            raise ValueError("Declare the model recipe's spatial unit")
        if (
            type(self.affine_tolerance) not in (int, float)
            or not math.isfinite(self.affine_tolerance)
            or not 0 < self.affine_tolerance <= 0.01
        ):
            raise ValueError("Use a small finite affine comparison tolerance")
        for value, minimum, maximum in (
            (self.chunk_bytes, 1024, 64 * 1024**2),
            (self.max_file_bytes, 1, 128 * 1024**3),
            (self.max_spatial_voxels, 1, 1024**3),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("Invalid inspection resource limit")
        if self.label_names is not None and (
            not isinstance(self.label_names, tuple)
            or not 1 <= len(self.label_names) <= 256
            or any(
                not isinstance(label, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", label)
                for label in self.label_names
            )
            or len(set(self.label_names)) != len(self.label_names)
        ):
            raise ValueError("Declare unique tract labels in model output order")


def _header(path: Path, contract: InputContract, *, mask: bool):
    # nib.load also reads header extensions. Bound the offset before asking it
    # to parse extensions so a compressed input cannot request a giant allocation.
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as source:
        block = source.read(544)
    if len(block) < 348:
        raise ValueError("NIfTI header is truncated")
    if (
        int.from_bytes(block[:4], "little") == 348
        or int.from_bytes(block[:4], "big") == 348
    ):
        header = nib.Nifti1Header(block[:348], check=True)
        minimum, magic = 352, b"n+1"
    elif len(block) >= 540 and (
        int.from_bytes(block[:4], "little") == 540
        or int.from_bytes(block[:4], "big") == 540
    ):
        header = nib.Nifti2Header(block[:540], check=True)
        minimum, magic = 544, b"n+2"
    else:
        raise ValueError("Only single-file NIfTI-1 and NIfTI-2 inputs are supported")
    if (
        not bytes(header["magic"]).startswith(magic)
        or not minimum <= header.get_data_offset() <= 65536
    ):
        raise ValueError("NIfTI data offset or extension size is unsupported")
    shape = header.get_data_shape()
    if (
        (mask and len(shape) != 3)
        or (not mask and (len(shape) != 4 or shape[3] != contract.expected_channels))
        or any(size < 1 for size in shape)
        or math.prod(shape[:3]) > contract.max_spatial_voxels
    ):
        raise ValueError("NIfTI dimensions do not match the selected input contract")
    if (
        header.get_data_dtype().kind not in "biuf"
        or header.get_data_dtype().itemsize > 8
    ):
        raise ValueError("NIfTI values must use a real numeric datatype")
    return header


def _blocks(shape: tuple[int, ...], chunk_bytes: int):
    # Budget for a scaled float64 array plus temporary finite/binary predicates.
    elements = chunk_bytes // 32
    width = min(shape[0], elements)
    height = min(shape[1], max(1, elements // width))
    depth = min(shape[2], max(1, elements // (width * height)))
    channels = range(shape[3]) if len(shape) == 4 else (None,)
    for channel in channels:
        for z in range(0, shape[2], depth):
            for y in range(0, shape[1], height):
                for x in range(0, shape[0], width):
                    selection = (
                        slice(x, min(x + width, shape[0])),
                        slice(y, min(y + height, shape[1])),
                        slice(z, min(z + depth, shape[2])),
                    )
                    yield selection + ((channel,) if channel is not None else ())


def open_image(
    root: Path,
    relative: str,
    contract: InputContract,
    *,
    mask: bool,
    allow_unknown_unit: bool = False,
):
    """Open a bounded header and validate geometry without accepting pixel values."""
    path = safe_path(root, relative)
    before = signature(path)
    if not 0 < before[2] <= contract.max_file_bytes:
        raise ValueError("Input file is empty or oversized")
    _header(path, contract, mask=mask)
    image = nib.load(str(path), mmap=False, keep_file_open=True)
    affine = image.affine
    if (
        not np.isfinite(affine).all()
        or not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or abs(np.linalg.det(affine[:3, :3])) < 1e-12
    ):
        raise ValueError("NIfTI affine must be finite and invertible")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if not qcode and not scode:
        raise ValueError(
            "A coded spatial transform is required; fallback orientation is ambiguous"
        )
    if (
        qcode
        and scode
        and not np.allclose(qform, sform, atol=contract.affine_tolerance, rtol=0)
    ):
        raise ValueError("NIfTI qform and sform disagree")
    unit = image.header.get_xyzt_units()[0]
    if unit != contract.spatial_unit and not (allow_unknown_unit and unit == "unknown"):
        raise ValueError("NIfTI spatial units differ from the input contract")
    axes = nib.aff2axcodes(affine)
    if None in axes or (
        contract.expected_orientation is not None
        and "".join(axes) != contract.expected_orientation
    ):
        raise ValueError("NIfTI orientation differs from the input contract")
    zooms = nib.affines.voxel_sizes(affine)
    if not np.allclose(
        zooms, image.header.get_zooms()[:3], atol=contract.affine_tolerance, rtol=1e-5
    ):
        raise ValueError("NIfTI voxel spacing disagrees with its affine")
    geometry = {
        "path": relative,
        "shape": list(image.shape),
        "dtype": str(image.get_data_dtype()),
        "affine": affine.tolist(),
        "voxelSizes": zooms.tolist(),
        "orientation": "".join(axes),
        "spatialUnit": unit,
        "qformCode": int(qcode),
        "sformCode": int(scode),
    }
    return image, geometry, before


def _inspect_image(
    root: Path, relative: str, contract: InputContract, *, mask: bool
) -> dict:
    image, geometry, before = open_image(root, relative, contract, mask=mask)
    nonzero, minimum, maximum = 0, math.inf, -math.inf
    for selection in _blocks(image.shape, contract.chunk_bytes):
        values = np.asanyarray(image.dataobj[selection])
        if not np.isfinite(values).all():
            raise ValueError("NIfTI data contain nonfinite values")
        if mask and not np.logical_or(values == 0, values == 1).all():
            raise ValueError(
                "Tract masks must contain only binary values after NIfTI scaling"
            )
        nonzero += int(np.count_nonzero(values))
        minimum, maximum = (
            min(minimum, float(values.min())),
            max(maximum, float(values.max())),
        )
    result = {
        **geometry,
        "nonzeroValues": nonzero,
        "minimum": minimum,
        "maximum": maximum,
    }
    result.update(
        hash_file(
            safe_path(root, relative),
            max_bytes=contract.max_file_bytes,
            expected_signature=before,
        )
    )
    return result


def inspect_case(
    inputs: Path, peaks_id: str, masks_id: str, contract: InputContract
) -> dict:
    """Validate one metadata-paired case; usable before the ten-subject train gate."""
    contract.validate()
    if (
        any(
            not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{24}", value)
            for value in (peaks_id, masks_id)
        )
        or peaks_id == masks_id
    ):
        raise ValueError("Two distinct dataset IDs are required")
    peaks = _inspect_image(inputs, f"{peaks_id}/peaks.nii.gz", contract, mask=False)
    directory = safe_path(inputs, f"{masks_id}/masks", directory=True)
    labels = {}
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= 256:
                raise ValueError("Too many tract mask files")
            match = re.fullmatch(
                r"([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\.nii(?:\.gz)?", entry.name
            )
            if (
                not match
                or not entry.is_file(follow_symlinks=False)
                or match[1] in labels
            ):
                raise ValueError(
                    "Masks must have unique tract-label filenames and no links or subdirectories"
                )
            labels[match[1]] = entry.name
    order = contract.label_names or tuple(sorted(labels))
    if not labels or set(order) != set(labels):
        raise ValueError("Tract label filenames differ from the input contract")
    files = [{**peaks, "kind": "peaks"}]
    for label in order:
        mask = _inspect_image(
            inputs, f"{masks_id}/masks/{labels[label]}", contract, mask=True
        )
        if (
            mask["shape"] != peaks["shape"][:3]
            or mask["orientation"] != peaks["orientation"]
            or not np.allclose(
                mask["affine"], peaks["affine"], atol=contract.affine_tolerance, rtol=0
            )
        ):
            raise ValueError("Peaks and tract masks must occupy the same voxel grid")
        files.append({**mask, "kind": "tract-mask", "label": label})
    return {
        "peaksDatasetId": peaks_id,
        "tractMasksDatasetId": masks_id,
        "labelNames": list(order),
        "files": files,
    }


def inspect_cohort(inputs: Path, cohort: dict, contract: InputContract) -> dict:
    if (
        cohort.get("projectId") != PROJECT
        or not isinstance(cohort.get("cases"), list)
        or not 1 <= len(cohort["cases"]) <= 250
    ):
        raise ValueError("A bounded pilot cohort is required")
    cases, labels = [], contract.label_names
    for case in cohort["cases"]:
        audited = inspect_case(
            inputs, case["peaksDatasetId"], case["tractMasksDatasetId"], contract
        )
        if labels is None:
            labels = tuple(audited["labelNames"])
        if tuple(audited["labelNames"]) != labels:
            raise ValueError(
                "All cases must contain the same tract labels in the same order"
            )
        cases.append(audited)
    return {
        "version": 1,
        "projectId": PROJECT,
        "candidate": "tractseg2d",
        "expectedChannels": contract.expected_channels,
        "expectedOrientation": contract.expected_orientation,
        "spatialUnit": contract.spatial_unit,
        "affineTolerance": contract.affine_tolerance,
        "labelNames": list(labels),
        "labelOrderSource": "contract"
        if contract.label_names is not None
        else "filenames",
        "modelReviewRequired": [
            "Peak vector coordinate and channel conventions",
            "Anatomical alignment and tract-label semantics",
        ],
        "cases": cases,
    }


def _json_file(path: Path):
    with path.open("rb") as source:
        data = source.read(2 * 1024**2 + 1)
    if len(data) > 2 * 1024**2:
        raise ValueError("Metadata JSON exceeds 2 MiB")
    return json.loads(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("case", "cohort"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--channels", type=int, required=True)
    parser.add_argument(
        "--orientation", help="Only set when required by the reviewed model recipe"
    )
    parser.add_argument(
        "--labels", type=Path, help="JSON array of tract labels in model output order"
    )
    parser.add_argument("--peaks-dataset")
    parser.add_argument("--masks-dataset")
    parser.add_argument(
        "--datasets",
        type=Path,
        help="Sanitized dataset metadata snapshot for cohort mode",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        names = _json_file(args.labels) if args.labels else None
        if names is not None and not isinstance(names, list):
            raise ValueError("Labels must be a JSON array")
        contract = InputContract(
            args.channels, args.orientation, tuple(names) if names is not None else None
        )
        if args.mode == "case":
            value = {
                "version": 1,
                "purpose": "single-case-audit",
                "projectId": PROJECT,
                "case": inspect_case(
                    args.inputs, args.peaks_dataset, args.masks_dataset, contract
                ),
                "modelReviewRequired": True,
            }
        else:
            if args.datasets is None or args.seed is None:
                raise ValueError("Cohort mode requires --datasets and --seed")
            cohort = build_cohort(_json_file(args.datasets), seed=args.seed)
            value = freeze_manifest(
                cohort, inspect_cohort(args.inputs, cohort, contract)
            )
        write_manifest(args.output, value)
    except (
        ValueError,
        OSError,
        EOFError,
        nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError,
    ) as error:
        parser.exit(2, f"Input audit failed: {error}\n")


if __name__ == "__main__":
    main()
