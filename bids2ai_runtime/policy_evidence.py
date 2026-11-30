"""Read-only evidence for a human preparation-policy review; never apply repairs.

Use a private, quota-limited scratch directory outside the immutable input tree.
Only metadata is retained. Complete NaN triplets do not establish their cause,
and matching spatial transforms do not establish missing spatial-unit metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

if __package__:
    from .data_policy import digest, pilot_labels
    from .execution_files import read_json
    from .inspect_inputs import InputContract, _blocks, open_image
    from .manifest import hash_file, safe_path, write_manifest
    from .prepare_inputs import _case_files
    from .selection_manifest import verify_selection
else:
    from data_policy import digest, pilot_labels
    from execution_files import read_json
    from inspect_inputs import InputContract, _blocks, open_image
    from manifest import hash_file, safe_path, write_manifest
    from prepare_inputs import _case_files
    from selection_manifest import verify_selection


def _counts(nans, infinities, selected):
    missing = nans + infinities
    return {
        "vectorTriplets": int(np.count_nonzero(selected)),
        "nanComponents": int(np.sum(nans, where=selected, dtype=np.int64)),
        "infiniteComponents": int(np.sum(infinities, where=selected, dtype=np.int64)),
        "finiteTriplets": int(np.count_nonzero(selected & (missing == 0))),
        "completeNaNTriplets": int(np.count_nonzero(selected & (nans == 3))),
        "partialNaNTriplets": int(np.count_nonzero(selected & (nans > 0) & (nans < 3))),
        "partialNaNComponents": int(
            np.sum(nans, where=selected & (nans > 0) & (nans < 3), dtype=np.int64)
        ),
        "tripletsWithInfinity": int(np.count_nonzero(selected & (infinities > 0))),
        "completeNonfiniteTriplets": int(np.count_nonzero(selected & (missing == 3))),
        "partialNonfiniteTriplets": int(
            np.count_nonzero(selected & (missing > 0) & (missing < 3))
        ),
        "partialNonfiniteComponents": int(
            np.sum(
                missing, where=selected & (missing > 0) & (missing < 3), dtype=np.int64
            )
        ),
    }


def _add(total, current):
    for key, value in current.items():
        total[key] = total.get(key, 0) + value


def _masks(inputs, paths, peaks, contract, memberships):
    sources = []
    for label, relative in zip(contract.label_names, paths):
        image, geometry, before = open_image(
            inputs, relative, contract, mask=True, allow_unknown_unit=True
        )
        if (
            geometry["shape"] != peaks["shape"][:3]
            or geometry["orientation"] != peaks["orientation"]
            or not np.allclose(
                geometry["affine"],
                peaks["affine"],
                atol=contract.affine_tolerance,
                rtol=0,
            )
        ):
            raise ValueError("Peaks and tract masks must occupy the same voxel grid")
        foreground = 0
        for block in _blocks(image.shape, contract.chunk_bytes):
            values = np.asanyarray(image.dataobj[block])
            if (
                not np.isfinite(values).all()
                or not np.logical_or(values == 0, values == 1).all()
            ):
                raise ValueError(
                    "Policy evidence requires finite binary masks; it does not repair targets"
                )
            active = values == 1
            memberships[block] += active
            foreground += int(np.count_nonzero(active))
        sources.append(
            {
                "path": relative,
                "label": label,
                "spatialUnit": geometry["spatialUnit"],
                "foregroundVoxels": foreground,
                **hash_file(
                    safe_path(inputs, relative),
                    max_bytes=contract.max_file_bytes,
                    expected_signature=before,
                ),
            }
        )
    return sources


def _triplet(image, index, contract, memberships, nans, infinities, flags):
    shape = image.shape[:3]
    for block in _blocks(shape, contract.chunk_bytes):
        nans[block], infinities[block] = 0, 0
    # Read one full channel sequentially in bounded blocks. Reading all nine
    # channels per small slab would repeatedly rewind compressed source files.
    for channel in range(index * 3, index * 3 + 3):
        for block in _blocks(shape, contract.chunk_bytes):
            values = np.asanyarray(image.dataobj[block + (channel,)])
            nans[block] += np.isnan(values)
            infinities[block] += np.isinf(values)
    totals = {"all": {}, "insideTractMaskUnion": {}, "outsideTractMaskUnion": {}}
    for block in _blocks(shape, contract.chunk_bytes):
        nan_block, inf_block = nans[block], infinities[block]
        union = memberships[block] > 0
        _add(
            totals["all"],
            _counts(nan_block, inf_block, np.ones(union.shape, dtype=np.bool_)),
        )
        _add(totals["insideTractMaskUnion"], _counts(nan_block, inf_block, union))
        _add(totals["outsideTractMaskUnion"], _counts(nan_block, inf_block, ~union))
        missing = nan_block + inf_block
        flags[block] |= (
            (nan_block > 0).astype(np.uint8)
            | ((inf_block > 0).astype(np.uint8) << 1)
            | (((nan_block > 0) & (nan_block < 3)).astype(np.uint8) << 2)
            | (((missing > 0) & (missing < 3)).astype(np.uint8) << 3)
        )
    return {"channelIndices": list(range(index * 3, index * 3 + 3)), **totals}


def audit_case(
    inputs: Path, case: dict, scratch: Path, *, contract: InputContract | None = None
) -> dict:
    """Inspect one paired case without needing or granting a correction approval."""
    contract = contract or InputContract(9, label_names=tuple(pilot_labels()))
    contract.validate()
    if not isinstance(case, dict):
        raise TypeError("A metadata-paired case is required")
    if contract.expected_channels != 9 or contract.label_names is None:
        raise ValueError(
            "Declare the pilot's three packed xyz peak vectors and ordered tract labels"
        )
    for key in ("peaksDatasetId", "tractMasksDatasetId"):
        value = case.get(key)
        if (
            not isinstance(value, str)
            or len(value) != 24
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError("A metadata-paired case with dataset IDs is required")
    if case["peaksDatasetId"] == case["tractMasksDatasetId"]:
        raise ValueError("Peaks and masks must be distinct datasets")
    inputs, scratch = Path(inputs), Path(scratch)
    if (
        inputs.is_symlink()
        or scratch.is_symlink()
        or not inputs.is_dir()
        or not scratch.is_dir()
    ):
        raise ValueError("Input and scratch roots must be ordinary directories")
    if scratch.resolve().is_relative_to(inputs.resolve()):
        raise ValueError(
            "Read-only evidence scratch must be outside the source input tree"
        )
    paths = _case_files(inputs, case, list(contract.label_names))
    image, geometry, before = open_image(
        inputs, paths[0], contract, mask=False, allow_unknown_unit=True
    )
    shape = image.shape[:3]
    # Five bytes per voxel of quota-limited temporary disk space; no full image
    # is materialized in RAM. Source slices and predicates use bounded blocks.
    with tempfile.TemporaryDirectory(
        prefix="policy-evidence-", dir=scratch
    ) as temporary:
        arrays = [
            np.memmap(
                Path(temporary) / name, dtype=dtype, mode="w+", shape=shape, order="F"
            )
            for name, dtype in (
                ("memberships", np.uint16),
                ("nans", np.uint8),
                ("infinities", np.uint8),
                ("flags", np.uint8),
            )
        ]
        memberships, nans, infinities, flags = arrays
        try:
            masks = _masks(inputs, paths[1:], geometry, contract, memberships)
            triplets = [
                _triplet(image, index, contract, memberships, nans, infinities, flags)
                for index in range(3)
            ]
            counts = {
                "all": {},
                "insideTractMaskUnion": {},
                "outsideTractMaskUnion": {},
            }
            for triplet in triplets:
                for scope, total in counts.items():
                    _add(total, triplet[scope])
            voxels = {
                "all": {},
                "insideTractMaskUnion": {},
                "outsideTractMaskUnion": {},
            }
            union_count = overlap_count = 0
            for block in _blocks(shape, contract.chunk_bytes):
                values, union = flags[block], memberships[block] > 0
                union_count += int(np.count_nonzero(union))
                overlap_count += int(np.count_nonzero(memberships[block] > 1))
                for scope, selected in (
                    ("all", np.ones(union.shape, dtype=np.bool_)),
                    ("insideTractMaskUnion", union),
                    ("outsideTractMaskUnion", ~union),
                ):
                    _add(
                        voxels[scope],
                        {
                            "voxels": int(np.count_nonzero(selected)),
                            "withNaN": int(
                                np.count_nonzero(selected & ((values & 1) != 0))
                            ),
                            "withInfinity": int(
                                np.count_nonzero(selected & ((values & 2) != 0))
                            ),
                            "withNonfinite": int(
                                np.count_nonzero(selected & ((values & 3) != 0))
                            ),
                            "withPartialNaNTriplet": int(
                                np.count_nonzero(selected & ((values & 4) != 0))
                            ),
                            "withPartialNonfiniteTriplet": int(
                                np.count_nonzero(selected & ((values & 8) != 0))
                            ),
                        },
                    )
            peaks_hash = hash_file(
                safe_path(inputs, paths[0]),
                max_bytes=contract.max_file_bytes,
                expected_signature=before,
            )
        finally:
            for array in arrays:
                array._mmap.close()
    return {
        "peaksDatasetId": case["peaksDatasetId"],
        "tractMasksDatasetId": case["tractMasksDatasetId"],
        "peaks": {**geometry, **peaks_hash},
        "masks": masks,
        "labelNames": list(contract.label_names),
        "tractMaskUnionVoxels": union_count,
        "overlappingTractMaskVoxels": overlap_count,
        "tripletCounts": counts,
        "voxelCounts": voxels,
        "perPeak": triplets,
    }


def audit_selection(inputs: Path, selection: dict, scratch: Path) -> dict:
    verify_selection(selection)
    cases = [audit_case(inputs, case, scratch) for case in selection["cohort"]["cases"]]
    value = {
        "version": 1,
        "purpose": "preparation-policy-evidence",
        "selectionSha256": selection["sha256"],
        "projectId": selection["cohort"]["projectId"],
        "caseCount": len(cases),
        "approvalGranted": False,
        "sourcesModified": False,
        "tripletConvention": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
        "interpretationLimits": [
            "Complete NaN triplets do not prove absent peaks rather than invalid input.",
            "Matching spatial transforms do not prove missing spatial units.",
            "Filename order does not establish anatomical label equivalence.",
        ],
        "implementationSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy": np.__version__,
        "nibabel": nib.__version__,
        "cases": cases,
    }
    return {**value, "sha256": digest(value)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        required=True,
        help="Frozen smoke or training selection",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        required=True,
        help="Private quota-limited directory outside inputs",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New evidence JSON outside inputs"
    )
    args = parser.parse_args()
    try:
        if args.output.resolve().is_relative_to(args.inputs.resolve()):
            raise ValueError(
                "Evidence output must be outside the immutable source tree"
            )
        evidence = audit_selection(
            args.inputs, read_json(args.selection, limit=2 * 1024**2), args.scratch
        )
        write_manifest(args.output, evidence)
        print(
            json.dumps(
                {
                    "caseCount": evidence["caseCount"],
                    "sha256": evidence["sha256"],
                    "approvalGranted": False,
                }
            )
        )
    except (
        ValueError,
        TypeError,
        OSError,
        EOFError,
        nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError,
    ) as error:
        parser.exit(2, f"Policy evidence audit failed: {error}\n")


if __name__ == "__main__":
    main()
