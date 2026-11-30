"""Create reviewed derived NIfTI copies and freeze their verified provenance.

Source inputs must be immutable and output storage quota-enforced by the caller.
This preparation step does not approve scientific suitability or start training.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
from contextlib import nullcontext
from pathlib import Path

import nibabel as nib
import numpy as np

if __package__:
    from .data_policy import canonical, correction_for, digest, validate_policy
    from .inspect_inputs import _blocks, inspect_cohort, open_image
    from .manifest import hash_file, safe_path, signature, write_manifest
    from .selection_manifest import verify_selection
else:
    from data_policy import canonical, correction_for, digest, validate_policy
    from inspect_inputs import _blocks, inspect_cohort, open_image
    from manifest import hash_file, safe_path, signature, write_manifest
    from selection_manifest import verify_selection


def _case_files(inputs: Path, case: dict, labels: list[str]) -> list[str]:
    directory = safe_path(
        inputs, f"{case['tractMasksDatasetId']}/masks", directory=True
    )
    names = {}
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            match = re.fullmatch(
                r"([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\.nii(?:\.gz)?", entry.name
            )
            if (
                index >= 256
                or not match
                or not entry.is_file(follow_symlinks=False)
                or match[1] in names
            ):
                raise ValueError(
                    "Masks must be ordinary files with unique tract-label filenames"
                )
            names[match[1]] = entry.name
    if set(names) != set(labels):
        raise ValueError("Source masks differ from the reviewed 61-label order")
    return [f"{case['peaksDatasetId']}/peaks.nii.gz"] + [
        f"{case['tractMasksDatasetId']}/masks/{names[label]}" for label in labels
    ]


def _scratch(path: Path, shape, dtype):
    return np.memmap(path, dtype=dtype, mode="w+", shape=shape, order="F")


def _close_scratch(array, path: Path) -> None:
    array.flush()
    array._mmap.close()
    path.unlink()


def _write_derived(destination, image, values, contract):
    """Stream the disk-backed array; NiBabel's general writer may copy a volume."""
    header = image.header.copy()
    header.set_data_dtype(values.dtype)
    header.set_xyzt_units(contract.spatial_unit, header.get_xyzt_units()[1])
    header.set_slope_inter(1, 0)
    header.set_data_offset(0)
    flat = values.reshape(-1, order="F")
    dtype = header.get_data_dtype()
    step = max(1, contract.chunk_bytes // dtype.itemsize)
    with destination.open("xb") as raw:
        stream = (
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6)
            if destination.name.endswith(".gz")
            else nullcontext(raw)
        )
        with stream as output:
            header.write_to(output)
            padding = int(header.get_data_offset()) - output.tell()
            if not 0 <= padding <= 65536:
                raise ValueError("Derived NIfTI header offset is invalid")
            output.write(b"\0" * padding)
            for offset in range(0, len(flat), step):
                output.write(
                    np.asarray(flat[offset : offset + step], dtype=dtype).tobytes()
                )
        raw.flush()
        os.fsync(raw.fileno())


def _prepare_file(
    inputs, outputs, relative, contract, policy, nan_voxels, union, *, mask
):
    source = safe_path(inputs, relative)
    before = signature(source)
    source_hash = hash_file(
        source, max_bytes=contract.max_file_bytes, expected_signature=before
    )
    unit_evidence = correction_for(
        policy, "unknownUnits", relative, source_hash["sha256"]
    )
    nan_evidence = correction_for(policy, "nonfinite", relative, source_hash["sha256"])
    image, geometry, opened = open_image(
        inputs,
        relative,
        contract,
        mask=mask,
        allow_unknown_unit=unit_evidence is not None,
    )
    if opened != before:
        raise ValueError("Source changed before preparation")
    if tuple(image.shape[:3]) != nan_voxels.shape:
        raise ValueError("Peaks and tract masks must occupy the same voxel grid")
    fix_units = geometry["spatialUnit"] == "unknown"
    destination = outputs / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch_path = outputs / ".values"
    values_out = (
        _scratch(scratch_path, image.shape, np.uint8 if mask else np.float64)
        if fix_units or nan_evidence
        else None
    )
    nan_values = nonzero = affected = 0
    try:
        for selection in _blocks(image.shape, contract.chunk_bytes):
            values = np.asanyarray(image.dataobj[selection])
            if np.isinf(values).any():
                raise ValueError(
                    "Infinity is always rejected by the preparation recipe"
                )
            missing = np.isnan(values)
            count = int(np.count_nonzero(missing))
            if count and (mask or nan_evidence is None):
                raise ValueError(
                    "Nonfinite values require a reviewed source-specific peaks nan_fill policy"
                )
            nan_values += count
            if not mask:
                nan_voxels[selection[:3]] |= missing
            elif not np.logical_or(values == 0, values == 1).all():
                raise ValueError("Tract masks must be binary after NIfTI scaling")
            else:
                active = values == 1
                affected += int(np.count_nonzero(nan_voxels[selection] & active))
                union[selection] |= active
            nonzero += int(np.count_nonzero(values[~missing]))
            if values_out is not None:
                values_out[selection] = (
                    np.where(missing, 0, values) if count else values
                )
        corrections = []
        if nan_values:
            corrections.append(
                {
                    "kind": "nan_fill",
                    "value": 0,
                    "nanValues": nan_values,
                    "review": policy["nonfinite"]["review"],
                }
            )
        if fix_units:
            corrections.append(
                {
                    "kind": "set_proven_units",
                    "from": "unknown",
                    "to": contract.spatial_unit,
                    "evidenceReference": unit_evidence["evidenceReference"],
                    "review": policy["unknownUnits"]["review"],
                }
            )
        if corrections:
            _write_derived(destination, image, values_out, contract)
        else:
            with source.open("rb") as original, destination.open("xb") as copy:
                shutil.copyfileobj(original, copy, length=1024 * 1024)
        if signature(source) != before:
            raise ValueError("Source changed during preparation")
        # A second hash also detects changed bytes where size is unchanged.
        if (
            hash_file(
                source, max_bytes=contract.max_file_bytes, expected_signature=before
            )
            != source_hash
        ):
            raise ValueError("Source changed during preparation")
        return {
            **geometry,
            **source_hash,
            "nanValues": nan_values,
            "infiniteValues": 0,
            "nonzeroFiniteValues": nonzero,
            "nonfinitePeakVoxelsInMask": affected if mask else None,
            "corrections": corrections,
            "derivedEncoding": str(values_out.dtype) if corrections else "source-bytes",
        }
    finally:
        if values_out is not None:
            _close_scratch(values_out, scratch_path)


def _prepare_case(inputs, outputs, case, contract, policy):
    paths = _case_files(inputs, case, policy["labelNames"])
    image, _, _ = open_image(
        inputs,
        paths[0],
        contract,
        mask=False,
        allow_unknown_unit=policy["unknownUnits"]["mode"] != "reject",
    )
    shape = image.shape[:3]
    del image
    nan_path, union_path = outputs / ".nan-voxels", outputs / ".mask-union"
    nan_voxels, union = (
        _scratch(nan_path, shape, np.bool_),
        _scratch(union_path, shape, np.bool_),
    )
    try:
        files = [
            _prepare_file(
                inputs,
                outputs,
                relative,
                contract,
                policy,
                nan_voxels,
                union,
                mask=index > 0,
            )
            for index, relative in enumerate(paths)
        ]
        total = within = 0
        for block in _blocks(shape, contract.chunk_bytes):
            total += int(np.count_nonzero(nan_voxels[block]))
            within += int(np.count_nonzero(nan_voxels[block] & union[block]))
        return {
            "peaksDatasetId": case["peaksDatasetId"],
            "tractMasksDatasetId": case["tractMasksDatasetId"],
            "nonfinitePeakVoxels": total,
            "nonfinitePeakVoxelsWithinTractMasks": within,
            "files": files,
        }
    finally:
        _close_scratch(nan_voxels, nan_path)
        _close_scratch(union, union_path)


def _implementation() -> dict:
    files = (
        "prepare_inputs.py",
        "data_policy.py",
        "selection_manifest.py",
        "inspect_inputs.py",
        "manifest.py",
        "pilot-labels.json",
    )
    hashes = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in files
    }
    return {
        "name": "bids2ai-pilot-preparation-v1",
        "files": hashes,
        "numpy": np.__version__,
        "nibabel": nib.__version__,
    }


def prepare(
    inputs: Path,
    selection: dict,
    policy: dict,
    outputs: Path,
    *,
    approved_policy_sha256: str | None = None,
) -> dict:
    """Write a fresh derived tree; the manifest is the final completion record."""
    verify_selection(selection)
    contract = validate_policy(policy, approved_policy_sha256=approved_policy_sha256)
    # Detach caller-owned mutable objects before any file operation.
    selection, policy = json.loads(canonical(selection)), json.loads(canonical(policy))
    inputs, outputs = Path(inputs), Path(outputs)
    if (
        inputs.is_symlink()
        or not inputs.is_dir()
        or outputs.is_symlink()
        or outputs.exists()
    ):
        raise ValueError("Use an ordinary input tree and a fresh output directory")
    input_root, output_root = (
        inputs.resolve(strict=True),
        outputs.parent.resolve(strict=True) / outputs.name,
    )
    if (
        output_root == input_root
        or output_root.is_relative_to(input_root)
        or input_root.is_relative_to(output_root)
    ):
        raise ValueError("Derived output and source input trees must be separate")
    expected_paths = set()
    for case in selection["cohort"]["cases"]:
        expected_paths.update(_case_files(inputs, case, policy["labelNames"]))
    for key in ("nonfinite", "unknownUnits"):
        if any(
            file["path"] not in expected_paths for file in policy[key].get("files", [])
        ):
            raise ValueError(
                "Correction policy names a file outside the frozen selection"
            )
    outputs.mkdir(mode=0o700)
    derived_inputs = outputs / "inputs"
    derived_inputs.mkdir(mode=0o700)
    source_cases = [
        _prepare_case(inputs, derived_inputs, case, contract, policy)
        for case in selection["cohort"]["cases"]
    ]
    inspection = inspect_cohort(derived_inputs, selection["cohort"], contract)
    value = {
        "version": 1,
        "purpose": "prepared-inputs",
        "intendedUse": selection["intendedUse"],
        "selection": selection,
        "dataPolicy": policy,
        "dataPolicySha256": digest(policy),
        "preparation": _implementation(),
        "sourceCases": source_cases,
        "inspection": inspection,
    }
    manifest = {**value, "sha256": digest(value)}
    verify_prepared_inputs(
        derived_inputs, manifest, intended_use=selection["intendedUse"]
    )
    for case in inspection["cases"]:
        for file in case["files"]:
            safe_path(derived_inputs, file["path"]).chmod(0o400)
    write_manifest(outputs / "manifest.json", manifest)
    (outputs / "manifest.json").chmod(0o400)
    return manifest


def prepared_result(manifest: dict) -> dict:
    """Small task-product summary; image bytes and full provenance stay in files."""
    cases = manifest["selection"]["cohort"]["cases"]
    partitions = {
        name: {case["subject"] for case in cases if case["split"] == name}
        for name in ("train", "validation", "test")
    }
    corrections = [
        correction
        for case in manifest["sourceCases"]
        for file in case["files"]
        for correction in file["corrections"]
    ]
    return {
        "preparedManifestDigest": manifest["sha256"],
        "summary": {
            "caseCount": len(cases),
            "trainSubjects": len(partitions["train"]),
            "validationSubjects": len(partitions["validation"]),
            "testSubjects": len(partitions["test"]),
            "labelCount": len(manifest["dataPolicy"]["labelNames"]),
            "nonfiniteReplaced": sum(
                item["nanValues"] for item in corrections if item["kind"] == "nan_fill"
            ),
            "unitCorrections": sum(
                item["kind"] == "set_proven_units" for item in corrections
            ),
        },
    }


def verify_prepared_inputs(
    inputs: Path,
    manifest: dict,
    *,
    intended_use: str = "training",
    expected_sha256: str | None = None,
) -> None:
    keys = {
        "version",
        "purpose",
        "intendedUse",
        "selection",
        "dataPolicy",
        "dataPolicySha256",
        "preparation",
        "sourceCases",
        "inspection",
        "sha256",
    }
    if (
        not isinstance(manifest, dict)
        or set(manifest) != keys
        or manifest["version"] != 1
        or manifest["purpose"] != "prepared-inputs"
        or manifest["intendedUse"] != intended_use
    ):
        raise ValueError(
            "An inspected prepared manifest with the requested intended use is required"
        )
    if (
        digest({key: value for key, value in manifest.items() if key != "sha256"})
        != manifest["sha256"]
    ):
        raise ValueError("Prepared manifest identity differs from its contents")
    if expected_sha256 is not None and manifest["sha256"] != expected_sha256:
        raise ValueError("Prepared manifest differs from the approved manifest hash")
    verify_selection(manifest["selection"], intended_use=intended_use)
    if digest(manifest["dataPolicy"]) != manifest["dataPolicySha256"]:
        raise ValueError("Prepared policy hash mismatch")
    contract = validate_policy(
        manifest["dataPolicy"], approved_policy_sha256=manifest["dataPolicySha256"]
    )
    for case in manifest["inspection"]["cases"]:
        for file in case["files"]:
            actual_hash = hash_file(
                safe_path(inputs, file["path"]), max_bytes=contract.max_file_bytes
            )
            if (
                actual_hash["sha256"] != file["sha256"]
                or actual_hash["bytes"] != file["bytes"]
            ):
                raise ValueError("Prepared bytes differ from the frozen manifest")
    actual = inspect_cohort(inputs, manifest["selection"]["cohort"], contract)
    if actual != manifest["inspection"]:
        raise ValueError("Prepared bytes or inspection differ from the frozen manifest")
    cases, sources = actual["cases"], manifest["sourceCases"]
    if not isinstance(sources, list) or len(sources) != len(cases):
        raise ValueError("Prepared manifest requires source provenance for every case")
    for case, source in zip(cases, sources):
        if (
            not isinstance(source, dict)
            or any(
                source.get(key) != case[key]
                for key in ("peaksDatasetId", "tractMasksDatasetId")
            )
            or not isinstance(source.get("files"), list)
            or len(source["files"]) != len(case["files"])
        ):
            raise ValueError(
                "Prepared source provenance differs from selected datasets"
            )
        for original, derived in zip(source["files"], case["files"]):
            if (
                not isinstance(original, dict)
                or original.get("path") != derived["path"]
                or not isinstance(original.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", original["sha256"])
                or type(original.get("bytes")) is not int
                or original["bytes"] <= 0
            ):
                raise ValueError(
                    "Prepared source provenance requires ordered source hashes"
                )


def _read_json(path: Path):
    with path.open("rb") as source:
        data = source.read(16 * 1024**2 + 1)
    if len(data) > 16 * 1024**2:
        raise ValueError("Preparation JSON exceeds 16 MiB")
    return json.loads(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument(
        "--approved-policy-sha256",
        help="Exact policy digest from the caller's reviewed approval record",
    )
    args = parser.parse_args()
    try:
        result = prepare(
            args.inputs,
            _read_json(args.selection),
            _read_json(args.policy),
            args.outputs,
            approved_policy_sha256=args.approved_policy_sha256,
        )
        print(
            json.dumps(
                {
                    "manifest": str(args.outputs / "manifest.json"),
                    "intendedUse": result["intendedUse"],
                    **prepared_result(result),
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
        parser.exit(2, f"Input preparation failed: {error}\n")


if __name__ == "__main__":
    main()
