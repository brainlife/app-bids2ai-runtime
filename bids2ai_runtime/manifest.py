"""Content manifests for immutable, staged pilot inputs.

Timestamps and host paths are deliberately excluded from frozen manifests so
restaging identical bytes preserves their identity. This is not a training
checkpoint or evidence that a particular model is scientifically appropriate.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

if __package__:
    from .cohort import PROJECT
else:
    from cohort import PROJECT


def safe_path(root: Path, relative: str, *, directory: bool = False) -> Path:
    if (
        not isinstance(relative, str)
        or not relative
        or len(relative) > 512
        or "\\" in relative
        or any(ord(char) < 32 for char in relative)
    ):
        raise ValueError("Invalid staged input path")
    parts = relative.split("/")
    if PurePosixPath(relative).is_absolute() or any(
        part in ("", ".", "..") for part in parts
    ):
        raise ValueError("Staged input paths must be relative")
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Input root must be a real directory")
    path = root.resolve(strict=True)
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Staged inputs cannot contain symbolic links")
    info = path.stat()
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("Expected a staged input directory")
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected an ordinary staged input file without hard links")
    return path


def signature(path: Path) -> tuple[int, ...]:
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Input is no longer an ordinary file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def hash_file(
    path: Path, *, max_bytes: int, expected_signature: tuple[int, ...] | None = None
) -> dict:
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Use a positive integer file size limit")
    before = signature(path)
    if expected_signature is not None and before != expected_signature:
        raise ValueError("Input changed during inspection")
    if not 0 < before[2] <= max_bytes:
        raise ValueError("Input file is empty or exceeds its size limit")
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            size += len(chunk)
            if size > max_bytes:
                raise ValueError("Input file exceeds its size limit")
            digest.update(chunk)
    if signature(path) != before or size != before[2]:
        raise ValueError("Input changed during hashing")
    return {"bytes": size, "sha256": digest.hexdigest()}


def freeze_manifest(cohort: dict, inspection: dict) -> dict:
    """Bind the already-frozen subject split to inspected, content-addressed files."""
    if (
        not isinstance(cohort, dict)
        or not isinstance(inspection, dict)
        or cohort.get("version") != 1
        or cohort.get("projectId") != PROJECT
        or cohort.get("task") != "tract-segmentation-peaks"
        or inspection.get("version") != 1
        or inspection.get("projectId") != PROJECT
    ):
        raise ValueError("Unsupported cohort or inspection")
    cases, audited = cohort.get("cases"), inspection.get("cases")
    if (
        not isinstance(cases, list)
        or not isinstance(audited, list)
        or len(cases) != len(audited)
    ):
        raise ValueError("Inspection must cover every frozen case")
    if not 10 <= len(cases) <= 250:
        raise ValueError("A training manifest requires 10–250 paired cases")
    labels = inspection.get("labelNames")
    if (
        not isinstance(labels, list)
        or not 1 <= len(labels) <= 256
        or any(
            not isinstance(label, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", label)
            for label in labels
        )
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Inspection requires an ordered, unique tract-label list")
    identities, subjects, partitions, file_paths = set(), set(), {}, set()
    for case, audit in zip(cases, audited):
        if (
            not isinstance(case, dict)
            or not isinstance(audit, dict)
            or audit.get("labelNames") != labels
        ):
            raise ValueError("Every inspected case must use the frozen label order")
        for key in ("peaksDatasetId", "tractMasksDatasetId"):
            if (
                not isinstance(case.get(key), str)
                or case[key] != audit.get(key)
                or not re.fullmatch(r"[a-f0-9]{24}", case[key])
            ):
                raise ValueError("Inspection differs from the frozen dataset selection")
        identity = (case.get("subject"), case.get("session"), case.get("run"))
        if identity in identities or not all(
            isinstance(value, str) for value in identity
        ):
            raise ValueError("Frozen cases must have unique metadata identities")
        identities.add(identity)
        subject, split = case["subject"], case.get("split")
        if not subject or split not in ("train", "validation", "test"):
            raise ValueError("Every subject must have a frozen partition")
        if subject in partitions and partitions[subject] != split:
            raise ValueError("A subject cannot appear in different partitions")
        partitions[subject] = split
        subjects.add(subject)
        files = audit.get("files")
        if not isinstance(files, list) or len(files) != len(labels) + 1:
            raise ValueError("Every case requires peaks and every inspected tract mask")
        for index, file in enumerate(files):
            if (
                not isinstance(file, dict)
                or not isinstance(file.get("sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", file["sha256"])
                or type(file.get("bytes")) is not int
                or file["bytes"] <= 0
                or not isinstance(file.get("path"), str)
                or file["path"] in file_paths
            ):
                raise ValueError("Invalid or duplicate content-addressed file")
            if index == 0:
                if (
                    file.get("kind") != "peaks"
                    or file["path"] != f"{case['peaksDatasetId']}/peaks.nii.gz"
                ):
                    raise ValueError(
                        "Peaks file differs from the frozen dataset selection"
                    )
            else:
                label = labels[index - 1]
                prefix = f"{case['tractMasksDatasetId']}/masks/{label}.nii"
                if (
                    file.get("kind") != "tract-mask"
                    or file.get("label") != label
                    or file["path"] not in (prefix, prefix + ".gz")
                ):
                    raise ValueError(
                        "Mask file differs from the frozen dataset selection or label order"
                    )
            file_paths.add(file["path"])
    if (
        len(subjects) < 10
        or cohort.get("subjectCount") != len(subjects)
        or set(partitions.values()) != {"train", "validation", "test"}
    ):
        raise ValueError("Training requires distinct subjects in all three partitions")
    payload = {
        "version": 1,
        "purpose": "training-inputs",
        "cohort": cohort,
        "inspection": inspection,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    # Return a detached JSON snapshot: later changes to a caller's dictionaries
    # cannot silently change the contents associated with this digest.
    frozen = json.loads(encoded)
    frozen["sha256"] = hashlib.sha256(encoded).hexdigest()
    return frozen


def verify_manifest_inputs(
    inputs: Path, manifest: dict, *, max_file_bytes: int = 16 * 1024**3
) -> None:
    """Recheck immutable bytes before execution or checkpoint recovery after restaging."""
    if not isinstance(manifest, dict) or set(manifest) != {
        "version",
        "purpose",
        "cohort",
        "inspection",
        "sha256",
    }:
        raise ValueError("Unsupported frozen input manifest")
    expected = freeze_manifest(manifest["cohort"], manifest["inspection"])
    if manifest != expected:
        raise ValueError("Frozen input manifest identity does not match its contents")
    for case in manifest["inspection"]["cases"]:
        for file in case["files"]:
            actual = hash_file(
                safe_path(inputs, file["path"]), max_bytes=max_file_bytes
            )
            if actual["sha256"] != file["sha256"] or actual["bytes"] != file["bytes"]:
                raise ValueError(
                    "Staged input content differs from the frozen manifest"
                )


def write_manifest(path: Path, value: dict) -> None:
    """Write once; never overwrite an earlier approved manifest."""
    encoded = (
        json.dumps(
            value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
        ).encode()
        + b"\n"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "wb") as output:
        output.write(encoded)
        output.flush()
        os.fsync(output.fileno())
