"""Validate files before publishing outputs or accepting a successful task.

Call only after the sandbox has stopped. The returned manifest is stored with
the artifacts in existing Brainlife storage; Mongo keeps its dataset reference.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat


KINDS = {"code", "report", "checkpoint", "metrics", "log", "manifest"}


def regular_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or len(relative) > 512 or "\\" in relative:
        raise ValueError("Invalid artifact path")
    parts = relative.split("/")
    if any(part in ("", ".", "..") for part in parts) or PurePosixPath(relative).is_absolute():
        raise ValueError("Artifact must be a relative path")
    path = root.resolve(strict=True)
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Symbolic links cannot be archived")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Artifact must be a regular, unlinked file")
    return path


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def validate_result(root: Path, result: dict, *, max_bytes: int) -> dict:
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("A positive integer artifact size limit is required")
    if not isinstance(result, dict):
        raise ValueError("A completion manifest is required")
    if result.get("status") != "complete":
        raise ValueError("A successful process exit is not a completed training result")
    declared = result.get("artifacts")
    if not isinstance(declared, list) or not 1 <= len(declared) <= 1000:
        raise ValueError("A bounded artifact manifest is required")
    files, seen, total = [], set(), 0
    for item in declared:
        if not isinstance(item, dict) or item.get("kind") not in KINDS:
            raise ValueError("Invalid artifact kind")
        path = regular_file(root, item.get("path"))
        if item["path"] in seen:
            raise ValueError("Duplicate artifact path")
        seen.add(item["path"])
        size = path.stat().st_size
        total += size
        if size <= 0 or total > max_bytes:
            raise ValueError("Empty or oversized artifact")
        if item["kind"] == "metrics":
            if size > 1024 * 1024:
                raise ValueError("Metrics exceed the summary size limit")
            metrics = json.loads(path.read_text())
            if not isinstance(metrics, dict) or not metrics or len(metrics) > 100:
                raise ValueError("Metrics must be a bounded numeric summary")
            if any(not isinstance(k, str) or len(k) > 100 or type(v) not in (int, float)
                   or not math.isfinite(v) for k, v in metrics.items()):
                raise ValueError("Metrics contain invalid values")
        files.append({"path": item["path"], "kind": item["kind"], "size": size, "sha256": digest(path)})
    if not {"code", "report", "checkpoint", "metrics", "manifest"} <= {item["kind"] for item in files}:
        raise ValueError("Required training outputs are missing")
    return {"version": 1, "artifacts": files, "totalBytes": total}
