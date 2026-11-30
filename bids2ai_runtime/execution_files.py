"""Bounded ordinary-file copies between private task and sandbox workspaces."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

if __package__:
    from .manifest import safe_path, signature
else:
    from manifest import safe_path, signature


def identity(value, length=24):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-f0-9]{" + str(length) + "}", value
    ):
        raise ValueError("Invalid runtime identity")
    return value


def read_json(path: Path, *, limit=16 * 1024**2):
    before = signature(path)
    if before[2] > limit:
        raise ValueError("Runtime JSON exceeds its size limit")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit or signature(path) != before:
        raise ValueError("Runtime JSON changed or exceeds its size limit")
    return json.loads(data)


def dependency(task: Path, task_id: str, subdir: str) -> Path:
    identity(task_id)
    if subdir not in ("prepared", "validation", "results"):
        identity(subdir)
    return safe_path(task.parent, f"{task_id}/{subdir}", directory=True)


def copy_file(source: Path, destination: Path, *, max_bytes=16 * 1024**3):
    before = signature(source)
    if not 0 < before[2] <= max_bytes:
        raise ValueError("Runtime file is empty or oversized")
    destination.parent.mkdir(parents=True, exist_ok=True)
    copied = 0
    with (
        os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), "rb") as original,
        destination.open("xb") as output,
    ):
        info = os.fstat(original.fileno())
        if (info.st_dev, info.st_ino) != before[:2]:
            raise ValueError("Runtime source changed before copying")
        for block in iter(lambda: original.read(1024 * 1024), b""):
            copied += len(block)
            if copied > max_bytes:
                raise ValueError("Runtime file exceeds its copy limit")
            output.write(block)
        output.flush()
        os.fsync(output.fileno())
    if copied != before[2] or signature(source) != before:
        raise ValueError("Runtime source changed during copying")
    destination.chmod(0o444)


def copy_tree(
    source: Path, destination: Path, *, max_files=20000, max_bytes=4 * 1024**4
):
    if (
        source.is_symlink()
        or not source.is_dir()
        or destination.exists()
        or destination.is_symlink()
    ):
        raise ValueError("Copy only ordinary dependency trees into fresh destinations")
    destination.mkdir(mode=0o755)
    files = total = 0
    pending = [(source, destination, 0)]
    while pending:
        directory, target, depth = pending.pop()
        if depth > 6:
            raise ValueError("Dependency tree is too deep")
        with os.scandir(directory) as entries:
            for entry in entries:
                files += 1
                if (
                    files > max_files
                    or len(entry.name) > 255
                    or any(ord(char) < 32 for char in entry.name)
                ):
                    raise ValueError("Dependency tree exceeds its entry limits")
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    child = target / entry.name
                    child.mkdir(mode=0o755)
                    pending.append((Path(entry.path), child, depth + 1))
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    total += info.st_size
                    if total > max_bytes:
                        raise ValueError("Dependency tree exceeds its copy limit")
                    copy_file(Path(entry.path), target / entry.name)
                else:
                    raise ValueError(
                        "Dependencies cannot contain links or special files"
                    )


def sandbox_permissions(workspace: Path):
    """Sandbox user can read code/inputs and write only outputs on this private host."""
    for name in ("code", "inputs"):
        root = workspace / name
        for directory, _, files in os.walk(root, followlinks=False):
            Path(directory).chmod(0o755)
            for name in files:
                safe_path(root, str((Path(directory) / name).relative_to(root))).chmod(
                    0o444
                )
    # Access to the task's private parent is still controlled by the resource.
    # Sticky mode prevents unrelated container UIDs from deleting each other's files.
    (workspace / "outputs").chmod(0o1777)
