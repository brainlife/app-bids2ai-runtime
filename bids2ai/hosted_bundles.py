"""Immutable, run-scoped control/code files on the shared durable JS2 volume.

The adapter and reviewed runtime wrapper share this private filesystem. No file
is copied through Mongo or an LLM tool; generated Python is never imported here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

MAX_MANIFEST = 10 * 1024 * 1024
MAX_CODE = 128 * 1024


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def identity(value, length):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-f0-9]{" + str(length) + "}", value
    ):
        raise ValueError("Invalid bundle identity")
    return value


def read_regular(path, limit):
    if path.is_symlink():
        raise ValueError("Unsafe bundle file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            path.is_symlink()
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > limit
        ):
            raise ValueError("Unsafe or oversized bundle file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized bundle file")
    return data


class BundleStore:
    def __init__(self, root):
        self.root = Path(root)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError("Configure an existing private durable bundle directory")
        self.root = self.root.resolve(strict=True)

    def _run(self, run_id, *, create=False):
        path = self.root / identity(run_id, 24)
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        if (
            path.is_symlink()
            or not path.is_dir()
            or path.resolve() != self.root / run_id
        ):
            raise ValueError("Unsafe or missing run bundle directory")
        return path

    def publish(self, run_id, payload, files=None):
        files = files or {}
        if not isinstance(payload, dict) or payload.get("runId") != identity(
            run_id, 24
        ):
            raise ValueError("Bundle payload must belong to the run")
        if payload.get("version") != 1 or payload.get("kind") not in (
            "prepare",
            "code",
        ):
            raise ValueError("Unsupported bundle kind")
        expected = {"plugin.py"} if payload["kind"] == "code" else set()
        if not isinstance(files, dict) or set(files) != expected:
            raise ValueError("Only the generated model plugin may be bundled")
        encoded = {}
        for name, source in files.items():
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Generated source must be nonempty text")
            encoded[name] = source.encode()
            if len(encoded[name]) > MAX_CODE:
                raise ValueError("Generated source exceeds the bundle limit")
        payload_bytes = canonical(payload)
        if len(payload_bytes) > MAX_MANIFEST:
            raise ValueError("Selection/policy manifest exceeds its limit")
        manifest_id = digest(payload_bytes)
        index = {
            "version": 1,
            "runId": run_id,
            "manifestId": manifest_id,
            "files": {
                name: {"sha256": digest(data), "bytes": len(data)}
                for name, data in encoded.items()
            },
        }
        bundle_id = digest(canonical(index))
        parent = self._run(run_id, create=True)
        target = parent / bundle_id
        if target.exists():
            return self.load(run_id, bundle_id)["reference"]
        temporary = Path(tempfile.mkdtemp(prefix=".publish-", dir=parent))
        try:
            for name, data in {
                "bundle.json": canonical(index),
                "manifest.json": payload_bytes,
                **encoded,
            }.items():
                with (temporary / name).open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                (temporary / name).chmod(0o444)
            try:
                temporary.rename(target)
            except OSError:
                if not target.exists():
                    raise
                self.load(run_id, bundle_id)
            descriptor = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return self.load(run_id, bundle_id)["reference"]

    def load(self, run_id, bundle_id):
        directory = self._run(run_id) / identity(bundle_id, 64)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Unsafe or missing bundle")
        index_raw = read_regular(directory / "bundle.json", MAX_MANIFEST)
        index = json.loads(index_raw)
        if (
            digest(canonical(index)) != bundle_id
            or index.get("runId") != run_id
            or index.get("version") != 1
        ):
            raise ValueError("Bundle identity changed")
        payload_raw = read_regular(directory / "manifest.json", MAX_MANIFEST)
        if digest(payload_raw) != index["manifestId"]:
            raise ValueError("Bundle manifest changed")
        payload = json.loads(payload_raw)
        if (
            payload.get("runId") != run_id
            or payload.get("kind") not in ("prepare", "code")
            or payload.get("version") != 1
        ):
            raise ValueError("Invalid bundle manifest")
        expected = {"plugin.py"} if payload["kind"] == "code" else set()
        if set(index["files"]) != expected or {
            p.name for p in directory.iterdir()
        } != expected | {"bundle.json", "manifest.json"}:
            raise ValueError("Unexpected bundle contents")
        files = {}
        for name, entry in index["files"].items():
            data = read_regular(directory / name, MAX_CODE)
            if digest(data) != entry["sha256"] or len(data) != entry["bytes"]:
                raise ValueError("Generated code changed after publication")
            files[name] = data.decode()
        reference = {"bundleId": bundle_id, "manifestId": index["manifestId"]}
        if "plugin.py" in files:
            reference["codeDigest"] = index["files"]["plugin.py"]["sha256"]
        return {
            "payload": payload,
            "files": files,
            "reference": reference,
            "path": directory,
        }
