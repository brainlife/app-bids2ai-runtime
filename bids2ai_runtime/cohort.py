"""Pair already-authorized pilot datasets and freeze a subject-level split.

This checks metadata identity only. File geometry, peaks channel convention and
tract-label ordering must also be validated by the model adapter before approval.
"""

from __future__ import annotations

import hashlib
import re


PROJECT = "69954a960d5bc1a5dc0921f3"
PEAKS = "5c9276dc44947d8aea7d6454"
TRACT_MASKS = "592dded1436ee50ffd88f5d0"


def identity(value, *, required=False) -> str:
    if value is None and not required:
        return ""
    if (type(value) not in (str, int) or len(str(value)) > 200 or not str(value).strip()
            or str(value) != str(value).strip()):
        raise ValueError("Subject, session and run identities must be unambiguous")
    return str(value)


def build_cohort(datasets: list[dict], *, seed: int) -> dict:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use a fixed unsigned 32-bit split seed")
    if not isinstance(datasets, list) or not 20 <= len(datasets) <= 500:
        raise ValueError("Select 10–250 paired cases for the pilot")
    paired, ids = {}, set()
    for dataset in datasets:
        if not isinstance(dataset, dict) or dataset.get("project") != PROJECT:
            raise ValueError("Every dataset must belong to the pilot project")
        dataset_id, datatype = dataset.get("_id"), dataset.get("datatype")
        if not isinstance(dataset_id, str) or not re.fullmatch(r"[a-f0-9]{24}", dataset_id) or dataset_id in ids:
            raise ValueError("Dataset identities must be unique")
        if datatype not in (PEAKS, TRACT_MASKS):
            raise ValueError("This task accepts only peaks and tract-mask datasets")
        if dataset.get("removed") is not False or dataset.get("status") != "stored":
            raise ValueError("Selected datasets must be stored and available")
        meta = dataset.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("Dataset metadata is required for pairing")
        key = (identity(meta.get("subject"), required=True), identity(meta.get("session")), identity(meta.get("run")))
        case = paired.setdefault(key, {})
        if datatype in case:
            raise ValueError("Multiple datasets match a case; select one version explicitly")
        case[datatype] = dataset_id
        ids.add(dataset_id)
    if any(set(pair) != {PEAKS, TRACT_MASKS} for pair in paired.values()):
        raise ValueError("Every subject/session/run requires both peaks and tract masks")
    subjects = {key[0] for key in paired}
    if len(subjects) < 10:
        raise ValueError("At least 10 distinct subjects are required for train/validation/test splits")
    ordered = sorted(subjects, key=lambda subject: hashlib.sha256(f"{seed}:{subject}".encode()).digest())
    held_out = max(1, len(ordered) // 10)
    partitions = {}
    for index, subject in enumerate(ordered):
        partitions[subject] = "test" if index < held_out else "validation" if index < 2 * held_out else "train"
    cases = [
        {"subject": key[0], "session": key[1], "run": key[2], "split": partitions[key[0]],
         "peaksDatasetId": pair[PEAKS], "tractMasksDatasetId": pair[TRACT_MASKS]}
        for key, pair in sorted(paired.items())
    ]
    return {"version": 1, "task": "tract-segmentation-peaks", "projectId": PROJECT,
            "seed": seed, "subjectCount": len(subjects), "cases": cases}
