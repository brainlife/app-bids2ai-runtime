"""Freeze dataset selection separately from inspection or prepared data."""

from __future__ import annotations

import hashlib
import json
import re

if __package__:
    from .cohort import PROJECT
    from .data_policy import canonical, digest
else:
    from cohort import PROJECT
    from data_policy import canonical, digest


def freeze_selection(cohort: dict, *, intended_use: str = "training") -> dict:
    if intended_use not in ("smoke", "training"):
        raise ValueError("Declare smoke or training intent")
    if (
        not isinstance(cohort, dict)
        or set(cohort)
        != {"version", "task", "projectId", "seed", "subjectCount", "cases"}
        or cohort.get("version") != 1
        or cohort.get("projectId") != PROJECT
        or cohort.get("task") != "tract-segmentation-peaks"
        or type(cohort.get("seed")) is not int
        or not 0 <= cohort["seed"] < 2**32
    ):
        raise ValueError("Unsupported pilot selection")
    cases = cohort["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 250:
        raise ValueError("Select 1–250 paired cases")
    identities, datasets, partitions = set(), set(), {}
    for case in cases:
        if not isinstance(case, dict) or set(case) != {
            "subject",
            "session",
            "run",
            "split",
            "peaksDatasetId",
            "tractMasksDatasetId",
        }:
            raise ValueError("Invalid selected case")
        identity = tuple(case[field] for field in ("subject", "session", "run"))
        if (
            any(
                not isinstance(value, str) or len(value) > 200 or value != value.strip()
                for value in identity
            )
            or not identity[0]
            or identity in identities
        ):
            raise ValueError(
                "Selected cases need unique subject/session/run identities"
            )
        identities.add(identity)
        for field in ("peaksDatasetId", "tractMasksDatasetId"):
            value = case[field]
            if (
                not isinstance(value, str)
                or not re.fullmatch(r"[a-f0-9]{24}", value)
                or value in datasets
            ):
                raise ValueError("Selected dataset IDs must be distinct")
            datasets.add(value)
        allowed = (
            ("smoke",) if intended_use == "smoke" else ("train", "validation", "test")
        )
        if case["split"] not in allowed:
            raise ValueError("Selection split does not match its intended use")
        if identity[0] in partitions and partitions[identity[0]] != case["split"]:
            raise ValueError("A subject cannot appear in different partitions")
        partitions[identity[0]] = case["split"]
    if type(cohort["subjectCount"]) is not int or cohort["subjectCount"] != len(
        partitions
    ):
        raise ValueError("Subject count does not match the selected cases")
    if intended_use == "training":
        if len(partitions) < 10:
            raise ValueError("Training requires at least 10 distinct subjects")
        ordered = sorted(
            partitions,
            key=lambda subject: hashlib.sha256(
                f"{cohort['seed']}:{subject}".encode()
            ).digest(),
        )
        held_out = max(1, len(ordered) // 10)
        for index, subject in enumerate(ordered):
            expected = (
                "test"
                if index < held_out
                else "validation"
                if index < 2 * held_out
                else "train"
            )
            if partitions[subject] != expected:
                raise ValueError("Subject split differs from the frozen seed policy")
    value = json.loads(
        canonical(
            {
                "version": 1,
                "purpose": "dataset-selection",
                "intendedUse": intended_use,
                "cohort": cohort,
            }
        )
    )
    return {**value, "sha256": digest(value)}


def verify_selection(selection: dict, *, intended_use: str | None = None) -> None:
    if not isinstance(selection, dict) or set(selection) != {
        "version",
        "purpose",
        "intendedUse",
        "cohort",
        "sha256",
    }:
        raise ValueError("A frozen dataset selection is required")
    if intended_use is not None and selection["intendedUse"] != intended_use:
        raise ValueError("Selection does not authorize the requested intended use")
    if selection != freeze_selection(
        selection["cohort"], intended_use=selection["intendedUse"]
    ):
        raise ValueError("Selection content does not match its immutable hash")
