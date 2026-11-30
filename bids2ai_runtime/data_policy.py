"""Reviewed, content-bound data corrections; these records do not grant approval.

The trusted caller must obtain the approved policy hash from its authorization
state. A policy's reviewer/reference fields record provenance, not authority.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .inspect_inputs import InputContract
else:
    from inspect_inputs import InputContract


def canonical(value: dict) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def digest(value: dict) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def pilot_labels() -> list[str]:
    """Audited filename order, not a claim of pretrained-model label compatibility."""
    return json.loads(Path(__file__).with_name("pilot-labels.json").read_text())


def strict_policy() -> dict:
    return {
        "version": 1,
        "recipeId": "tractseg2d-pilot-v1",
        "expectedChannels": 9,
        "expectedOrientation": None,
        "spatialUnit": "mm",
        "labelNames": pilot_labels(),
        "nonfinite": {"mode": "reject"},
        "unknownUnits": {"mode": "reject"},
    }


def _review(value: dict) -> None:
    if not isinstance(value, dict) or set(value) != {"reference", "reviewedBy"}:
        raise ValueError(
            "A correction requires an explicit review reference and reviewer"
        )
    if any(
        not isinstance(text, str) or not text.strip() or len(text) > 512
        for text in value.values()
    ):
        raise ValueError("Invalid correction review record")


def validate_policy(
    policy: dict, *, approved_policy_sha256: str | None = None
) -> InputContract:
    keys = {
        "version",
        "recipeId",
        "expectedChannels",
        "expectedOrientation",
        "spatialUnit",
        "labelNames",
        "nonfinite",
        "unknownUnits",
    }
    if (
        not isinstance(policy, dict)
        or set(policy) != keys
        or policy.get("version") != 1
        or policy.get("recipeId") != "tractseg2d-pilot-v1"
        or policy.get("expectedChannels") != 9
        or policy.get("spatialUnit") != "mm"
        or policy.get("labelNames") != pilot_labels()
    ):
        raise ValueError("Use the explicit pilot recipe and its audited 61-label order")
    contract = InputContract(
        policy["expectedChannels"],
        policy["expectedOrientation"],
        tuple(policy["labelNames"]),
        policy["spatialUnit"],
    )
    contract.validate()
    correcting = False
    for key, mode in (("nonfinite", "nan_fill"), ("unknownUnits", "set_proven")):
        action = policy[key]
        if not isinstance(action, dict):
            raise TypeError("Invalid data correction policy")
        if action == {"mode": "reject"}:
            continue
        expected = {
            "mode",
            "review",
            "files",
            "value" if key == "nonfinite" else "unit",
        }
        if set(action) != expected or action.get("mode") != mode:
            raise ValueError(
                "Unsupported data correction; defaults reject nonfinite values and unknown units"
            )
        if key == "nonfinite" and (
            type(action["value"]) not in (int, float) or action["value"] != 0
        ):
            raise ValueError(
                "The reviewed nan_fill recipe supports zero only; infinity is always rejected"
            )
        if key == "unknownUnits" and action["unit"] != contract.spatial_unit:
            raise ValueError(
                "Proven units must equal the recipe units; no rescaling is implemented"
            )
        _review(action["review"])
        files = action["files"]
        if not isinstance(files, list) or not 1 <= len(files) <= 15500:
            raise ValueError("A correction must name its exact source files")
        seen = set()
        for file in files:
            expected_file = {"path", "sha256"} | (
                {"evidenceReference"} if key == "unknownUnits" else set()
            )
            if not isinstance(file, dict) or set(file) != expected_file:
                raise ValueError(
                    "Correction files require paths, source hashes and unit evidence where applicable"
                )
            pattern = (
                r"[a-f0-9]{24}/peaks\.nii\.gz"
                if key == "nonfinite"
                else (
                    r"[a-f0-9]{24}/(?:peaks\.nii\.gz|masks/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.nii(?:\.gz)?)"
                )
            )
            if (
                not isinstance(file["path"], str)
                or not re.fullmatch(pattern, file["path"])
                or file["path"] in seen
                or not isinstance(file["sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", file["sha256"])
            ):
                raise ValueError("Correction paths and hashes must be unique and valid")
            if key == "unknownUnits" and (
                not isinstance(file["evidenceReference"], str)
                or not file["evidenceReference"].strip()
                or len(file["evidenceReference"]) > 2000
            ):
                raise ValueError(
                    "Spatial units require external provenance evidence, not geometric inference"
                )
            seen.add(file["path"])
        correcting = True
    if len(canonical(policy)) > 8 * 1024**2:
        raise ValueError("Data policy is too large")
    if correcting and approved_policy_sha256 != digest(policy):
        raise ValueError(
            "Corrections require the exact policy hash approved by the trusted caller"
        )
    if approved_policy_sha256 is not None and approved_policy_sha256 != digest(policy):
        raise ValueError("Approved data policy hash differs from the supplied policy")
    return contract


def correction_for(
    policy: dict, key: str, relative: str, source_hash: str
) -> dict | None:
    action = policy[key]
    if action["mode"] == "reject":
        return None
    file = next((file for file in action["files"] if file["path"] == relative), None)
    if file is None:
        return None
    if file["sha256"] != source_hash:
        raise ValueError("Source content differs from the reviewed correction evidence")
    return file
