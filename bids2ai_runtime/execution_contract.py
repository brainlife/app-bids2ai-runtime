"""Validate the trusted worker's task contract before resolving any dependencies."""

from __future__ import annotations

import math
import re

if __package__:
    from .execution_files import identity
else:
    from execution_files import identity


def configuration(config: dict) -> tuple[str, dict]:
    if not isinstance(config, dict):
        raise TypeError("A worker task configuration is required")
    run_id = identity(config.get("_bids2ai_run"))
    if not isinstance(config.get("_bids2ai_operation"), str) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,80}", config["_bids2ai_operation"]
    ):
        raise ValueError("A persisted worker operation identity is required")
    value = config.get("bids2ai")
    fields = {
        "protocolVersion",
        "stage",
        "modelId",
        "image",
        "recipeRevision",
        "configuration",
        "inputs",
        "selectedDatasetIds",
    }
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or value.get("protocolVersion") != 1
        or value.get("stage") not in ("prepare", "validate", "train")
        or not isinstance(value.get("modelId"), str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value["modelId"])
        or not isinstance(value.get("image"), str)
        or not re.fullmatch(r"[a-zA-Z0-9./:_-]+@sha256:[a-f0-9]{64}", value["image"])
        or not isinstance(value.get("recipeRevision"), str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value["recipeRevision"])
    ):
        raise ValueError("Unsupported or unpinned runtime configuration")
    selected = value["selectedDatasetIds"]
    if (
        not isinstance(selected, list)
        or not 20 <= len(selected) <= 500
        or len(set(selected)) != len(selected)
    ):
        raise ValueError(
            "The task requires the unique frozen training dataset selection"
        )
    for dataset_id in selected:
        identity(dataset_id)
    reviewed = value["configuration"]
    allowed = {
        "bundleId",
        "manifestId",
        "preparedManifestDigest",
        "codeDigest",
        "validationDigest",
        "seed",
        "epochs",
        "batchSize",
        "learningRate",
        "resumeTaskId",
        "checkpointDigest",
    }
    if (
        not isinstance(reviewed, dict)
        or not {"bundleId", "manifestId"} <= set(reviewed) <= allowed
    ):
        raise ValueError("Invalid reviewed runtime configuration")
    for key in (
        "bundleId",
        "manifestId",
        "preparedManifestDigest",
        "codeDigest",
        "validationDigest",
        "checkpointDigest",
    ):
        if key in reviewed:
            identity(reviewed[key], 64)
    if "resumeTaskId" in reviewed:
        identity(reviewed["resumeTaskId"])
    stage = value["stage"]
    required = (
        set()
        if stage == "prepare"
        else {
            "preparedManifestDigest",
            "codeDigest",
            "seed",
            "epochs",
            "batchSize",
            "learningRate",
        }
    )
    if stage == "train":
        required.add("validationDigest")
    if not required <= set(reviewed):
        raise ValueError("Runtime stage is missing its approved lineage or parameters")
    for key, minimum, maximum in (
        ("seed", 0, 2147483647),
        ("epochs", 1, 1000),
        ("batchSize", 1, 256),
    ):
        if key in reviewed and (
            type(reviewed[key]) is not int or not minimum <= reviewed[key] <= maximum
        ):
            raise ValueError("Runtime parameter is outside its allowed range")
    if "learningRate" in reviewed and (
        type(reviewed["learningRate"]) not in (int, float)
        or not math.isfinite(reviewed["learningRate"])
        or not 0 < reviewed["learningRate"] <= 1
    ):
        raise ValueError("Invalid learning rate")
    inputs = value["inputs"]
    allowed_inputs = (
        {"staged"}
        if stage == "prepare"
        else {"preparation"}
        if stage == "validate"
        else {"preparation", "validation", "resume"}
    )
    required_inputs = allowed_inputs - {"resume"}
    if (
        not isinstance(inputs, dict)
        or not required_inputs <= set(inputs) <= allowed_inputs
    ):
        raise ValueError("Runtime dependencies do not match the requested stage")
    resume_keys = {"resumeTaskId", "checkpointDigest"} & set(reviewed)
    if stage == "train" and (
        ("resume" in inputs and resume_keys != {"resumeTaskId", "checkpointDigest"})
        or ("resume" not in inputs and resume_keys)
    ):
        raise ValueError("Checkpoint resume needs an explicit task and content digest")
    if stage != "train" and {"resumeTaskId", "checkpointDigest"} & set(reviewed):
        raise ValueError("Only training can resume a checkpoint")
    return run_id, value


def finite_metrics(value, *, max_entries=64):
    if (
        not isinstance(value, dict)
        or len(value) > max_entries
        or any(
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", key)
            or key in ("constructor", "prototype", "__proto__")
            or type(number) not in (int, float)
            or not math.isfinite(number)
            for key, number in value.items()
        )
    ):
        raise ValueError("Invalid numeric runtime metric summary")
    return value


def product(run_id, settings, *, outcome, **fields):
    return {
        "bids2ai": {
            "protocolVersion": 1,
            "stage": settings["stage"],
            "outcome": outcome,
            "runId": run_id,
            "bundleId": settings["configuration"]["bundleId"],
            "manifestId": settings["configuration"]["manifestId"],
            **fields,
        }
    }
