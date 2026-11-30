"""Trusted Brainlife task wrapper; generated code executes only in the sandbox."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import signal
from pathlib import Path

if __package__:
    from . import artifacts, sandbox
    from .data_policy import canonical, digest
    from .execution_contract import configuration, finite_metrics, product
    from .execution_files import (
        copy_file,
        copy_tree,
        dependency,
        identity,
        read_json,
        sandbox_permissions,
    )
    from .manifest import hash_file, safe_path, write_manifest
    from .prepare_inputs import prepare, prepared_result, verify_prepared_inputs
    from .selection_manifest import verify_selection
else:
    import artifacts
    import sandbox
    from data_policy import canonical, digest
    from execution_contract import configuration, finite_metrics, product
    from execution_files import (
        copy_file,
        copy_tree,
        dependency,
        identity,
        read_json,
        sandbox_permissions,
    )
    from manifest import hash_file, safe_path, write_manifest
    from prepare_inputs import prepare, prepared_result, verify_prepared_inputs
    from selection_manifest import verify_selection


ENTRY = "from bids2ai_runtime.training import main\nmain()\n"
IDENTITIES = ("runId", "bundleId", "manifestId", "preparedManifestDigest", "codeDigest")
ARTIFACTS = {
    "plugin.py": "code",
    "checkpoint.pt": "checkpoint",
    "manifest.json": "manifest",
    "metrics.json": "metrics",
    "report.md": "report",
    "training_config.json": "code",
}


def _selected(selection, expected):
    verify_selection(selection, intended_use="training")
    selected = {
        case[key]
        for case in selection["cohort"]["cases"]
        for key in ("peaksDatasetId", "tractMasksDatasetId")
    }
    if selected != set(expected):
        raise ValueError("Bundle selection differs from the worker-authorized datasets")


def _stage(task, settings, destination):
    staged = settings["inputs"]["staged"]
    if not isinstance(staged, list) or not 1 <= len(staged) <= 500:
        raise ValueError("Selected input staging references are required")
    entries = {}
    for entry in staged:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"id", "outputs"}
            or not isinstance(entry["outputs"], list)
        ):
            raise ValueError("Invalid staging task reference")
        identity(entry["id"])
        for output in entry["outputs"]:
            if (
                not isinstance(output, dict)
                or set(output) != {"datasetId", "subdir"}
                or output["datasetId"] != output["subdir"]
                or output["datasetId"] in entries
            ):
                raise ValueError("Invalid or duplicate staged dataset mapping")
            entries[identity(output["datasetId"])] = entry["id"]
    if set(entries) != set(settings["selectedDatasetIds"]):
        raise ValueError("Stage references must exactly cover the authorized selection")
    destination.mkdir(mode=0o700)
    for dataset_id, task_id in entries.items():
        copy_tree(dependency(task, task_id, dataset_id), destination / dataset_id)


def _reference(task, settings, key, subdir):
    reference = settings["inputs"][key]
    if (
        not isinstance(reference, dict)
        or set(reference) != {"taskId", "subdir"}
        or reference["subdir"] != subdir
    ):
        raise ValueError("Unexpected runtime dependency output")
    return dependency(task, reference["taskId"], subdir)


def _prepare(task, run_id, settings, bundle):
    payload = bundle["payload"]
    if set(payload) not in (
        {"version", "kind", "runId", "selection", "dataPolicy"},
        {"version", "kind", "runId", "selection", "dataPolicy", "approvedPolicyDigest"},
    ):
        raise ValueError("Unexpected preparation bundle fields")
    _selected(payload["selection"], settings["selectedDatasetIds"])
    staging = task / "staged-inputs"
    _stage(task, settings, staging)
    output = task / "prepared"
    manifest = prepare(
        staging,
        payload["selection"],
        payload["dataPolicy"],
        output,
        approved_policy_sha256=payload.get("approvedPolicyDigest"),
    )
    write_manifest(
        output / "source-bundle.json",
        {
            "runId": run_id,
            **bundle["reference"],
            "preparedManifestDigest": manifest["sha256"],
        },
    )
    return product(run_id, settings, outcome="ready", **prepared_result(manifest))


def _prepared(task, run_id, settings, bundle, bundles, destination):
    copy_tree(_reference(task, settings, "preparation", "prepared"), destination)
    manifest = read_json(safe_path(destination, "manifest.json"), limit=128 * 1024**2)
    expected = settings["configuration"]["preparedManifestDigest"]
    verify_prepared_inputs(destination / "inputs", manifest, expected_sha256=expected)
    _selected(manifest["selection"], settings["selectedDatasetIds"])
    source = read_json(safe_path(destination, "source-bundle.json"), limit=1024)
    if (
        set(source) != {"runId", "bundleId", "manifestId", "preparedManifestDigest"}
        or source["runId"] != run_id
        or source["preparedManifestDigest"] != expected
    ):
        raise ValueError("Preparation belongs to another run or manifest")
    original = bundles.load(run_id, identity(source["bundleId"], 64))
    if (
        original["reference"]["manifestId"] != source["manifestId"]
        or original["payload"]["kind"] != "prepare"
        or original["payload"]["selection"] != manifest["selection"]
        or original["payload"]["dataPolicy"] != manifest["dataPolicy"]
        or bundle["payload"]["selectionManifestId"] != source["manifestId"]
    ):
        raise ValueError(
            "Preparation differs from the immutable approved source bundle"
        )
    return manifest


def _validation(report, request):
    keys = {
        "version",
        "kind",
        "identity",
        "parameters",
        "parameterCount",
        "labelCount",
        "loss",
        "sha256",
    }
    if (
        not isinstance(report, dict)
        or set(report) != keys
        or report["version"] != 1
        or report["kind"] != "generated-model-validation"
        or report["identity"] != {key: request[key] for key in IDENTITIES}
        or report["parameters"] != request["parameters"]
        or type(report["parameterCount"]) is not int
        or not 1 <= report["parameterCount"] <= 20_000_000
        or report["labelCount"] != 61
        or type(report["loss"]) not in (int, float)
        or not math.isfinite(report["loss"])
        or report["loss"] < 0
        or report["sha256"]
        != digest({key: value for key, value in report.items() if key != "sha256"})
    ):
        raise ValueError(
            "Generated-model validation report is invalid or has changed lineage"
        )
    return report["sha256"]


def _code_digest(path, expected):
    actual = hash_file(path, max_bytes=128 * 1024)["sha256"]
    if actual != expected:
        raise ValueError("Generated code differs from its approved bundle")


def _training_result(outputs, request, prepared):
    result = read_json(safe_path(outputs, "runtime-result.json"), limit=16384)
    if (
        not isinstance(result, dict)
        or set(result) != {"outcome", "metrics", "checkpointDigest"}
        or result["outcome"] not in ("complete", "interrupted")
    ):
        raise ValueError(
            "Training did not produce a valid completion or interruption record"
        )
    metrics = finite_metrics(result["metrics"])
    if result["outcome"] == "complete" and not metrics:
        raise ValueError("Completed training requires metrics")
    declared = read_json(safe_path(outputs, "artifacts.json"), limit=16384)
    if (
        not isinstance(declared, dict)
        or set(declared) != {"status", "artifacts"}
        or declared["status"] != result["outcome"]
        or not isinstance(declared["artifacts"], list)
        or len(declared["artifacts"]) != len(ARTIFACTS)
        or any(
            not isinstance(item, dict) or set(item) != {"path", "kind"}
            for item in declared["artifacts"]
        )
        or {item["path"]: item["kind"] for item in declared["artifacts"]} != ARTIFACTS
    ):
        raise ValueError(
            "Training artifact declarations do not match the trusted contract"
        )
    if result["outcome"] == "complete":
        artifacts.validate_result(outputs, declared, max_bytes=3 * 1024**3)
    # Interrupted results have the same files but are never labelled complete.
    for name in ARTIFACTS:
        hash_file(
            safe_path(outputs, name),
            max_bytes=2 * 1024**3 if name == "checkpoint.pt" else 128 * 1024**2,
        )
    if read_json(safe_path(outputs, "training_config.json"), limit=16384) != request:
        raise ValueError("Training configuration changed inside the sandbox")
    if read_json(safe_path(outputs, "manifest.json"), limit=128 * 1024**2) != prepared:
        raise ValueError("Training did not preserve the approved prepared manifest")
    full_metrics = finite_metrics(
        read_json(safe_path(outputs, "metrics.json"), limit=16384), max_entries=100
    )
    summary_keys = {
        "completed_epochs",
        "test_loss",
        "test_dice_macro",
        "best_validation_dice_macro",
    }
    if {
        key: value for key, value in full_metrics.items() if key in summary_keys
    } != metrics:
        raise ValueError("Training metric records disagree")
    _code_digest(safe_path(outputs, "plugin.py"), request["codeDigest"])
    if hash_file(safe_path(outputs, "checkpoint.pt"), max_bytes=2 * 1024**3)[
        "sha256"
    ] != identity(result["checkpointDigest"], 64):
        raise ValueError("Checkpoint content does not match its completion record")
    return result


def _sandbox(task, run_id, settings, bundle, bundles, limits, runner, operation):
    payload, reviewed = bundle["payload"], settings["configuration"]
    if (
        set(payload)
        != {
            "version",
            "kind",
            "runId",
            "selectionManifestId",
            "preparedManifestDigest",
            "proposal",
            "codeContract",
        }
        or payload["codeContract"] != "torch-model-v1"
        or payload["preparedManifestDigest"] != reviewed["preparedManifestDigest"]
    ):
        raise ValueError("Unsupported generated-code bundle")
    proposal = payload["proposal"]
    if (
        not isinstance(proposal, dict)
        or set(proposal) != {"modelId", "seed", "epochs", "batchSize", "learningRate"}
        or proposal["modelId"] != settings["modelId"]
        or any(
            proposal[key] != reviewed[key]
            for key in ("seed", "epochs", "batchSize", "learningRate")
        )
    ):
        raise ValueError("Generated-code parameters differ from the approved proposal")
    if bundle["reference"]["codeDigest"] != reviewed["codeDigest"]:
        raise ValueError("Code bundle differs from the reviewed source hash")
    if limits.seconds <= 60:
        raise ValueError(
            "Sandbox limit must reserve at least 60 seconds for durable outputs"
        )
    workspace = task / "sandbox"
    workspace.mkdir(mode=0o700)
    for name in ("code", "inputs", "outputs", "logs"):
        (workspace / name).mkdir(mode=0o700)
    prepared = _prepared(
        task, run_id, settings, bundle, bundles, workspace / "inputs/prepared"
    )
    request = {
        "stage": settings["stage"],
        "runId": run_id,
        "image": settings["image"],
        "recipeRevision": settings["recipeRevision"],
        **{
            key: reviewed[key]
            for key in (
                "bundleId",
                "manifestId",
                "preparedManifestDigest",
                "codeDigest",
            )
        },
        "parameters": {
            key: reviewed[key]
            for key in ("seed", "epochs", "batchSize", "learningRate")
        },
        "seconds": limits.seconds - 60,
        "requireGpu": True,
    }
    if settings["stage"] == "train":
        validation = _reference(task, settings, "validation", "validation")
        report = read_json(safe_path(validation, "validation.json"), limit=16384)
        if _validation(report, request) != reviewed["validationDigest"]:
            raise ValueError("Training requires the exact approved validation report")
        _code_digest(safe_path(validation, "plugin.py"), request["codeDigest"])
        request["validationDigest"] = reviewed["validationDigest"]
        if "resume" in settings["inputs"]:
            if settings["inputs"]["resume"]["taskId"] != reviewed["resumeTaskId"]:
                raise ValueError(
                    "Checkpoint task differs from the approved resume source"
                )
            prior = _reference(task, settings, "resume", "results")
            checkpoint = safe_path(prior, "checkpoint.pt")
            if (
                hash_file(checkpoint, max_bytes=2 * 1024**3)["sha256"]
                != reviewed["checkpointDigest"]
            ):
                raise ValueError(
                    "Checkpoint bytes differ from the approved resume digest"
                )
            copy_file(
                checkpoint,
                workspace / "inputs/resume/checkpoint.pt",
                max_bytes=2 * 1024**3,
            )
    (workspace / "code/plugin.py").write_text(bundle["files"]["plugin.py"])
    (workspace / "code/entry.py").write_text(ENTRY)
    write_manifest(workspace / "code/request.json", request)
    sandbox_permissions(workspace)
    name = (
        "bids2ai-"
        + hashlib.sha256(
            canonical(
                {
                    "runId": run_id,
                    "operation": operation,
                    "bundleId": reviewed["bundleId"],
                    "stage": settings["stage"],
                }
            )
        ).hexdigest()[:32]
    )
    write_manifest(
        task / "sandbox-intent.json",
        {"name": name, "image": settings["image"], **request},
    )
    status = runner(
        workspace, settings["image"], "entry.py", limits, name=name, gpu=True
    )
    if status != 0:
        raise RuntimeError(
            "Generated runtime exited unsuccessfully; inspect the private bounded log"
        )
    outputs, final = (
        workspace / "outputs",
        task / ("validation" if settings["stage"] == "validate" else "results"),
    )
    final.mkdir(mode=0o700)
    log_path = workspace / "logs" / f"{name}.log"
    archived_log = False
    if (
        log_path.exists()
        and safe_path(workspace / "logs", log_path.name).stat().st_size
    ):
        copy_file(log_path, final / "execution.log", max_bytes=limits.log_bytes)
        archived_log = True
    lineage = {key: request[key] for key in ("preparedManifestDigest", "codeDigest")}
    if settings["stage"] == "validate":
        report = read_json(safe_path(outputs, "validation.json"), limit=16384)
        lineage["validationDigest"] = _validation(report, request)
        _code_digest(safe_path(outputs, "plugin.py"), request["codeDigest"])
        for name in ("validation.json", "plugin.py"):
            copy_file(safe_path(outputs, name), final / name, max_bytes=128 * 1024)
        return product(run_id, settings, outcome="ready", **lineage)
    result = _training_result(outputs, request, prepared)
    for name in (*ARTIFACTS, "runtime-result.json"):
        copy_file(safe_path(outputs, name), final / name, max_bytes=2 * 1024**3)
    declared = read_json(safe_path(outputs, "artifacts.json"), limit=16384)
    if archived_log:
        declared["artifacts"].append({"path": "execution.log", "kind": "log"})
    write_manifest(final / "artifacts.json", declared)
    return product(
        run_id,
        settings,
        **result,
        **lineage,
        validationDigest=request["validationDigest"],
    )


def execute(task: Path, bundles, *, limits=None, runner=sandbox.run):
    task = Path(task)
    if task.is_symlink() or not task.is_dir():
        raise ValueError("Use an ordinary private task directory")
    task = task.resolve(strict=True)
    config = read_json(safe_path(task, "config.json"), limit=256 * 1024)
    run_id, settings = configuration(config)
    bundle = bundles.load(run_id, settings["configuration"]["bundleId"])
    if (
        bundle["reference"]["manifestId"] != settings["configuration"]["manifestId"]
        or bundle["payload"]["runId"] != run_id
        or bundle["payload"]["kind"]
        != ("prepare" if settings["stage"] == "prepare" else "code")
    ):
        raise ValueError(
            "Task bundle does not match the immutable approved configuration"
        )
    if (task / "product.json").exists() or (task / "sandbox-intent.json").exists():
        raise ValueError(
            "An existing task attempt requires reconciliation; do not submit it twice"
        )
    limits = limits or sandbox.Limits()
    limits.validate()
    result = (
        _prepare(task, run_id, settings, bundle)
        if settings["stage"] == "prepare"
        else _sandbox(
            task,
            run_id,
            settings,
            bundle,
            bundles,
            limits,
            runner,
            config["_bids2ai_operation"],
        )
    )
    if len(canonical(result["bids2ai"])) > 16384:
        raise ValueError("Runtime product exceeds its metadata limit")
    write_manifest(task / "product.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=Path.cwd())
    args = parser.parse_args()

    def interrupted(_signum, _frame):
        # Python stack unwinding lets sandbox.run remove its owned container.
        # SIGKILL/power loss still require persisted-intent reconciliation.
        raise InterruptedError("Runtime task was stopped")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        from bids2ai.hosted_bundles import BundleStore

        limits = sandbox.Limits(
            seconds=int(os.environ.get("BIDS2AI_SECONDS", "3600")),
            memory_mb=int(os.environ.get("BIDS2AI_MEMORY_MB", "16384")),
            cpus=int(os.environ.get("BIDS2AI_CPUS", "4")),
        )
        execute(
            args.task, BundleStore(os.environ["BIDS2AI_BUNDLE_ROOT"]), limits=limits
        )
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Trusted runtime failed: {error}\n")
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
