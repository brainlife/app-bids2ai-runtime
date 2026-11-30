This directory is already packaged for review. The packaging command below applies to the source runtime repository.

# Brainlife BIDS2AI runtime

Public source for a service-only preparation, validation and training application.
Publishing this code does not register or enable the application in Brainlife.
`app.json` is a registration template: supply the actual service repository,
reviewed commit, administrators and private project scope, and register
`prepared`, `validation`, and `results` output datatype mappings in Warehouse
configuration. The trusted Warehouse worker supplies task dependencies and
`_outputs` for the stage. Direct user submission is not supported.

The generated model defines a PyTorch architecture with nine input channels and
61 output logits. The trusted runtime owns the training loop and checkpoints.
Actual-data policy approval and real GPU acceptance are required before enabling
pilot users. Project audit records, imaging data, trained weights and credentials
are not part of this source package. The repository still contains the pilot's
project/datatype allowlist as code; it does not confer access to that project.

From the `brainlife-lite/integrations/bids2ai-runtime` source directory, package a
local service artifact from the reviewed runtime and fork:

```sh
python3 app/package-service --fork /path/to/reviewed/BIDS2AI \
  --output /path/to/new/private-runtime-service
```

The artifact contains production runtime sources, the minimal `BundleStore`
reader, labels, a file-hash source manifest, entrypoint and image build files.
Review and publish that artifact in the Brainlife application repository; pin its
commit in Warehouse. Packaging never publishes or commits anything. `main` loads
sources exclusively from that service checkout using Python safe-path mode; it
cannot silently select a newer host-installed wrapper or a task-local module.
The copied BIDS2AI module's upstream license is preserved under
`THIRD_PARTY_LICENSES/BIDS2AI-LICENSE`.

On the dedicated JS2 host, use Python 3.11+ and install the exact dependencies in
the artifact's `requirements-host.txt` into a trusted environment. The host
environment supplies dependencies, not mutable application source. Set
`BIDS2AI_RUNTIME_PYTHON` to its absolute interpreter path and
`BIDS2AI_BUNDLE_ROOT` to the private durable volume
shared with the adapter. Task directories and sibling Amaretti dependencies must
be private to the service. Only the trusted wrapper uses the host Docker daemon.
The sandbox receives no Docker socket, bundle volume, provider keys or Mongo
credentials.

Build from the **same packaged service artifact** used by the pinned service
commit. Build the generated-code sandbox image from an operator-reviewed CUDA/PyTorch
2.10.0 base. NumPy and NiBabel are pinned by this package. The build does not
publish anything:

```sh
BIDS2AI_BASE_IMAGE='registry/reviewed-base@sha256:<actual-digest>' \
BIDS2AI_IMAGE_TAG='local/bids2ai-runtime:reviewed' ./app/build-image
```

Resolve the built image's registry digest after the operator publishes it; set
Warehouse's `runtime.image` to that immutable digest. The generated model plugin
is a runtime input, never an image build input. No placeholder digest is usable.

`BIDS2AI_SECONDS`, `BIDS2AI_MEMORY_MB`, and `BIDS2AI_CPUS` configure bounded wrapper
limits (defaults 3600 seconds, 16384 MiB and four CPUs). Both model validation and
training request the GPU. Sixty seconds of the sandbox limit are reserved for
writing final checkpoint/report records. Enforce a hard filesystem quota on the
entire task workspace: staging and prepared copies, disk-backed preparation
arrays, sandbox outputs, logs and checkpoint temporaries all count against it.

Each stage publishes `product.json` only after checking its output contract.
Preparation writes derived data under `prepared/`; model validation writes
`validation/`; training writes `results/`. Interrupted training retains a raw
checkpoint and reports `interrupted`, never `complete`. Resume copies only a
checkpoint whose byte hash matches the approved prior task. Checkpoint parsing
and generated Python imports occur exclusively inside the sandbox.

`sandbox-intent.json` records the deterministic container name before launch.
An existing intent or product is not a new submission: the supervisor must
reconcile the prior task/container, including after power loss or `SIGKILL`.
The wrapper fails closed on unsafe links, mismatched hashes or reports, invalid
dependencies, missing CUDA, sandbox failures and unapproved policy changes.
Validate the actual Docker/CUDA and storage stack before setting runtime ready.

## GPU smoke check

After installing the pinned image on the dedicated VM, run the known synthetic
probe through the same isolated GPU runner. Confirm that Docker uses the intended
local daemon first. The command never pulls images or uses project data:

```sh
BIDS2AI_RUNTIME_PYTHON=/opt/brainlife-bids2ai/bin/python ./app/gpu-smoke \
  --image 'REGISTRY/IMAGE@sha256:ACTUAL_DIGEST' \
  --workspace /srv/bids2ai/smoke/attempt-001
```

The parent directory must exist and the attempt directory must be new. A successful
`gpu-smoke-report.json` records the exact image, GPU, driver, CUDA and PyTorch
versions, finite forward/backward results and an optimizer update. The smoke check
does not approve end-to-end transfers, checkpoint recovery, isolation against
adversarial models or scientific performance. Retain failed workspaces for inspection.

## Read-only preparation evidence

Once approved inputs are staged, inspect whether NaNs occupy whole xyz peak
vectors or only some components. This records source hashes and units, affected
voxels inside/outside tract masks, and label overlap without correcting inputs:

```sh
PYTHONPATH="$PWD" /opt/brainlife-bids2ai/bin/python -P -s \
  -m bids2ai_runtime.policy_evidence \
  --inputs /srv/bids2ai/staged-inputs \
  --selection /srv/bids2ai/selection.json \
  --scratch /srv/bids2ai/audit-scratch \
  --output /srv/bids2ai/policy-evidence.json
```

Run from the pinned service checkout. Keep the evidence on controlled storage;
it contains dataset references. Complete xyz NaNs can be consistent with absent
peaks, but their counts alone do not establish a scientifically valid correction.
The audit never grants approval or assigns missing spatial units.
