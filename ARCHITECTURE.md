# Distill Forge architecture

## Product boundary

Distill Forge is one local web application with one primary surface. The root
document serves the model workspace; JavaScript calls a small FastAPI backend
under `/api`. Dataset inspection, recipe configuration, runtime readiness, job
progress, and artifact review stay visible in that workspace instead of being
split across a wizard.

```text
Browser at /
    |
    | HTTP + multipart uploads
    v
FastAPI application (app.main:app)
    |-- dataset parser and quality analysis
    |-- recipe recommendation and preflight
    |-- persistent job runner
    `-- optional real LoRA training adapter
              |
              v
        DF_DATA_DIR
        |-- state.json
        |-- datasets/
        `-- artifacts/
```

The API/runtime layer has no import-time dependency on PyTorch, Transformers,
PEFT, Accelerate, or Datasets. Training modules are imported only when a real
Train job reaches its training preflight.

## Main components

### Workspace frontend

The frontend is a static, responsive application served by FastAPI. It owns
presentation and transient form state, but the API remains the source of truth
for datasets, recipes, capabilities, jobs, and events. A page refresh can
reconstruct the workspace from `/api/overview`, `/api/datasets`, and
`/api/jobs`.

### Dataset service

The service accepts JSON or JSONL, recognizes supported conversation and
instruction pairs, reports bad rows, and persists normalized source data only
when requested. Analysis produces explicit counts, detected fields, preview
records, and a bounded quality score.

Dataset deletion targets one dataset ID. It must not recursively remove the
configured data root or artifacts belonging to unrelated jobs.

### Recipe and preflight service

A recipe is a serializable description of the proposed run: base model,
execution mode, epochs, LoRA rank, maximum sequence length, and other supported
settings. Recommendations are deterministic defaults that the user can edit.

Preflight checks the selected mode:

- Validate checks dataset integrity, configuration ranges, disk/runtime facts,
  and whether Train mode could be attempted.
- Train additionally requires the optional ML imports and accessible base-model
  files. Offline mode accepts local/cache access only.

A recipe recommendation is not evidence that model optimization occurred.

### Job runner

Jobs are persisted before background execution so clients can immediately poll
them. A job exposes a status, stage list, append-only log entries, timestamps,
result, error, and artifact metadata. Terminal states are `completed`, `failed`,
and `cancelled`.

The validation path performs real parsing and preflight work, then completes
with:

```json
{
  "mode": "validation_only",
  "trained": false
}
```

The training path invokes a real PEFT LoRA pipeline. Completion is allowed only
after optimization and adapter serialization succeed. Missing dependencies,
unavailable model weights, invalid records, cancellation, and training errors
are terminal failures or cancellations—not simulated success.

### Persistence

`DF_DATA_DIR` defaults to `./var`. The backend creates only its known
`state.json`, `datasets/`, and `artifacts/` children. Tests set the variable to a
temporary directory before importing the application, which prevents test state
from touching a developer's runs.

State writes should use a lock and atomic replacement so a process interruption
does not leave partial JSON. IDs, filenames, and user labels must be validated
before they become filesystem paths.

## API contract

All application endpoints use the `/api` prefix and JSON responses except the
multipart analyzer.

- `GET /api/health` returns `status`, `app`, `version`, and `time`.
- `GET /api/system` returns runtime/hardware details and the `validate`,
  `lora_training`, `cuda`, and `offline_model_loading` capability flags.
- `GET /api/overview` returns aggregate stats plus recent jobs and datasets.
- Dataset endpoints list, create, analyze, fetch, and delete datasets.
- `POST /api/recipes/recommend` returns `recipe`, `warnings`, `reasoning`, and
  `ready`.
- Model endpoints expose curated base-model metadata without downloading
  weights.
- Job endpoints list, create, fetch, and cancel jobs.
- `GET /api/events` exposes recent actions for diagnostics.

Errors use an appropriate HTTP status and a useful `detail`; callers must not
infer success from HTTP 200 when a job itself has a failed status.

## Execution sequence

```text
upload/analyze
      |
      v
persist dataset ---> recommend/edit recipe
                           |
                           v
                      create job
                       /      \
              validate        train
                 |              |
          parse + preflight   strict preflight
                 |              |
           report only       real LoRA optimize
                 |              |
        trained = false      serialize adapter
                       \      /
                      terminal job
```

Cancellation is cooperative. The runner checks the persisted cancellation flag
between expensive stages and, where supported, during training callbacks.

## Operational profiles

- **Workspace profile:** `requirements.txt`; UI, API, dataset analysis, recipes,
  and Validate jobs.
- **Training profile:** workspace plus `requirements-training.txt`; real LoRA on
  CPU or on the PyTorch-visible accelerator.
- **Offline profile:** no installation or model-network access; all required
  packages and selected model files must already be local.
- **Container profile:** lightweight workspace/Validate runtime with state
  mounted at `/data`. Training images should be built for a specific hardware
  runtime rather than hiding a large generic stack in the default image.

## Security and trust

The default bind address is loopback. Exposing `0.0.0.0` places the unauthenticated
local API on the network and should be done only behind an access-controlled
proxy. Uploaded content is untrusted: limit file sizes, reject path traversal,
parse data rather than execute it, and avoid rendering dataset text as raw HTML.
