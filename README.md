# Distill Forge

Distill Forge is a local-first workspace for turning a conversational dataset
into a reviewed small-language-model training run. The entire workflow lives in
the main window at `/`: dataset analysis, recipe controls, runtime preflight,
job status, logs, and artifacts. There is no separate wizard or guided-build
route.

The application makes an important distinction between planning and training:

| Mode | What it does | What it never does |
| --- | --- | --- |
| **Validate** | Parses and scores the dataset, builds a recipe, checks the host and model requirements, and records a validation report. | It does not load a base model, optimize weights, or claim that a model was trained. |
| **Train** | Runs the same checks, then performs a real PEFT LoRA optimization and writes real adapter artifacts. | It never substitutes timers, generated metrics, or placeholder adapter files for training. |

If the optional ML packages or the selected base model are unavailable, a
training job fails with an actionable error. Use Validate mode to explore the
system on a lightweight API installation.

## Run on Windows

Python 3.10 or newer is required.

```powershell
.\start_distill_forge.bat
```

The launcher creates and uses only the project-local `.venv`, installs the
lightweight workspace dependencies when needed, verifies that the requested
port is free, starts the API, and opens `http://127.0.0.1:8000/`.

Useful options can appear in any order:

```powershell
.\start_distill_forge.bat --no-browser --port 8080
.\start_distill_forge.bat --with-training
.\start_distill_forge.bat --offline --with-training --no-browser
```

- `--with-training` checks or installs the optional LoRA stack from
  `requirements-training.txt`.
- `--offline` prevents dependency downloads and forces Hugging Face and
  Transformers into offline mode. Install dependencies and cache the selected
  model before using it.
- `--host` and `--port` override `DF_HOST` and `DF_PORT`.

For a custom CUDA build, install the matching PyTorch wheel into `.venv` first,
then run the launcher with `--with-training`. The training requirements do not
force a CPU- or vendor-specific PyTorch index.

## Manual setup

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To enable Train mode:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-training.txt
```

## First validation run

1. Open the main workspace.
2. Drop `examples/support.jsonl` into the dataset panel.
3. Review detected fields, invalid rows, and the quality score.
4. Select a base model and adjust the recommended LoRA recipe.
5. Keep **Validate only** selected and start the job.
6. Inspect the stage log and validation report in the same window.

The example is intentionally tiny. It proves the data and job path; it is not
enough data for a useful production support model.

## Dataset shape

The recommended input is JSON Lines with one chat per line:

```json
{"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"How do I reset my password?"},{"role":"assistant","content":"Open account settings and choose Reset password."}]}
```

The analyzer also reports common instruction/response and prompt/completion
fields. Invalid records are reported rather than silently treated as training
examples.

## API

The browser uses the same local API available to scripts:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and application version |
| `GET` | `/api/system` | Runtime, hardware, and training capabilities |
| `GET` | `/api/overview` | Counts and recent datasets/jobs |
| `GET`, `POST` | `/api/datasets` | List or create a dataset |
| `POST` | `/api/datasets/analyze` | Analyze an uploaded JSON/JSONL file |
| `GET`, `DELETE` | `/api/datasets/{id}` | Inspect or remove a dataset |
| `POST` | `/api/recipes/recommend` | Build a transparent training recipe |
| `GET` | `/api/models` | Supported base-model choices |
| `GET`, `POST` | `/api/jobs` | List or create validation/training jobs |
| `GET` | `/api/jobs/{id}` | Job stages, logs, result, and artifacts |
| `POST` | `/api/jobs/{id}/cancel` | Request cancellation |
| `GET` | `/api/events` | Recent auditable system events |

Create a job with `execution_mode: "validate"` for planning/preflight, or
`execution_mode: "train"` for real LoRA training. A successful validation result
contains `mode: "validation_only"` and `trained: false`.

## Data and privacy

Runtime state defaults to `./var` and can be moved with `DF_DATA_DIR`. It holds
the state index plus `datasets/` and `artifacts/`. Those directories are ignored
by Git. Dataset content and training artifacts remain local unless you move
them elsewhere.

Do not train on data or model weights you are not permitted to use. Review
uploads for credentials and personal information before starting a job.

## Docker

The default image contains the workspace and validation runtime:

```powershell
docker compose up --build
```

It persists state in `./data`. Real training is intentionally not baked into
the small default image; extend the image with `requirements-training.txt` and
the appropriate PyTorch/GPU runtime for the target host.

## Tests

The focused suite exercises the API contract, temporary state isolation,
validation-only jobs, and the main frontend shell without importing training
libraries:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for component boundaries and job
invariants.
