# Distill Forge

Distill Forge is a local, chat-guided workflow for turning teacher responses in JSON into a smaller task-specific language model. The wizard asks what you are building, helps choose a student and tuning profile, validates the dataset, runs fine-tuning, and exposes downloadable LoRA, safetensors, and GGUF artifacts.

This repository is a **single-user local MVP**, not a hosted multi-tenant training service. Its lightweight validation, orchestration, packaging, and test paths can run without a GPU. Real teacher calls, model downloads, LoRA/QLoRA training, adapter merging, and GGUF conversion require your own configured environment. Those GPU-dependent paths were not executed in the environment where this version was assembled; validate them on your exact hardware and dependency versions before relying on an artifact.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the component design, current boundaries, security model, and a production deployment path.

## What the product does

The primary experience is the browser wizard served by FastAPI:

1. Describe the task.
2. Upload a UTF-8 JSON dataset and review server-side shape, row, privacy-warning, filter, and split results.
3. Choose the intended deployment target, then a curated student and base parameter size.
4. Choose a training profile or its concrete PEFT method, LoRA rank/estimated trainable parameters, epochs, and sequence length.
5. Choose response distillation or advanced logit KD and configure the teacher when required.
6. Select export formats and review rights plus runtime readiness.
7. Submit a structured job, watch the real pipeline states, and download only artifacts returned by the server.

The wizard configures training; it is not a live inference chat service and it does not invent training examples in the browser. Prompt-only rows can be completed by a configured teacher during the pipeline.

## Two different meanings of “distillation”

| Mode | What happens | Teacher access | Use when |
| --- | --- | --- | --- |
| Response distillation (`sft`) | The student is fine-tuned on teacher-written responses using LoRA or QLoRA. Responses may already be in JSON or may be generated from prompt-only rows. | Paired JSON, a black-box API, or a local model | Almost every project; this is the recommended mode |
| Logit knowledge distillation (`kd`) | Training combines hard-label loss with token-level matching of the teacher’s probability distribution. | Open teacher weights loaded locally | Teacher and student are from the same release and have exactly identical tokenizer vocabularies |

Response distillation transfers behavior through text. It does **not** copy hidden states or logits from Claude, GPT, or another closed API. True logit KD is substantially more memory-intensive because teacher and student must be available during training. The implementation compares the complete tokenizer vocabulary mapping and rejects incompatible pairs; cross-family or cross-tokenizer KD is not implemented.

## Supported JSON

The top level may be an array or an object containing a `data`, `records`, or `examples` array. Valid shapes may be mixed in one upload; every valid row is normalized independently, while invalid rows are reported and excluded.

Prompt only — requires a teacher provider:

```json
{"prompt": "Explain evaporation to a ten-year-old.", "system": "Use simple language."}
```

Prompt and teacher response:

```json
{"prompt": "What is 2 + 2?", "response": "4"}
```

Chat messages — must contain at least one user and one assistant turn:

```json
{
  "messages": [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "4"}
  ]
}
```

Alpaca style:

```json
{"instruction": "Summarize the text.", "input": "Long text...", "output": "Short summary."}
```

Validation performs shape checks, exact-record deduplication, character-length filtering, and a deterministic train/validation split. It also warns on simple email-like strings, common API-key patterns, and private-key headers. That warning is regex-based and does not block submission or replace a real privacy/secret scan. Datasets with 20 or fewer retained records have no held-out split; their evaluation is explicitly labeled a training-data smoke test, not independent evidence of quality.

## Student and tuning choices

The API currently accepts only curated student keys:

| Key | Model | Approximate size | Approximate QLoRA VRAM shown by the wizard |
| --- | --- | ---: | ---: |
| `tiny` | `Qwen/Qwen2.5-0.5B-Instruct` | 0.5B | 4 GB |
| `compact` | `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | 6 GB |
| `small` | `Qwen/Qwen2.5-3B-Instruct` | 3B | 8 GB |
| `medium` | `Qwen/Qwen2.5-7B-Instruct` | 7B | 14 GB |
| `large` | `Qwen/Qwen2.5-14B-Instruct` | 14B | 24 GB |

These are planning estimates, not guarantees. Actual memory depends on sequence length, batch size, CUDA/PyTorch versions, attention implementation, and GPU architecture. Catalog license labels are informational; verify the current model card and license yourself.

Wizard profiles map to concrete settings:

| Profile | Method | LoRA rank | Epochs | Maximum sequence length |
| --- | --- | ---: | ---: | ---: |
| Fast | QLoRA | 8 | 2 | 1,024 |
| Balanced | QLoRA | 16 | 3 | 2,048 |
| High quality | QLoRA | 32 | 4 | 4,096 |

The HTTP API accepts LoRA or QLoRA, ranks `4/8/16/32/64`, `1–10` epochs, and context lengths `512/1024/2048/4096`. “Trainable parameters” are controlled through the adapter method and rank; the base student parameter count is separate. Before training, the wizard estimates adapter parameters as the catalog’s `lora_parameters_per_rank × rank`. After the real model loads, `train.py` counts the exact `requires_grad` and total loaded parameters, writes them to `training_metrics.json`, and exposes them on job status. Treat the catalog number as planning guidance and the completed run’s `parameter_counts` as authoritative.

## Quick start: API and validation only

Use this setup to inspect the UI, validate JSON, view the model catalog, and exercise the standard-library tests. If you submit a job whose selected runtime is unavailable, the API returns `503` before creating the job: it does not enqueue work that is already known to be impossible.

Requirements: Python 3.10 or newer.

```bash
cd distill-forge
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:       source .venv/bin/activate
python -m pip install -r requirements-api.txt
cp .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --env-file .env
```

On Windows, replace `cp .env.example .env` with:

```powershell
Copy-Item .env.example .env
```

Open `http://127.0.0.1:8000/`. API documentation is at `http://127.0.0.1:8000/docs`; `GET /api/system` reports detected packages, CUDA, teacher credentials, upload limits, and llama.cpp readiness.

## Full ML installation

Real training needs model downloads, substantial disk space, and normally an NVIDIA CUDA GPU. QLoRA specifically requires CUDA and `bitsandbytes`.

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --env-file .env
```

Install the PyTorch build that matches your CUDA driver/platform; a generic resolver does not guarantee a CUDA-enabled wheel on every host. Check `/api/system`: `lora_training_ready` covers the core ML packages, while `qlora_training_ready` and the default `training_ready` additionally require `bitsandbytes` and CUDA. Job creation also preflights the selected teacher and GGUF tooling and returns `503` if they are unavailable. The dependency files use version ranges, with some dependencies only lower-bounded, rather than a lockfile. For repeatable work, create and test a pinned lock for your CUDA driver, PyTorch build, Transformers/PEFT versions, and target models.

The low-level `quickstart.py` example assumes paired response data and a fully configured ML/export environment. The browser/API path is the canonical path for prompt-only teacher generation and validation.

## Environment variables

| Variable | Purpose | Default/behavior |
| --- | --- | --- |
| `DISTILL_FORGE_RUNS` | SQLite database, uploads, intermediates, and artifacts | `<project>/runs` |
| `DISTILL_FORGE_MAX_UPLOAD_MB` | Maximum uploaded JSON size | `100` |
| `DISTILL_FORGE_MAX_RECORDS` | Maximum records in one parsed dataset | `100000` |
| `DISTILL_FORGE_CORS_ORIGINS` | Comma-separated allowed browser origins | No CORS middleware when empty |
| `HF_TOKEN` | Access to gated Hugging Face models | Optional unless a model is gated |
| `ANTHROPIC_API_KEY` | Anthropic prompt completion | Required only for that provider |
| `OPENAI_API_KEY` | OpenAI-compatible authentication | Optional for unauthenticated local endpoints |
| `OPENAI_BASE_URL` | OpenAI-compatible API root | `https://api.openai.com/v1` |
| `LLAMA_CPP_DIR` | Built llama.cpp checkout containing converter and quantizer | Required for GGUF |

API keys stay server-side, but the local MVP stores neither per-user credentials nor tenant boundaries. Avoid placing secrets directly in datasets or logs.

## GGUF prerequisites

Adapter ZIP export does not need llama.cpp. Merged safetensors needs enough CPU RAM and disk space to load and copy the base model. GGUF additionally needs a compatible local llama.cpp checkout:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
python -m pip install -r requirements.txt
cmake -B build
cmake --build build --config Release -j
```

Set `LLAMA_CPP_DIR` to that checkout. Distill Forge expects `convert_hf_to_gguf.py` plus `llama-quantize` under `build/bin`, `build/bin/Release`, or the checkout root. The supported API quantizations are Q4_K_M, Q5_K_M, and Q8_0.

## Docker

The supplied image combines the API and one GPU worker for local use:

```bash
cp .env.example .env
docker compose up --build
```

You need a working NVIDIA driver, NVIDIA Container Toolkit, Docker GPU access, and enough storage for models and run artifacts. Compose persists runs and the Hugging Face cache in the `distill-runs` and `hf-cache` named volumes. It mounts `${LLAMA_CPP_DIR}` from the **host** at `/opt/llama.cpp` in the container, so set it to a real host checkout before requesting GGUF. The mounted converter and quantizer must be Linux-compatible; a Windows `.exe` build cannot run inside the Linux container. The Dockerfile installs build tools but does not clone or build llama.cpp for you.

## Pipeline and artifacts

Jobs progress through:

```text
uploaded → validating → generating_teacher_data → training → evaluating → exporting → ready
                         any active stage may transition to failed
```

Evaluation generates up to eight deterministic adapter outputs and applies basic empty/repetition/refusal checks. This catches obvious failures; it is not a task benchmark, safety evaluation, or proof that the student matches the teacher.

Every successful export includes a downloadable LoRA adapter ZIP, even when the main requested format is merged safetensors or GGUF. Optional artifacts are:

- `student-adapter.zip` — small PEFT adapter; requires the exact compatible base model at inference time.
- `student-safetensors.zip` — merged Hugging Face model for runtimes such as vLLM/TGI; much larger.
- `student-Q4_K_M.gguf`, `student-Q5_K_M.gguf`, or `student-Q8_0.gguf` — quantized model files for llama.cpp-compatible runtimes.
- `MANIFEST.json`, `PROVENANCE.json`, and `checksums.sha256` — model/dataset provenance, execution metadata, and integrity hashes.
- `training_metrics.json` — exact trainable/loaded parameter counts plus Trainer metrics from the completed run.
- `evaluation.json` and `detection_report.json` — evaluation scope and dataset-processing report.

For a native run, artifacts are stored under `runs/<job-id>/` and remain there until you remove them. Docker Compose stores that directory in the `distill-runs` named volume. The MVP has no quota, expiry, remote backup, or automatic cleanup.

## Tests

The shipped tests are plain Python scripts and intentionally avoid downloading models:

```bash
python -m compileall app tests
for file in tests/test_*.py; do python "$file" || exit 1; done
```

PowerShell equivalent:

```powershell
python -m compileall app tests
Get-ChildItem tests\test_*.py | ForEach-Object { python $_.FullName; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
```

With the API dependencies installed, also run the browser-script and HTTP contract checks:

```powershell
node tests\check_frontend.mjs
python tests\api_smoke.py
```

The suite covers schema normalization, mixed shapes, data preparation, job-state behavior, basic evaluation heuristics, routing utilities, SDK plumbing, export packaging/checksums, browser/API field compatibility, route serving, and early runtime rejection. It does not exercise external teacher APIs, download base weights, train on a GPU, merge a real adapter, or run llama.cpp conversion.

## API summary

- `GET /api/models` — student catalog, profiles, formats, and mode descriptions.
- `GET /api/system` — local readiness and limits.
- `POST /api/datasets/validate` — validate an uploaded JSON file without starting training.
- `POST /api/jobs` — validate the structured form and runtime, then save `job_spec.json` and start a local job; known readiness failures return `503` before job creation.
- `GET /api/jobs/{job_id}` — state, a truncated public error line, configuration summary, and real artifact metadata.
- `GET /api/jobs/{job_id}/download?format=<artifact-id>` — download a ready artifact.

The current executor uses a daemon thread, a process-local lock allowing one GPU job at a time, SQLite, and the local filesystem. A process restart does not resume in-flight training. This is intentional local-MVP behavior; production replacements are described in [ARCHITECTURE.md](ARCHITECTURE.md).

## Data, model, and teacher rights

Downloading a file does not erase upstream obligations. Before training or redistribution, verify all of the following:

- You may use the uploaded data for training and it does not contain unapproved personal data, secrets, or copyrighted material.
- The teacher provider permits its outputs to be used for this purpose; some providers restrict training competing models.
- The base student license permits your intended use and redistribution, including a merged or quantized derivative.
- Generated artifacts have been evaluated for memorization, safety, bias, and task-specific failure modes.

The manifest records useful provenance, but it is not a license grant, legal review, model card, or warranty. Distill Forge does not guarantee quality, cost savings, regulatory compliance, or permission to redistribute the result.
