# Distill Forge architecture

This document describes the current single-user local MVP and the changes required for a secure multi-user service. The current implementation deliberately favors explicit files, SQLite, and one local GPU job over distributed-system complexity.

## Product flow

```mermaid
flowchart LR
    U["Browser wizard"] --> A["FastAPI control plane"]
    A --> V["JSON validation and JobSpec"]
    V --> D["SQLite JobStore"]
    V --> Q["Daemon worker plus one-GPU lock"]
    Q --> T["Optional teacher completion"]
    T --> R["LoRA or QLoRA training"]
    R --> E["Generated-output evaluation"]
    E --> X["Adapter / safetensors / GGUF export"]
    X --> F["runs/<job-id> filesystem"]
    F --> A
```

The browser is a conversational configuration layer, not an inference model. It asks a bounded sequence of questions, uses `/api/models` and `/api/system` to present valid choices, calls `/api/datasets/validate`, and converts the answers into form fields for `/api/jobs`. The backend remains authoritative for every validation rule.

## Current components

| Component | Responsibility |
| --- | --- |
| `web/index.html` | Task-first guided intake, server validation, deployment/student/profile/mode/export questions, rights/readiness review, real status polling, and downloads |
| `web/chat.html` | Compatibility redirect to the primary wizard |
| `app/main.py` | API contract, catalog, capability checks, job validation, pipeline wiring, artifact serving, and static UI routes |
| `app/schema_detect.py` | Per-row recognition of prompt-only, prompt/response, chat, and Alpaca data |
| `app/data_pipeline.py` | Normalization to chat messages, exact deduplication, length filters, deterministic shuffle, split, and JSONL output |
| `app/teacher_client.py` | Anthropic, OpenAI-compatible, and local-Hugging-Face text generation for unanswered prompts |
| `app/train.py` | LoRA/QLoRA supervised training and optional same-tokenizer logit KD |
| `app/distill_loss.py` | Hard-label cross-entropy plus temperature-scaled KL loss on response tokens |
| `app/eval_gate.py` | Deterministic adapter sample generation plus empty, repetition, and refusal heuristics |
| `app/export_gguf.py` | Adapter packaging, merge, safetensors packaging, llama.cpp conversion, manifest, and checksums |
| `app/jobs.py` | SQLite job persistence and the sequential state machine |
| `runs/<job-id>/` | Upload, normalized data, reports, adapter, merged files, and downloadable artifacts |

`app/router.py`, `app/chat_logger.py`, and the high-level SDK remain useful supporting experiments, but the primary API does not currently serve a trained model or collect training data through live model chat. Serving/routing is a separate deployment concern from the configuration wizard.

## JobSpec

The wizard’s training-relevant answers become a structured job specification. Today this is a validated dictionary stored in `jobs.config` and written to `runs/<job-id>/job_spec.json`; it is not yet a versioned Pydantic model or public schema package. Deployment target and profile labels are advisory UI concepts: the frontend uses them to recommend a model and translates a profile into concrete PEFT/rank/epoch/sequence fields before submission.

A response-distillation example is:

```json
{
  "student_key": "small",
  "student_model": "Qwen/Qwen2.5-3B-Instruct",
  "student_parameters_b": 3.0,
  "student_license": "Qwen Research",
  "mode": "sft",
  "teacher_provider": "dataset",
  "teacher_model": "teacher outputs in uploaded JSON",
  "formats": ["adapter", "gguf:Q4_K_M"],
  "task": "customer support assistant",
  "peft_mode": "qlora",
  "lora_r": 16,
  "epochs": 3.0,
  "max_seq_len": 2048,
  "dataset_sha256": "<sha256-of-the-upload>",
  "dataset_summary": {
    "total": 500,
    "valid": 496,
    "invalid": 4,
    "needs_teacher_generation": false
  }
}
```

The API derives `student_model`, catalog parameter metadata, and the initial dataset summary rather than trusting the browser to provide them. The catalog also exposes a model-specific `lora_parameters_per_rank`, allowing the wizard to show `per_rank × selected_rank` as a preflight estimate. After loading the actual model, the trainer counts parameters with `requires_grad`, records exact trainable/total/percentage values in `training_metrics.json`, and adds `parameter_counts` to the database copy. Later stages also add operational fields such as `needs_teacher`, `teacher_answers_generated`, and `evaluation`.

### Boundary invariants

Before a job exists, the API enforces:

- A curated `student_key`; arbitrary student repository IDs are not accepted through the HTTP API.
- `mode` is `sft` or `kd`.
- `peft_mode` is `lora` or `qlora` with an allowed rank, epoch range, and context length.
- Every format is in the API allowlist.
- The task is non-empty and no longer than 120 characters.
- The user confirms data, teacher-output, and base-model rights.
- The upload is `.json`, UTF-8, non-empty, and within the configured byte limit.
- At least one supported record remains.
- Any prompt-only row has a real teacher provider and explicit teacher model ID.
- Logit KD uses `local_hf` and an explicit open teacher model.
- The selected runtime is available: core ML packages for LoRA, `bitsandbytes` plus CUDA for QLoRA, CUDA for KD, a configured teacher for missing responses, and a built llama.cpp checkout for GGUF.

Rights acceptance is currently a request-time gate. A production JobSpec must persist the authenticated user, policy version, acceptance timestamp, and evidence required by the organization’s governance process.

## Data path

### 1. Intake and preflight

`POST /api/datasets/validate` streams the upload in one-megabyte chunks up to `DISTILL_FORGE_MAX_UPLOAD_MB`, decodes UTF-8/UTF-8-with-BOM JSON, rejects parsed datasets above `DISTILL_FORGE_MAX_RECORDS`, and reports row errors and warnings without starting work. `POST /api/jobs` repeats these checks and verifies the chosen ML packages, CUDA requirements, teacher configuration, and llama.cpp requirement. A known readiness problem returns `503` without creating a job. Otherwise it creates a UUID job directory, stores the original bytes, writes the initial JobSpec, and launches the worker.

The whole accepted file is ultimately held in memory for JSON parsing. A production implementation should use direct object-store uploads and a streaming parser for very large datasets.

### 2. Validate and normalize

The worker repeats schema detection rather than trusting the preflight response. Every valid row retains its own shape and is normalized to `messages`. The pipeline then applies exact normalized-record deduplication, filters total content outside 2–20,000 characters, shuffles with a fixed seed, and uses a 5% held-out split only when more than 20 examples remain.

This is hygiene, not comprehensive dataset curation. Validation counts email-like text, a small set of API-key patterns, and private-key headers and emits a warning; it neither redacts nor blocks them. There is no semantic deduplication, robust PII/secret classifier, toxicity policy, source attribution check, benchmark-contamination scan, or near-duplicate train/validation guard.

### 3. Generate missing teacher responses

Paired rows skip this stage. Prompt-only rows are completed through one of:

- Anthropic’s API using `ANTHROPIC_API_KEY`.
- An OpenAI-compatible `/chat/completions` endpoint using `OPENAI_BASE_URL` and optional `OPENAI_API_KEY`.
- A local Hugging Face causal language model.

Calls preserve input order and retry failures with exponential backoff. The current client sends each prompt independently and has no provider-specific token budget, spend ceiling, durable checkpoint, content policy, or partial-batch resume.

### 4. Train

The normalized JSONL is rendered with the student tokenizer’s chat template. Prompt/system tokens receive label `-100`; loss is calculated on assistant response tokens. LoRA and QLoRA target all linear modules. The API supplies rank, derived alpha, sequence length, epochs, and the selected student.

In `sft` mode, training is ordinary supervised adapter fine-tuning on responses. In `kd` mode, the open teacher is loaded concurrently and the loss combines response-token cross-entropy with token-level KL divergence. The complete tokenizer vocabulary mappings must match exactly. Cross-tokenizer alignment and cross-family KD are out of scope.

QLoRA is rejected without CUDA. LoRA preflight requires the core ML packages but permits CPU execution; for language-model fine-tuning that path is usually impractically slow and memory-heavy, so real deployments should still plan for a suitable accelerator.

### 5. Evaluate

The worker reloads the adapter and generates up to eight deterministic samples. It uses held-out rows when available; otherwise it clearly records `training_smoke_only`. The gate checks near-empty, repetitive, and generic-refusal outputs. A failed gate prevents export.

This gate finds obvious degeneration only. It does not measure task accuracy, semantic agreement with the teacher, calibration, safety, factuality, memorization, fairness, latency, or domain-specific acceptance criteria.

### 6. Export and download

The exporter always packages the PEFT adapter as a ZIP. When requested, it merges the adapter with the base student and packages merged safetensors or converts/quantizes GGUF through a local llama.cpp checkout. All persisted artifacts are regular files; directories are not passed to `FileResponse`.

Stable artifact IDs include `adapter`, `safetensors`, GGUF quant names such as `Q4_K_M`, `manifest`, `provenance`, `checksums`, and `training-metrics`. Detection and evaluation reports are also attached to the job. The manifest records task, base model, teacher label, requested formats, file sizes, and SHA-256 hashes; `PROVENANCE.json` adds the dataset digest, catalog license label, training settings, and evaluation record; `training_metrics.json` provides exact parameter counts and Trainer metrics; `checksums.sha256` supports independent integrity checks.

## Job state and failure semantics

The state machine is:

```text
UPLOADED
  → VALIDATING
  → GENERATING_TEACHER_DATA
  → TRAINING
  → EVALUATING
  → EXPORTING
  → READY
```

An exception in any stage stores `FAILED` plus an operator traceback. The public status endpoint returns only the first, length-limited error line. This removes the traceback but is not a substitute for structured, reviewed public error codes. Downloads require a `READY` job, a known artifact ID, and an existing regular file.

SQLite retains job records across an API restart, but the daemon worker does not. An interrupted in-progress job is not resumed or automatically marked failed. Stages are not yet designed as idempotent retry units.

## Local MVP deployment boundaries

The current deployment model is deliberately narrow:

- One FastAPI process owns HTTP, SQLite, filesystem paths, and worker threads.
- A process-local mutex permits one GPU job at a time; additional jobs wait in their daemon threads.
- Uploads and artifacts live on one local disk; Compose uses a named `distill-runs` volume rather than a host bind mount.
- Teacher credentials are process-wide environment variables.
- There is no authentication, tenant ID, authorization, billing, quota, cancellation, retention policy, or audit actor.
- There is no distributed lock, heartbeat, worker lease, job recovery, or horizontal API scaling.
- The Docker image combines API and training dependencies.
- llama.cpp is an external build mounted or referenced by path.

These constraints are appropriate for one trusted operator on one machine. They are not safe assumptions for an internet-facing service.

## Current security posture

Controls already present include:

- Curated student IDs and allowlisted modes, formats, and tuning ranges.
- `trust_remote_code=False` on the student and KD training/evaluation model loads.
- Upload extension, encoding, emptiness, and size checks.
- A configurable record-count limit plus warning-only detection for a few common secret/personal-data patterns.
- No permissive CORS middleware unless origins are explicitly configured.
- Server-generated UUID run directories.
- Tracebacks withheld from the status response, length-limited public errors, and ready-state/file checks before download.
- Server-side API keys and a rights-confirmation gate.
- A non-root user and health check in the supplied container image.

Important gaps include:

- No identity, tenant isolation, RBAC, CSRF strategy, or per-user authorization on job IDs.
- No structured public error catalog; an exception’s first line could still reveal operational detail.
- No encryption-at-rest policy, object ownership ACL, signed URL, artifact expiry, or secure deletion.
- No malware scanner, robust PII/secret detection or redaction, license scanner, or content-policy engine for uploads or generated data.
- No egress allowlist, per-provider credential isolation, cost ceiling, or teacher request audit.
- No GPU/runtime sandbox beyond the process/container boundary.
- No dependency lock, SBOM, image signing, vulnerability policy, or reproducible model snapshot pinning.
- No protection against model memorization or extraction of sensitive training records.

Do not bind the MVP directly to a public interface. Keep it on localhost or behind an authenticated, access-controlled gateway while developing.

## Production design

A production system should split the control plane from GPU work:

```mermaid
flowchart LR
    C["Authenticated client"] --> G["API gateway / OIDC"]
    G --> API["Stateless API replicas"]
    API --> PG["Postgres: JobSpec, state, audit"]
    API --> OBJ["Object storage: datasets and artifacts"]
    API --> MQ["Durable job queue"]
    MQ --> SCH["GPU-aware scheduler"]
    SCH --> W1["Teacher/data worker"]
    SCH --> W2["Training worker"]
    SCH --> W3["Evaluation/export worker"]
    W1 --> OBJ
    W2 --> OBJ
    W3 --> OBJ
    W1 --> SEC["Secrets manager"]
    W2 --> REG["Approved model registry/cache"]
    W3 --> REG
```

### Control plane

- Version `JobSpec` as a Pydantic/JSON Schema contract with immutable user intent and separate mutable execution metadata.
- Authenticate with OIDC or the organization’s identity provider; place `tenant_id`, `owner_id`, and policy decisions on every job and object.
- Store jobs, stage attempts, heartbeats, cancellation state, consent evidence, provenance, and audit events in Postgres.
- Upload directly to object storage through short-lived, size-limited signed URLs; validate hashes before enqueueing.
- Return short-lived signed artifact URLs after authorization rather than proxying multi-gigabyte files through API workers.
- Enforce dataset bytes/rows, teacher-token budget, GPU-hour budget, concurrent-job quota, retention, and export policy.

### Worker and queue model

- Use a durable queue such as Celery/RQ for a modest deployment, or Ray/Kubernetes jobs for GPU-aware scheduling and model placement.
- Give each stage an idempotency key, declared inputs/outputs, retry policy, timeout, lease, heartbeat, and cancellation checkpoint.
- Assign resource classes from the JobSpec: GPU count/type, VRAM floor, CPU RAM, ephemeral disk, and maximum wall time.
- Separate teacher generation from training so API credentials and external egress are absent from training workers.
- Use immutable model revisions from an approved registry/cache; do not resolve floating repository heads at execution time.
- Persist checkpoints and stage manifests so interrupted jobs resume rather than restart from scratch.

### Storage and lifecycle

- Keep original upload, normalized dataset, teacher completions, checkpoints, evaluation evidence, and exports as distinct versioned objects.
- Encrypt with tenant-scoped keys where required, log every access, and apply retention/secure-deletion policies.
- Scan uploads before use and artifacts before publication.
- Store SHA-256, model revision, tokenizer revision, dependency/image digest, random seed, and hardware metadata in provenance.
- Promote only evaluated artifacts into a model registry; keep failed/experimental outputs clearly separated.

### Evaluation and release gates

Production release should require a task-specific evaluation suite separate from training data. Depending on the use case, include teacher/human preference, exact/F1/ROUGE metrics, safety probes, memorization and canary tests, latency/throughput, quantization regression, and acceptance thresholds. A release decision should be auditable and should never be inferred only from training loss or the current heuristic gate.

## Extension points

- **Student catalog:** add reviewed entries to `MODEL_CATALOG`; in production bind every entry to immutable model/tokenizer revisions and a verified license record.
- **Wizard profiles:** extend `TRAINING_PROFILES` and the frontend mapping while keeping backend validation authoritative.
- **Teacher providers:** implement `TeacherClient._call_one`, add the provider to the server allowlist, and wire it in `_teacher_client` with explicit secret and retry policy.
- **Training algorithms:** extend `TrainConfig` and `run`; alternatives such as preference optimization or cross-tokenizer distillation require new data contracts and evaluation, not just another UI toggle.
- **Evaluation:** replace or supplement `_generate_evaluation_samples` and `eval_gate` with pluggable task suites and persisted release criteria.
- **Export:** add a stable artifact ID, packaging implementation, API allowlist entry, capability check, and frontend description together.
- **Job execution:** preserve the `PipelineSteps` boundary while replacing daemon threads with durable stage tasks.
- **Persistence:** put a repository interface in front of `JobStore` and a blob interface in front of `Path` operations before introducing Postgres/object storage.
- **Serving and routing:** deploy exported artifacts through llama.cpp, Ollama, vLLM, or TGI, then integrate routing/telemetry separately. Training readiness does not imply serving readiness.

## Non-goals and guarantees

The current repository does not guarantee that a student matches its teacher, that distillation reduces cost by a particular percentage, that a selected model fits every GPU matching the estimate, or that an artifact may legally be redistributed. It does not implement cross-tokenizer KD, multi-node training, live inference serving, multi-tenant isolation, or automatic regulatory compliance.

The design goal is narrower: make requirements explicit, keep configuration structured, refuse incompatible choices early, make each local pipeline stage visible, and return real, integrity-checkable artifacts when the configured external ML tools succeed.
