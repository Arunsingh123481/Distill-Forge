from __future__ import annotations

from typing import Any

from .catalog import MODEL_CATALOG, model_is_cached, training_capabilities

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _catalog_model(model_id: str) -> dict[str, Any] | None:
    return next((item for item in MODEL_CATALOG if item["id"] == model_id), None)


def recommend_recipe(
    *,
    dataset: dict[str, Any] | None,
    goal: str,
    requested_model: str | None,
    execution_mode: str,
    epochs: float | None,
    rank: int | None,
    max_seq_length: int | None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    model_id = requested_model or DEFAULT_MODEL_ID
    model = _catalog_model(model_id)
    warnings: list[str] = []
    reasoning: list[str] = []
    record_count = int((dataset or {}).get("valid_count") or 0)

    if model is None:
        warnings.append("The selected model is not in the supported local model catalog.")
    else:
        reasoning.append(
            f"{model['name']} balances model size with local fine-tuning cost."
        )

    selected_epochs = epochs if epochs is not None else (3.0 if record_count < 500 else 1.0)
    selected_rank = rank if rank is not None else (8 if record_count < 5_000 else 16)
    selected_length = max_seq_length if max_seq_length is not None else 512
    if model:
        selected_length = min(selected_length, int(model["context_length"]))

    if record_count:
        reasoning.append(
            f"The recipe uses {selected_epochs:g} epoch(s) for {record_count:,} valid examples."
        )
    else:
        warnings.append("No dataset was selected, so data-dependent checks are incomplete.")
    if 0 < record_count < 10:
        warnings.append(
            "This dataset is only large enough to verify the pipeline, not model quality."
        )
    elif 0 < record_count < 100:
        warnings.append("The dataset is small; validate on unseen examples before deployment.")

    capabilities = training_capabilities()
    cached = model_is_cached(model_id) if model else False
    ready = bool(dataset and model)
    if execution_mode == "validate":
        warnings.append(
            "Validation mode checks the dataset and training plan; it does not modify model weights."
        )
        reasoning.append("Validation mode is safe to run without ML training dependencies.")
    else:
        if not capabilities["lora_training"]:
            missing = [
                name
                for name, installed in capabilities["dependencies"].items()
                if not installed
            ]
            warnings.append(
                "Real LoRA training is unavailable; missing: " + ", ".join(missing) + "."
            )
            ready = False
        if local_files_only and not cached:
            warnings.append(
                "The base model is not present in the local Hugging Face cache. "
                "Disable offline mode only if this job may download it."
            )
            ready = False
        elif not cached:
            warnings.append(
                "The base model is not cached; this training job may download model files."
            )
        if record_count < 2:
            warnings.append("At least two valid records are required for a training run.")
            ready = False
        reasoning.append(
            "Train mode uses PEFT LoRA and writes an adapter; it does not merge or quantize the base model."
        )

    recipe = {
        "method": "lora",
        "model_id": model_id,
        "execution_mode": execution_mode,
        "goal": goal.strip() or "Build a helpful instruction-following assistant",
        "epochs": selected_epochs,
        "rank": selected_rank,
        "alpha": selected_rank * 2,
        "dropout": 0.05,
        "learning_rate": 0.0002,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_seq_length": selected_length,
        "output": "adapter",
        "local_files_only": local_files_only,
    }
    return {
        "recipe": recipe,
        "warnings": warnings,
        "reasoning": reasoning,
        "ready": ready,
        "preflight": {
            "dataset_selected": dataset is not None,
            "record_count": record_count,
            "model_supported": model is not None,
            "model_cached": cached,
            "training_dependencies": capabilities["dependencies"],
        },
    }
