"""
train.py — supervised fine-tuning of the student model, with an optional
logit-level knowledge-distillation loss (see distill_loss.py).

Two modes, chosen via TrainConfig.mode:
  "sft"  standard causal-LM fine-tuning on (possibly teacher-generated) text.
         Works with ANY teacher, including closed APIs, because the teacher's
         job was already done upstream by teacher_client.py.
  "kd"   adds a live, open-weight teacher model alongside the student and
         matches output distributions token-by-token. Requires the teacher
         to share the student's tokenizer — see distill_loss.py.

This module needs torch/transformers/peft, a GPU, and network access to pull
base weights from the Hugging Face Hub — none of which are available inside
the design/build sandbox this repo was authored in. It has been syntax- and
logic-reviewed but not execution-tested; run it in your own GPU environment.

Usage:
    python -m app.train --config path/to/train_config.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from dataclasses import asdict
from pathlib import Path


def _require(*packages: str) -> None:
    missing = [p for p in packages if not _importable(p)]
    if missing:
        raise RuntimeError(
            f"Missing packages for training: {', '.join(missing)}. Run: pip install -r requirements.txt"
        )


def _importable(pkg: str) -> bool:
    try:
        __import__(pkg)
        return True
    except ImportError:
        return False


@dataclass
class TrainConfig:
    student_model: str
    train_jsonl: str
    val_jsonl: str
    output_dir: str
    mode: str = "sft"                   # "sft" | "kd" | "grpo"
    teacher_model: "str | None" = None  # required if mode == "kd"
    peft_mode: str = "lora"             # "lora" | "qlora" | "full"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    kd_temperature: float = 2.0
    kd_alpha: float = 0.5
    max_seq_len: int = 2048
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    seed: int = 13

    @staticmethod
    def from_json(path: str) -> "TrainConfig":
        return TrainConfig(**json.loads(Path(path).read_text()))


def _load_jsonl_messages(path: str) -> list[list[dict]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line)["messages"])
    return out


def _tokenize_example(tokenizer, messages: list[dict], max_len: int) -> dict:
    """Render with the student's own chat template, then mask every token
    that isn't part of an assistant turn so loss is computed only on the
    model's own responses (standard SFT practice) — mirrors the masking
    distill_loss.py relies on for the KD path."""
    import torch

    ids: list[int] = []
    labels: list[int] = []
    for i, m in enumerate(messages):
        prefix_ids = tokenizer.apply_chat_template(messages[: i + 1], tokenize=True, add_generation_prompt=False)
        new_ids = prefix_ids[len(ids):]
        ids.extend(new_ids)
        labels.extend(new_ids if m["role"] == "assistant" else [-100] * len(new_ids))

    ids, labels = ids[:max_len], labels[:max_len]
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.ones(len(ids), dtype=torch.long),
    }


def _prepare_grpo_dataset(messages_list: list[list[dict]]):
    import datasets
    import copy
    prompts = []
    answers = []
    system_msg = {
        "role": "system", 
        "content": "You must first think through the problem step-by-step by placing your reasoning inside <thought> and </thought> tags. Then provide your final answer."
    }
    for msgs in messages_list:
        msgs = copy.deepcopy(msgs)
        if msgs and msgs[-1]["role"] == "assistant":
            prompt_msgs = msgs[:-1]
            answers.append(msgs[-1]["content"])
        else:
            prompt_msgs = msgs
            answers.append("")
            
        if prompt_msgs and prompt_msgs[0]["role"] == "system":
            prompt_msgs[0]["content"] += "\n" + system_msg["content"]
        else:
            prompt_msgs.insert(0, system_msg)
            
        prompts.append(prompt_msgs)
    return datasets.Dataset.from_dict({"prompt": prompts, "answer": answers})


def format_reward_func(completions, **kwargs) -> list[float]:
    import re
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        if re.search(r"<thought>.*?</thought>", text, re.DOTALL):
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs) -> list[float]:
    rewards = []
    for comp, ans in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        if ans and ans.strip() in text:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def build_model_and_tokenizer(cfg: TrainConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.student_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if cfg.peft_mode == "qlora" and not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU; choose LoRA for a CPU-only preflight")

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    load_kwargs = dict(torch_dtype=dtype, trust_remote_code=False)
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    if cfg.peft_mode == "qlora":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(cfg.student_model, **load_kwargs)
    model.config.use_cache = False

    if cfg.peft_mode in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if cfg.peft_mode == "qlora":
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            bias="none", task_type="CAUSAL_LM", target_modules="all-linear",
        ))
        model.print_trainable_parameters()

    return model, tokenizer


def _build_trainer(cfg: TrainConfig, model, tokenizer, train_dataset, eval_dataset, teacher=None):
    import torch
    from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    if cfg.mode == "grpo":
        # Windows PyTorch 2.5 compatibility patch for TRL
        try:
            import torch.distributed.fsdp
            if not hasattr(torch.distributed.fsdp, "FSDPModule"):
                torch.distributed.fsdp.FSDPModule = type("FSDPModule", (object,), {})
            if not hasattr(torch.distributed.fsdp, "FullyShardedDataParallel"):
                torch.distributed.fsdp.FullyShardedDataParallel = type("FullyShardedDataParallel", (object,), {})
        except ImportError:
            pass

        from trl import GRPOTrainer, GRPOConfig
        grpo_args = GRPOConfig(
            output_dir=cfg.output_dir,
            num_generations=4,
            per_device_train_batch_size=max(1, cfg.per_device_train_batch_size // 2),
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.num_train_epochs,
            bf16=bf16,
            fp16=bool(torch.cuda.is_available() and not bf16),
            gradient_checkpointing=torch.cuda.is_available(),
            logging_steps=10,
            save_strategy="epoch",
            max_completion_length=cfg.max_seq_len // 2,
            report_to="none",
        )
        return GRPOTrainer(
            model=model,
            reward_funcs=[format_reward_func, correctness_reward_func],
            args=grpo_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset if len(eval_dataset) > 0 else None,
            processing_class=tokenizer,
        )

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        bf16=bf16,
        fp16=bool(torch.cuda.is_available() and not bf16),
        gradient_checkpointing=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if bool(eval_dataset) else "no",
        seed=cfg.seed,
        report_to=[],
    )
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)

    if teacher is None:
        return Trainer(
            model=model, args=args, data_collator=collator,
            train_dataset=train_dataset, eval_dataset=eval_dataset
        )

    from .distill_loss import distillation_loss

    class KDTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            import torch
            labels = inputs["labels"]
            student_out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            with torch.no_grad():
                teacher_out = teacher(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    use_cache=False,
                )
            loss = distillation_loss(
                student_out.logits, teacher_out.logits, labels,
                temperature=cfg.kd_temperature, alpha=cfg.kd_alpha,
            )
            return (loss, student_out) if return_outputs else loss

    return KDTrainer(
        model=model, args=args, data_collator=collator,
        train_dataset=train_dataset, eval_dataset=eval_dataset
    )


def run(cfg: TrainConfig) -> str:
    _require("torch", "transformers", "peft")
    if cfg.peft_mode == "qlora":
        _require("bitsandbytes")
    if cfg.peft_mode not in {"lora", "qlora"}:
        raise ValueError("this export pipeline supports LoRA or QLoRA adapters")

    model, tokenizer = build_model_and_tokenizer(cfg)
    if hasattr(model, "get_nb_trainable_parameters"):
        # PEFT corrects the logical total for packed 4-bit Params4bit tensors;
        # a raw numel() sum would undercount QLoRA base parameters.
        trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    else:
        trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total_parameters = sum(parameter.numel() for parameter in model.parameters())

    teacher = None
    if cfg.mode == "kd":
        if not cfg.teacher_model:
            raise ValueError("mode='kd' requires teacher_model to be set")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        teacher_tok = AutoTokenizer.from_pretrained(cfg.teacher_model, trust_remote_code=False)
        if teacher_tok.get_vocab() != tokenizer.get_vocab():
            raise ValueError(
                "teacher/student tokenizer IDs do not match exactly — logit-KD "
                "needs the same tokenizer release; "
                f"use mode='sft' with teacher_client.py instead"
            )
        teacher = AutoModelForCausalLM.from_pretrained(
            cfg.teacher_model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
            trust_remote_code=False,
        ).eval()
        teacher.config.use_cache = False
        for p in teacher.parameters():
            p.requires_grad_(False)

    train_msgs = _load_jsonl_messages(cfg.train_jsonl)
    val_msgs = _load_jsonl_messages(cfg.val_jsonl)
    if not train_msgs:
        raise ValueError("training split is empty after validation and filtering")

    if cfg.mode == "grpo":
        train_ds = _prepare_grpo_dataset(train_msgs)
        val_ds = _prepare_grpo_dataset(val_msgs)
    else:
        train_ds = [_tokenize_example(tokenizer, m, cfg.max_seq_len) for m in train_msgs]
        val_ds = [_tokenize_example(tokenizer, m, cfg.max_seq_len) for m in val_msgs]
        if any(not (example["labels"] != -100).any().item() for example in train_ds):
            raise ValueError("every training record must contain a non-empty assistant response")

    trainer = _build_trainer(cfg, model, tokenizer, train_ds, val_ds, teacher)
    train_result = trainer.train()
    trainer.save_model(cfg.output_dir)
    metrics = dict(train_result.metrics)
    if val_ds:
        metrics.update({f"final_{k}": v for k, v in trainer.evaluate().items()})
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir.parent / "training_metrics.json").write_text(
        json.dumps(
            {
                "config": asdict(cfg),
                "parameter_counts": {
                    "trainable": trainable_parameters,
                    "total_loaded": total_parameters,
                    "trainable_percent": round(100 * trainable_parameters / total_parameters, 6),
                },
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cfg.output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(TrainConfig.from_json(args.config))
