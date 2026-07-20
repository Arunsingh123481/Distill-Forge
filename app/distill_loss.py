"""
distill_loss.py — the actual knowledge-distillation math (Hinton et al.,
2015), adapted for causal-LM fine-tuning.

    loss = alpha * CE(student, hard_labels)
         + (1 - alpha) * T^2 * KL( softmax(teacher/T) || softmax(student/T) )

restricted to response tokens only (both terms respect the -100 label mask),
so prompt tokens never leak into either loss term.

IMPORTANT CAVEAT — read before enabling KD mode:
Logit-level distillation requires the student and teacher to share the exact
same tokenizer/vocabulary. In practice that means "same model family,
different size" (e.g. a 70B and an 8B model from the same release, sharing
one tokenizer). If your teacher is a closed API model (Claude, GPT, etc.) or
a different family/vocab than your student, logit-KD is not possible — use
the data-distillation path instead: teacher_client.py generates text, and
train.py does plain supervised fine-tuning on that text (mode="sft"). train.py
checks vocab *size* as a sanity check but that alone cannot prove the token
IDs actually mean the same thing across two tokenizers, so don't trust size
matching blindly for lesser-known model pairs.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # keep this module importable (docs, tests) without torch installed
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def distillation_loss(
    student_logits: "torch.Tensor",  # (batch, seq_len, vocab)
    teacher_logits: "torch.Tensor",  # (batch, seq_len, vocab) — same vocab as student
    labels: "torch.Tensor",          # (batch, seq_len), -100 on masked/prompt tokens
    temperature: float = 2.0,
    alpha: float = 0.5,
    ignore_index: int = -100,
) -> "torch.Tensor":
    if torch is None:
        raise RuntimeError("torch is required for distillation_loss (pip install torch)")

    # Causal language models predict token t+1 from the representation at t.
    # Hugging Face models apply this shift inside their built-in loss, but this
    # custom KD loss receives raw logits and therefore must do it explicitly.
    student_logits = student_logits[..., :-1, :].contiguous()
    teacher_logits = teacher_logits[..., :-1, :].contiguous()
    labels = labels[..., 1:].contiguous()

    vocab = student_logits.size(-1)
    ce = F.cross_entropy(
        student_logits.view(-1, vocab), labels.view(-1), ignore_index=ignore_index
    )

    mask = (labels != ignore_index).unsqueeze(-1)  # (batch, seq_len, 1)
    s_logits = student_logits.masked_select(mask).view(-1, vocab)
    t_logits = teacher_logits.masked_select(mask).view(-1, vocab)

    if s_logits.numel() == 0:  # no supervised tokens in this batch — fall back to CE alone
        return ce

    student_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
    teacher_probs = F.softmax(t_logits / temperature, dim=-1)
    kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature ** 2)

    return alpha * ce + (1 - alpha) * kd

