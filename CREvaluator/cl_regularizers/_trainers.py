"""transformers imports and loss-scaling helpers shared by the regularizers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

try:
    from transformers import Seq2SeqTrainer, Trainer
except ImportError as exc:  # pragma: no cover - exercised only without transformers
    raise ImportError(
        "CREvaluator.cl_regularizers requires transformers. "
        'Install it with: pip install "crevaluator[huggingface]"'
    ) from exc


def penalty_scale(trainer: Any, loss_kwargs: Mapping[str, Any]) -> float:
    """Factor that makes a per-micro-batch penalty count once per optimizer step.

    ``Trainer.training_step`` divides the loss by the number of gradient
    accumulation steps unless the loss is already scaled for it (when the
    model consumes ``num_items_in_batch``). In that case the penalty, which
    is added to every micro-batch, must be divided here instead.
    """
    scaled = getattr(trainer, "loss_is_scaled_for_ga", None)
    if scaled is None:
        scaled = (
            getattr(trainer, "model_accepts_loss_kwargs", False)
            and loss_kwargs.get("num_items_in_batch") is not None
        ) or getattr(trainer, "compute_loss_func", None) is not None
    if not scaled:
        return 1.0
    steps = getattr(trainer, "current_gradient_accumulation_steps", None)
    if not steps:
        steps = trainer.args.gradient_accumulation_steps
    return 1.0 / max(int(steps), 1)


__all__ = ["Trainer", "Seq2SeqTrainer", "penalty_scale"]
