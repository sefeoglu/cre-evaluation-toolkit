"""Memory Aware Synapses (Aljundi et al., 2018).

Parameter importance is the mean absolute gradient of the squared L2 norm of
the model's outputs, so no labels are needed. The penalty is
``mas_lambda * sum_i Omega_i * (theta_i - theta*_i) ** 2``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ._base import (
    ParamDict,
    accumulate_importance,
    estimate_importance,
    freeze_old_params,
    quadratic_penalty,
    snapshot_params,
    torch,
    unwrap,
)
from ._trainers import Seq2SeqTrainer, Trainer, penalty_scale


def _output_norm(model: torch.nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
    outputs = model(**batch)
    if isinstance(outputs, torch.Tensor):
        logits = outputs
    elif isinstance(outputs, Mapping):
        logits = outputs["logits"]
    else:
        logits = outputs.logits
    # Squared L2 norm of each output vector, averaged over the batch (and sequence).
    norms = logits.float().pow(2).sum(dim=-1)
    mask = _token_mask(model, batch, norms.shape)
    if mask is None:
        return norms.mean()
    mask = mask.to(norms.dtype)
    return (norms * mask).sum() / mask.sum().clamp(min=1)


def _token_mask(model: torch.nn.Module, batch: Mapping[str, Any], shape: torch.Size) -> torch.Tensor | None:
    """Mask of real (non-padding) output positions for sequence models.

    Seq2Seq: decoder positions with a label (``decoder_attention_mask`` or
    ``labels != -100``). Decoder-only: positions where ``attention_mask`` is 1.
    """
    if len(shape) < 2:
        return None
    encoder_decoder = getattr(getattr(model, "config", None), "is_encoder_decoder", False)
    keys = ("decoder_attention_mask", "labels") if encoder_decoder else ("attention_mask",)
    for key in keys:
        value = batch.get(key)
        if isinstance(value, torch.Tensor) and value.shape == shape:
            return value != -100 if key == "labels" else value.bool()
    return None


def compute_mas_importance(
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    device: Any = None,
    max_batches: int | None = None,
) -> ParamDict:
    """Estimate MAS importance of each trainable parameter.

    ``device`` is accepted for backwards compatibility and ignored; batches
    are moved to the model's device automatically.
    """
    del device
    return estimate_importance(model, dataloader, _output_norm, lambda grad: grad.abs(), max_batches)


class MASMixin:
    """Adds a MAS penalty to any ``transformers.Trainer`` subclass.

    Use :meth:`consolidate` after each task, or pass ``importance`` and
    ``old_params`` computed with :func:`compute_mas_importance` and
    :func:`snapshot_params`.
    """

    def __init__(
        self,
        *args: Any,
        old_params: ParamDict | None = None,
        importance: ParamDict | None = None,
        mas_lambda: float = 1.0,
        importance_decay: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.old_params = old_params
        self.importance = importance
        self.mas_lambda = mas_lambda
        self.importance_decay = importance_decay

    def regularization_loss(self, model: torch.nn.Module) -> torch.Tensor | None:
        """Return the MAS penalty before ``mas_lambda`` scaling, or ``None``."""
        if self.importance is None or self.old_params is None or not self.mas_lambda:
            return None
        return quadratic_penalty(unwrap(self, model), self.importance, self.old_params)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        penalty = self.regularization_loss(model) if model.training else None
        if penalty is not None:
            loss = loss + self.mas_lambda * penalty * penalty_scale(self, kwargs)
        return (loss, outputs) if return_outputs else loss

    def consolidate(self, dataloader: Iterable | None = None, max_batches: int | None = None) -> ParamDict:
        """Estimate importance on ``dataloader`` (default: the train
        dataloader), merge with earlier tasks, and anchor the current weights."""
        model = unwrap(self, self.model)
        loader = self.get_train_dataloader() if dataloader is None else dataloader
        importance = compute_mas_importance(model, loader, max_batches=max_batches)
        self.importance = accumulate_importance(self.importance, importance, self.importance_decay)
        self.old_params = snapshot_params(model)
        return self.importance


class MASTrainer(MASMixin, Trainer):
    """``transformers.Trainer`` with a MAS penalty."""


class MASSeq2SeqTrainer(MASMixin, Seq2SeqTrainer):
    """``transformers.Seq2SeqTrainer`` with a MAS penalty."""


__all__ = [
    "MASMixin",
    "MASTrainer",
    "MASSeq2SeqTrainer",
    "compute_mas_importance",
    "freeze_old_params",
    "snapshot_params",
]
