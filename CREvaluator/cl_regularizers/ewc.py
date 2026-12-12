"""Elastic Weight Consolidation (Kirkpatrick et al., 2017).

Adds ``ewc_lambda * sum_i F_i * (theta_i - theta*_i) ** 2`` to the training
loss, where ``F`` is a diagonal Fisher information estimate and ``theta*`` the
parameters after the previous task.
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


def _loss(model: torch.nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
    outputs = model(**batch)
    loss = outputs["loss"] if isinstance(outputs, Mapping) else outputs.loss
    if loss is None:
        raise ValueError("Fisher estimation needs batches with labels so the model returns a loss")
    return loss


def compute_fisher(
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    max_batches: int | None = None,
) -> ParamDict:
    """Estimate the diagonal empirical Fisher information of ``model``.

    Uses the squared gradient of each batch's mean loss, averaged over
    batches. Batches must be dicts accepted by ``model(**batch)`` and contain
    labels. Only trainable parameters are included.
    """
    return estimate_importance(model, dataloader, _loss, lambda grad: grad.pow(2), max_batches)


class EWCMixin:
    """Adds an EWC penalty to any ``transformers.Trainer`` subclass.

    Workflow::

        trainer = EWCTrainer(model=model, args=args, train_dataset=task_1, ewc_lambda=0.4)
        trainer.train()
        trainer.consolidate()          # Fisher + anchor from task 1
        trainer.train_dataset = task_2
        trainer.train()                # trained with the EWC penalty

    ``fisher`` and ``old_params`` can also be passed in directly, as computed
    with :func:`compute_fisher` and :func:`snapshot_params`.
    """

    def __init__(
        self,
        *args: Any,
        fisher: ParamDict | None = None,
        old_params: ParamDict | None = None,
        ewc_lambda: float = 0.4,
        fisher_decay: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.fisher = fisher
        self.old_params = old_params
        self.ewc_lambda = ewc_lambda
        self.fisher_decay = fisher_decay

    def regularization_loss(self, model: torch.nn.Module) -> torch.Tensor | None:
        """Return the unscaled-by-lambda EWC penalty, or ``None`` if inactive."""
        if self.fisher is None or self.old_params is None or not self.ewc_lambda:
            return None
        return quadratic_penalty(unwrap(self, model), self.fisher, self.old_params)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        penalty = self.regularization_loss(model) if model.training else None
        if penalty is not None:
            loss = loss + self.ewc_lambda * penalty * penalty_scale(self, kwargs)
        return (loss, outputs) if return_outputs else loss

    def consolidate(self, dataloader: Iterable | None = None, max_batches: int | None = None) -> ParamDict:
        """Estimate Fisher on ``dataloader`` (default: the train dataloader),
        merge it with earlier tasks' Fisher, and anchor the current weights."""
        model = unwrap(self, self.model)
        loader = self.get_train_dataloader() if dataloader is None else dataloader
        fisher = compute_fisher(model, loader, max_batches=max_batches)
        self.fisher = accumulate_importance(self.fisher, fisher, self.fisher_decay)
        self.old_params = snapshot_params(model)
        return self.fisher


class EWCTrainer(EWCMixin, Trainer):
    """``transformers.Trainer`` with an EWC penalty."""


class EWCSeq2SeqTrainer(EWCMixin, Seq2SeqTrainer):
    """``transformers.Seq2SeqTrainer`` with an EWC penalty."""


__all__ = [
    "EWCMixin",
    "EWCTrainer",
    "EWCSeq2SeqTrainer",
    "compute_fisher",
    "freeze_old_params",
    "snapshot_params",
]
