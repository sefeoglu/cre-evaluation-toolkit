"""SeqRun and JointTraining baselines for ``transformers.Trainer``.

They follow the same ``train()`` then ``consolidate()`` workflow as EWC, MAS,
and SI, so a training loop can compare all of them by swapping the class:

* **SeqRun**: plain sequential fine-tuning with no protection against
  forgetting, the usual lower bound.
* **JointTraining**: every ``train()`` starts again from the initial weights
  and trains on all tasks seen so far, the usual upper bound.
"""

from __future__ import annotations

from typing import Any

from ._base import ParamDict, torch, unwrap
from ._trainers import Seq2SeqTrainer, Trainer


class SeqRunMixin:
    """Sequential fine-tuning: ``consolidate()`` does nothing."""

    def consolidate(self) -> None:
        """Keep nothing from the finished task."""


class SeqRunTrainer(SeqRunMixin, Trainer):
    """``transformers.Trainer`` for the SeqRun baseline."""


class SeqRunSeq2SeqTrainer(SeqRunMixin, Seq2SeqTrainer):
    """``transformers.Seq2SeqTrainer`` for the SeqRun baseline."""


class JointTrainingMixin:
    """Adds JointTraining to any ``transformers.Trainer`` subclass.

    Workflow::

        trainer = JointTrainer(model=model, args=args)
        trainer.train_dataset = task_1
        trainer.train()                # trains on task 1
        trainer.consolidate()          # remember task 1
        trainer.train_dataset = task_2
        trainer.train()                # initial weights, tasks 1 and 2

    Datasets must be map-style (they are concatenated). The initial trainable
    parameters and buffers are copied to CPU when the trainer is created, and
    restored with a fresh optimizer and scheduler before every later task.
    ``reset_model=False`` continues from the current weights instead.
    """

    def __init__(self, *args: Any, reset_model: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.reset_model = reset_model
        self.seen_datasets: list[Any] = []
        self._initial_state: ParamDict = {}
        if reset_model:
            if self.optimizer is not None or self.lr_scheduler is not None:
                raise ValueError("reset_model=True creates its own optimizer; do not pass `optimizers`")
            if self.model is None:
                raise ValueError("JointTraining needs a model")
            self._initial_state = {
                name: value.detach().cpu().clone() for name, value in self._resettable_state().items()
            }

    def _resettable_state(self) -> ParamDict:
        model = unwrap(self, self.model)
        state = {name: param for name, param in model.named_parameters() if param.requires_grad}
        state.update(model.named_buffers())
        return state

    def train(self, resume_from_checkpoint: Any = None, *args: Any, **kwargs: Any):
        current = self.train_dataset
        if current is None:
            raise ValueError("Set train_dataset to the current task before calling train()")
        if self.seen_datasets:
            if self.reset_model and not resume_from_checkpoint:
                with torch.no_grad():
                    for name, value in self._resettable_state().items():
                        value.copy_(self._initial_state[name])
                self.optimizer = None
                self.lr_scheduler = None
            self.train_dataset = torch.utils.data.ConcatDataset([*self.seen_datasets, current])
        try:
            return super().train(resume_from_checkpoint, *args, **kwargs)
        finally:
            self.train_dataset = current

    def consolidate(self) -> None:
        """Add the current task's dataset to the data used by later ``train()`` calls."""
        if self.train_dataset is None:
            raise ValueError("No train_dataset to remember")
        self.seen_datasets.append(self.train_dataset)


class JointTrainer(JointTrainingMixin, Trainer):
    """``transformers.Trainer`` for the JointTraining baseline."""


class JointSeq2SeqTrainer(JointTrainingMixin, Seq2SeqTrainer):
    """``transformers.Seq2SeqTrainer`` for the JointTraining baseline."""


__all__ = [
    "SeqRunMixin",
    "SeqRunTrainer",
    "SeqRunSeq2SeqTrainer",
    "JointTrainingMixin",
    "JointTrainer",
    "JointSeq2SeqTrainer",
]
