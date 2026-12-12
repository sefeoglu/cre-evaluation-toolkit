"""Hugging Face ``transformers`` helpers for continual-learning evaluation.

Requires ``transformers`` (and PyTorch); install with
``pip install "crevaluator[huggingface]"``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

try:
    import transformers  # noqa: F401
except ImportError as exc:  # pragma: no cover - exercised only without transformers
    raise ImportError(
        "CREvaluator.integrations.huggingface requires transformers. "
        'Install it with: pip install "crevaluator[huggingface]"'
    ) from exc

from ..metrics.precision import precision
from ..metrics.recall import recall
from .tracker import ContinualEvaluator


def _labels_and_predictions(predictions: Any, label_ids: Any, ignore_index: int | None):
    logits = predictions[0] if isinstance(predictions, (tuple, list)) else predictions
    logits = np.asarray(logits)
    labels = np.asarray(label_ids)
    predicted = logits.argmax(axis=-1) if logits.ndim == labels.ndim + 1 else logits
    labels = labels.reshape(-1)
    predicted = predicted.reshape(-1)
    if ignore_index is not None:
        keep = labels != ignore_index
        labels, predicted = labels[keep], predicted[keep]
    if labels.size == 0:
        raise ValueError("No labelled examples found")
    return labels.tolist(), predicted.tolist()


def compute_metrics_fn(
    average: str = "macro",
    ignore_index: int | None = -100,
) -> Callable[[Any], dict[str, float]]:
    """Return a ``compute_metrics`` callable for ``transformers.Trainer``.

    The callable reports ``accuracy``, ``precision``, and ``recall`` computed
    with CREvaluator's metric functions::

        trainer = Trainer(..., compute_metrics=compute_metrics_fn())
    """

    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        y_true, y_pred = _labels_and_predictions(
            eval_prediction.predictions, eval_prediction.label_ids, ignore_index
        )
        return {
            "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true),
            "precision": precision(y_true, y_pred, average=average),
            "recall": recall(y_true, y_pred, average=average),
        }

    return compute_metrics


def trainer_accuracy(trainer: Any, dataset: Any, ignore_index: int | None = -100) -> float:
    """Return accuracy of ``trainer.model`` on ``dataset`` via ``trainer.predict``."""
    output = trainer.predict(dataset)
    if output.label_ids is None:
        raise ValueError("Dataset must provide labels to compute accuracy")
    y_true, y_pred = _labels_and_predictions(output.predictions, output.label_ids, ignore_index)
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def evaluate_tasks(
    trainer: Any,
    datasets: Sequence[Any],
    *,
    evaluator: ContinualEvaluator | None = None,
    checkpoint: int | None = None,
    ignore_index: int | None = -100,
) -> list[float]:
    """Evaluate a ``Trainer``'s current model on every task's eval dataset.

    If ``evaluator`` and ``checkpoint`` are given, the scores are recorded as
    row ``checkpoint`` of the evaluator's accuracy matrix.
    """
    if (evaluator is None) != (checkpoint is None):
        raise ValueError("Pass both evaluator and checkpoint, or neither")

    def score(task: int) -> float:
        return trainer_accuracy(trainer, datasets[task], ignore_index=ignore_index)

    if evaluator is not None:
        if len(datasets) != evaluator.number_of_tasks:
            raise ValueError("Provide one dataset per task")
        return evaluator.evaluate(checkpoint, score)
    return [score(task) for task in range(len(datasets))]


__all__ = ["compute_metrics_fn", "trainer_accuracy", "evaluate_tasks"]
