"""PyTorch helpers for evaluating models on continual learning tasks.

Requires ``torch``; install with ``pip install "crevaluator[torch]"``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "CREvaluator.integrations.pytorch requires PyTorch. "
        'Install it with: pip install "crevaluator[torch]"'
    ) from exc

from .tracker import ContinualEvaluator

LABEL_KEYS = ("labels", "label", "targets", "target", "y")


def _move(value: Any, device: torch.device | None) -> Any:
    if device is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move(item, device) for item in value)
    return value


def _split_batch(batch: Any, label_key: str | None) -> tuple[Any, torch.Tensor]:
    """Return ``(inputs, labels)`` from tuple/list or dict batches."""
    if isinstance(batch, Mapping):
        keys = (label_key,) if label_key else LABEL_KEYS
        for key in keys:
            if key in batch:
                inputs = {name: value for name, value in batch.items() if name != key}
                return inputs, batch[key]
        raise KeyError(f"Batch has no label key; tried {', '.join(keys)}")
    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise TypeError("Batches must be (inputs, labels) sequences or mappings with a label key")


def _logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output:
        return output["logits"]
    if isinstance(output, (list, tuple)) and output:
        return output[0]
    raise TypeError("Model output must be a tensor or expose 'logits'")


def _call(model: Callable, inputs: Any) -> Any:
    if isinstance(inputs, Mapping):
        return model(**inputs)
    return model(inputs)


def predict(
    model: torch.nn.Module,
    dataloader: Any,
    *,
    device: str | torch.device | None = None,
    label_key: str | None = None,
    shift_labels: bool = False,
) -> tuple[list[Any], list[Any]]:
    """Run ``model`` over ``dataloader`` and return ``(y_true, y_pred)`` lists.

    Batches may be ``(inputs, labels)`` tuples or dicts (Hugging Face style)
    containing a label key such as ``"labels"``. Predictions are the argmax
    over the last dimension of the model logits. Sequence models give one
    prediction per labelled token.

    Set ``shift_labels=True`` for decoder-only (causal) language models, whose
    logits at position ``t`` predict the label at ``t + 1``.
    """
    device = torch.device(device) if device is not None else None
    was_training = model.training
    model.eval()
    y_true: list[Any] = []
    y_pred: list[Any] = []
    try:
        with torch.no_grad():
            for batch in dataloader:
                inputs, labels = _split_batch(batch, label_key)
                logits = _logits(_call(model, _move(inputs, device)))
                predicted = logits.argmax(dim=-1).cpu()
                labels = torch.as_tensor(labels).cpu()
                if shift_labels:
                    predicted, labels = predicted[..., :-1], labels[..., 1:]
                y_pred.extend(predicted.reshape(-1).tolist())
                y_true.extend(labels.reshape(-1).tolist())
    finally:
        model.train(was_training)
    return y_true, y_pred


def accuracy(
    model: torch.nn.Module,
    dataloader: Any,
    *,
    device: str | torch.device | None = None,
    label_key: str | None = None,
    ignore_index: int | None = -100,
    shift_labels: bool = False,
) -> float:
    """Return accuracy of ``model`` on ``dataloader``.

    For classifiers this is per-example accuracy; for Seq2Seq or causal LMs it
    is teacher-forced token accuracy (use ``shift_labels=True`` for causal
    LMs). Labels equal to ``ignore_index`` (``-100`` by default, the PyTorch
    and Hugging Face convention) are excluded.
    """
    y_true, y_pred = predict(
        model, dataloader, device=device, label_key=label_key, shift_labels=shift_labels
    )
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if ignore_index is None or t != ignore_index]
    if not pairs:
        raise ValueError("No labelled examples found in dataloader")
    return sum(t == p for t, p in pairs) / len(pairs)


def evaluate_tasks(
    model: torch.nn.Module,
    dataloaders: Sequence[Any],
    *,
    evaluator: ContinualEvaluator | None = None,
    checkpoint: int | None = None,
    device: str | torch.device | None = None,
    label_key: str | None = None,
    shift_labels: bool = False,
) -> list[float]:
    """Evaluate ``model`` on every task's dataloader.

    If ``evaluator`` and ``checkpoint`` are given, the scores are also recorded
    as row ``checkpoint`` of the evaluator's accuracy matrix.
    """
    if (evaluator is None) != (checkpoint is None):
        raise ValueError("Pass both evaluator and checkpoint, or neither")

    def score(task: int) -> float:
        return accuracy(
            model, dataloaders[task], device=device, label_key=label_key, shift_labels=shift_labels
        )

    if evaluator is not None:
        if len(dataloaders) != evaluator.number_of_tasks:
            raise ValueError("Provide one dataloader per task")
        return evaluator.evaluate(checkpoint, score)
    return [score(task) for task in range(len(dataloaders))]


__all__ = ["predict", "accuracy", "evaluate_tasks"]
