"""Scoring generated relation labels."""

from __future__ import annotations

import re
from collections.abc import Sequence

from sklearn.metrics import precision_recall_fscore_support

from .data import ANSWER_MARKER


def postprocess_answer(text: str, marker: str = ANSWER_MARKER) -> str:
    """Extract the predicted label from generated text.

    Keeps the text after the last ``marker`` (if present), takes its first
    non-empty line, and collapses whitespace.
    """
    if marker and marker in text:
        text = text.rsplit(marker, 1)[-1]
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return re.sub(r"\s+", " ", lines[0]) if lines else ""


def relation_match(prediction: str, reference: str) -> float:
    """``score_fn`` for generation accuracy: case-insensitive label match."""
    return float(postprocess_answer(prediction).lower() == postprocess_answer(reference).lower())


def relation_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, float]:
    """Accuracy and micro precision/recall/F1 for predicted relation labels.

    Predictions are post-processed with :func:`postprocess_answer` and compared
    case-insensitively. When ``labels`` (the task's relation types) is given,
    precision/recall/F1 are micro-averaged over those labels only, so
    predictions outside the label set count as errors without adding a class.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not references:
        raise ValueError("references must not be empty")
    preds = [postprocess_answer(p).lower() for p in predictions]
    refs = [postprocess_answer(r).lower() for r in references]
    label_set = sorted({label.lower() for label in labels}) if labels is not None else sorted(set(refs))
    precision, recall, f1, _ = precision_recall_fscore_support(
        refs, preds, labels=label_set, average="micro", zero_division=0
    )
    return {
        "accuracy": sum(p == r for p, r in zip(preds, refs)) / len(refs),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


__all__ = ["postprocess_answer", "relation_match", "relation_metrics"]
