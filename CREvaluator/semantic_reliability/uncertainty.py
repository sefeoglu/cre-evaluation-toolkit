"""Uncertainty and calibration metrics (NumPy only).

Use these to check whether a model's confidence matches its accuracy, and to
quantify predictive uncertainty, for example of an LLM's predicted relations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _confidences_and_correct(confidences: Any, correct: Any) -> tuple[np.ndarray, np.ndarray]:
    conf = np.asarray(confidences, dtype=float).reshape(-1)
    hits = np.asarray(correct, dtype=float).reshape(-1)
    if conf.size == 0:
        raise ValueError("confidences must not be empty")
    if conf.shape != hits.shape:
        raise ValueError("confidences and correct must have the same length")
    if np.any(~np.isfinite(conf)) or np.any((conf < 0) | (conf > 1)):
        raise ValueError("confidences must be probabilities in [0, 1]")
    if np.any((hits != 0) & (hits != 1)):
        raise ValueError("correct must contain only 0/1 or booleans")
    return conf, hits


def reliability_bins(confidences: Any, correct: Any, n_bins: int = 10) -> list[dict[str, float]]:
    """Equal-width confidence bins with their mean confidence, accuracy, and count.

    Empty bins are omitted. This is the data behind a reliability diagram.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    conf, hits = _confidences_and_correct(confidences, correct)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-inclusive bins, with confidence 0 placed in the first bin.
    index = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = index == b
        if mask.any():
            bins.append({
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "confidence": float(conf[mask].mean()),
                "accuracy": float(hits[mask].mean()),
                "count": int(mask.sum()),
            })
    return bins


def expected_calibration_error(confidences: Any, correct: Any, n_bins: int = 10) -> float:
    """Expected Calibration Error: count-weighted mean ``|accuracy - confidence|`` over bins.

    ``confidences`` are the probabilities of the predicted answers and
    ``correct`` marks whether each prediction was right. 0 is perfectly
    calibrated.
    """
    bins = reliability_bins(confidences, correct, n_bins)
    total = sum(b["count"] for b in bins)
    return sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in bins) / total


def maximum_calibration_error(confidences: Any, correct: Any, n_bins: int = 10) -> float:
    """Largest ``|accuracy - confidence|`` over non-empty bins."""
    return max(abs(b["accuracy"] - b["confidence"]) for b in reliability_bins(confidences, correct, n_bins))


def _probabilities(probabilities: Any) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim == 1:
        probs = probs[None, :]
    if probs.size == 0 or np.any(~np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("probabilities must be non-negative finite numbers")
    if not np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError("each probability vector must sum to 1")
    return probs


def brier_score(probabilities: Any, labels: Sequence[int]) -> float:
    """Multi-class Brier score: mean squared error between probabilities and one-hot labels.

    ``probabilities`` has shape ``(n, classes)``; ``labels`` holds class indices.
    0 is best, 2 is worst.
    """
    probs = _probabilities(probabilities)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if len(labels) != len(probs):
        raise ValueError("Provide one label per probability vector")
    if np.any((labels < 0) | (labels >= probs.shape[-1])):
        raise ValueError("labels must be valid class indices")
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=-1)))


def _entropy(probs: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probs > 0, probs * np.log(probs), 0.0)
    return -terms.sum(axis=-1)


def predictive_entropy(probabilities: Any, normalize: bool = False) -> np.ndarray:
    """Entropy (nats) of each probability vector; ``normalize`` divides by ``log(classes)``."""
    probs = _probabilities(probabilities)
    entropy = _entropy(probs)
    if normalize and probs.shape[-1] > 1:
        entropy = entropy / np.log(probs.shape[-1])
    return entropy


def mutual_information(sample_probabilities: Any) -> np.ndarray:
    """Epistemic uncertainty from repeated stochastic predictions (BALD).

    ``sample_probabilities`` has shape ``(samples, n, classes)``, e.g. from MC
    dropout or several sampled generations. Returns, per input, the entropy of
    the mean prediction minus the mean entropy of the samples.
    """
    probs = np.asarray(sample_probabilities, dtype=float)
    if probs.ndim != 3:
        raise ValueError("sample_probabilities must have shape (samples, n, classes)")
    _probabilities(probs.reshape(-1, probs.shape[-1]))
    return _entropy(probs.mean(axis=0)) - _entropy(probs).mean(axis=0)


def sequence_confidence(token_logprobs: Sequence[float]) -> float:
    """Confidence of a generated answer: geometric-mean token probability.

    Pass the log-probabilities of the generated tokens (for example from
    ``model.generate(..., output_scores=True)``).
    """
    values = np.asarray(token_logprobs, dtype=float)
    if values.size == 0 or np.any(~np.isfinite(values)) or np.any(values > 1e-9):
        raise ValueError("token_logprobs must be non-empty, finite, and <= 0")
    return float(np.exp(values.mean()))


__all__ = [
    "reliability_bins",
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "predictive_entropy",
    "mutual_information",
    "sequence_confidence",
]
