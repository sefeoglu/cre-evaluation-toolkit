"""Consistency of predictions across runs and within a predicted knowledge graph."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence


def _normalize(value: Hashable) -> Hashable:
    return value.strip().lower() if isinstance(value, str) else value


def agreement_rate(predictions_a: Sequence[Hashable], predictions_b: Sequence[Hashable]) -> float:
    """Share of inputs where two prediction runs give the same answer (strings compared case-insensitively)."""
    if len(predictions_a) != len(predictions_b):
        raise ValueError("Prediction lists must have the same length")
    if not predictions_a:
        raise ValueError("Predictions must not be empty")
    return sum(_normalize(a) == _normalize(b) for a, b in zip(predictions_a, predictions_b)) / len(predictions_a)


def majority_vote(samples: Sequence[Hashable]) -> Hashable:
    """Most frequent (normalized) answer; ties go to the earliest answer."""
    if not samples:
        raise ValueError("samples must not be empty")
    normalized = [_normalize(sample) for sample in samples]
    counts = Counter(normalized)
    best = max(counts.values())
    return next(value for value in normalized if counts[value] == best)


def self_consistency(samples_per_input: Sequence[Sequence[Hashable]]) -> float:
    """Mean share of sampled answers that agree with the majority answer.

    ``samples_per_input[i]`` holds several sampled predictions for input
    ``i`` (e.g. generations with temperature > 0). 1.0 means every sample
    agrees; low values flag unreliable inputs.
    """
    if not samples_per_input:
        raise ValueError("samples_per_input must not be empty")
    scores = []
    for samples in samples_per_input:
        winner = majority_vote(samples)
        scores.append(sum(_normalize(sample) == winner for sample in samples) / len(samples))
    return sum(scores) / len(scores)


def prediction_stability(predictions_by_checkpoint: Sequence[Sequence[Hashable]]) -> list[float]:
    """Agreement between consecutive checkpoints on the same test inputs.

    In continual learning, ``predictions_by_checkpoint[i]`` are the predictions
    on a fixed test set after task ``i``. Low agreement means the model keeps
    changing its answers (instability or forgetting) even where accuracy is
    unchanged.
    """
    if len(predictions_by_checkpoint) < 2:
        raise ValueError("Need predictions from at least two checkpoints")
    return [
        agreement_rate(previous, current)
        for previous, current in zip(predictions_by_checkpoint, predictions_by_checkpoint[1:])
    ]


def functional_violations(
    triples: Iterable[tuple[Hashable, Hashable, Hashable]],
    functional_relations: Iterable[Hashable],
) -> list[tuple[Hashable, Hashable, set]]:
    """Find subjects with more than one object for a functional relation.

    Returns ``(head, relation, objects)`` for every violation (for example a
    person with two different birth dates).
    """
    functional = set(functional_relations)
    objects: dict[tuple, set] = defaultdict(set)
    for head, relation, tail in triples:
        if relation in functional:
            objects[(head, relation)].add(tail)
    return [(head, relation, tails) for (head, relation), tails in objects.items() if len(tails) > 1]


def inverse_consistency(
    triples: Iterable[tuple[Hashable, Hashable, Hashable]],
    inverse_pairs: Mapping[Hashable, Hashable],
) -> float | None:
    """Share of triples whose inverse is also present.

    ``inverse_pairs`` maps a relation to its inverse (``{"parent_of":
    "child_of"}``); map a relation to itself for symmetric relations. Only
    triples with a relation in ``inverse_pairs`` count. Returns ``None`` when
    there are none.
    """
    triple_set = {tuple(triple) for triple in triples}
    checked = [(h, r, t) for h, r, t in triple_set if r in inverse_pairs]
    if not checked:
        return None
    return sum((t, inverse_pairs[r], h) in triple_set for h, r, t in checked) / len(checked)


__all__ = [
    "agreement_rate",
    "majority_vote",
    "self_consistency",
    "prediction_stability",
    "functional_violations",
    "inverse_consistency",
]
