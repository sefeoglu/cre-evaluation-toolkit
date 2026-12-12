"""Entity learning: how well a model handles new versus already-seen entities.

In continual knowledge-graph learning, new tasks bring new entities. A model
can do well on triples about entities it has seen before while failing on
emerging ones, or keep new entities and forget old ones. These helpers split
link-prediction ranks by entity novelty and measure entity coverage of an
extracted graph.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

from ..metrics.link_prediction import ranking_metrics


def split_by_entity_novelty(
    test_triples: Sequence[tuple[Hashable, Hashable, Hashable]],
    seen_entities: Iterable[Hashable],
) -> dict[str, list[int]]:
    """Group test-triple indices by whether their entities were seen in training.

    * ``seen``: head and tail were both seen.
    * ``emerging``: exactly one of them is new.
    * ``unseen``: both are new.
    """
    seen = set(seen_entities)
    groups: dict[str, list[int]] = {"seen": [], "emerging": [], "unseen": []}
    for index, (head, _, tail) in enumerate(test_triples):
        known = (head in seen) + (tail in seen)
        groups[{2: "seen", 1: "emerging", 0: "unseen"}[known]].append(index)
    return groups


def entity_learning_metrics(
    test_triples: Sequence[tuple[Hashable, Hashable, Hashable]],
    ranks: Sequence[float | None],
    *,
    seen_entities: Iterable[Hashable],
    ks: Sequence[int] = (1, 3, 10),
) -> dict[str, dict | None]:
    """Link-prediction metrics separately for seen, emerging, and unseen entities.

    ``ranks[i]`` is the rank of the correct answer for ``test_triples[i]``,
    e.g. ``report["tail"]["filtered_ranks"]`` from
    :func:`CREvaluator.metrics.link_prediction.evaluate_link_prediction` with
    ``return_ranks=True``. Groups without triples are ``None``. Each group
    also reports its ``count``.
    """
    if len(ranks) != len(test_triples):
        raise ValueError("Provide one rank per test triple")
    report: dict[str, dict | None] = {}
    for group, indices in split_by_entity_novelty(test_triples, seen_entities).items():
        if not indices:
            report[group] = None
            continue
        metrics = ranking_metrics([ranks[i] for i in indices], ks)
        metrics["count"] = len(indices)
        report[group] = metrics
    return report


def entity_coverage(
    predicted_triples: Iterable[tuple[Hashable, Hashable, Hashable]],
    reference_triples: Iterable[tuple[Hashable, Hashable, Hashable]],
) -> dict[str, float]:
    """Entity-level precision, recall, and F1 of an extracted knowledge graph.

    Compares the set of entities (heads and tails) in the predicted triples
    with those in the reference triples. Strings are compared
    case-insensitively.
    """

    def entities(triples):
        found = set()
        for head, _, tail in triples:
            for entity in (head, tail):
                found.add(entity.strip().lower() if isinstance(entity, str) else entity)
        return found

    predicted, reference = entities(predicted_triples), entities(reference_triples)
    if not reference:
        raise ValueError("reference_triples must contain at least one entity")
    overlap = len(predicted & reference)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(reference)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


__all__ = ["split_by_entity_novelty", "entity_learning_metrics", "entity_coverage"]
