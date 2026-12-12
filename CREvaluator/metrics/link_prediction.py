"""Ranking metrics for knowledge-graph link prediction.

A test triple ``(head, relation, tail)`` is evaluated by hiding one position
and ranking every candidate for it:

* **Head prediction**: rank candidates for the subject in ``(?, r, t)``.
* **Tail prediction**: rank candidates for the object in ``(h, r, ?)``.
* **Relation prediction**: rank candidates for the predicate in ``(h, ?, t)``.

From the rank of the true answer (1 = best) the usual metrics follow:

* **Mean Rank (MR)**: average rank; lower is better, at least 1.
* **Mean Reciprocal Rank (MRR)**: average of ``1 / rank``; in (0, 1], higher is better.
* **Hits@k**: share of answers ranked in the top ``k`` (k = 1, 3, 10).

**Filtered** ranking removes the other candidates that also form a known true
triple (from train/validation/test) before ranking, so a model is not
penalised for ranking another correct answer above the test answer. Filtered
MRR and Hits@k are the standard numbers reported in link-prediction papers.

Scores can come from any model (``score_fn``), or a model can return an ordered
list of predictions (for example an LLM's beam outputs); see
:func:`rank_from_predictions` and :func:`evaluate_ranked_predictions`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from math import isfinite

import numpy as np

Triple = tuple[Hashable, Hashable, Hashable]
TARGETS = ("head", "relation", "tail")
_POSITION = {"head": 0, "relation": 1, "tail": 2}
TIE_BREAKING = ("realistic", "optimistic", "pessimistic")


# --------------------------------------------------------------------------- basic metrics


def _ranks(ranks: Iterable[float | None]) -> list[float | None]:
    values = [None if rank is None else float(rank) for rank in ranks]
    if not values:
        raise ValueError("ranks must not be empty")
    if any(rank is not None and (not isfinite(rank) or rank < 1) for rank in values):
        raise ValueError("ranks must be finite numbers >= 1 (or None for a missed answer)")
    return values


def mean_rank(ranks: Iterable[float]) -> float:
    """Mean Rank (MR): average rank of the true answer. Lower is better.

    Every rank must be known; use :func:`rank_from_predictions` with
    ``num_candidates`` to assign a rank to answers a model did not return.
    """
    values = _ranks(ranks)
    if any(rank is None for rank in values):
        raise ValueError("Mean rank needs every rank; pass num_candidates when ranking predictions")
    return sum(values) / len(values)


def mean_reciprocal_rank(ranks: Iterable[float | None]) -> float:
    """Mean Reciprocal Rank (MRR): average of ``1 / rank``. ``None`` (missed) counts as 0."""
    values = _ranks(ranks)
    return sum(0.0 if rank is None else 1.0 / rank for rank in values) / len(values)


def hits_at_k(ranks: Iterable[float | None], k: int) -> float:
    """Hits@k: share of true answers ranked within the top ``k``. ``None`` counts as a miss."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    values = _ranks(ranks)
    return sum(rank is not None and rank <= k for rank in values) / len(values)


def ranking_metrics(ranks: Iterable[float | None], ks: Sequence[int] = (1, 3, 10)) -> dict[str, float | None]:
    """Return ``mr``, ``mrr``, and ``hits@k`` for each ``k`` from a list of ranks.

    ``mr`` is ``None`` when some ranks are unknown (``None``).
    """
    values = _ranks(ranks)
    result: dict[str, float | None] = {
        "mr": None if any(rank is None for rank in values) else mean_rank(values),
        "mrr": mean_reciprocal_rank(values),
    }
    for k in ks:
        result[f"hits@{k}"] = hits_at_k(values, k)
    return result


# --------------------------------------------------------------------------- computing ranks


def rank_of_target(
    scores: Sequence[float],
    target_index: int,
    *,
    filter_indices: Iterable[int] = (),
    tie_breaking: str = "realistic",
    higher_is_better: bool = True,
) -> float:
    """Rank of ``scores[target_index]`` among all candidate scores (1 = best).

    ``filter_indices`` are candidates removed before ranking (filtered
    setting); the target itself is never removed. Ties are resolved with
    ``tie_breaking``: ``"optimistic"`` (target ranked first among equals),
    ``"pessimistic"`` (last), or ``"realistic"`` (their mean, the default;
    it does not reward models that output constant scores).
    """
    if tie_breaking not in TIE_BREAKING:
        raise ValueError(f"tie_breaking must be one of {TIE_BREAKING}")
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("scores must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    if not 0 <= target_index < len(values):
        raise IndexError("target_index is out of range")
    if not higher_is_better:
        values = -values

    keep = np.ones(len(values), dtype=bool)
    for index in filter_indices:
        if index != target_index:
            keep[index] = False
    target = values[target_index]
    others = np.delete(values, target_index)[np.delete(keep, target_index)]
    better = int(np.sum(others > target))
    ties = int(np.sum(others == target))
    optimistic, pessimistic = better + 1, better + ties + 1
    if tie_breaking == "optimistic":
        return float(optimistic)
    if tie_breaking == "pessimistic":
        return float(pessimistic)
    return (optimistic + pessimistic) / 2


def rank_from_predictions(
    predictions: Sequence[Hashable],
    target: Hashable,
    *,
    known_true: Iterable[Hashable] = (),
    num_candidates: int | None = None,
) -> float | None:
    """Rank of ``target`` in an ordered prediction list (best first).

    Duplicates are ignored, and other ``known_true`` answers are removed
    first (filtered setting). If ``target`` is missing, the result is
    ``num_candidates`` (the worst possible rank) when given, else ``None``,
    which counts as a miss for MRR and Hits@k.
    """
    excluded = {answer for answer in known_true if answer != target}
    seen = set()
    position = 0
    for prediction in predictions:
        if prediction in excluded or prediction in seen:
            continue
        seen.add(prediction)
        position += 1
        if prediction == target:
            return float(position)
    if num_candidates is None:
        return None
    return float(max(num_candidates - len(excluded), position + 1))


# --------------------------------------------------------------------------- full evaluation


def _check_targets(targets: Iterable[str]) -> list[str]:
    chosen = list(targets)
    unknown = [target for target in chosen if target not in TARGETS]
    if unknown or not chosen:
        raise ValueError(f"targets must be chosen from {TARGETS}")
    return chosen


def _answer_index(triples: Iterable[Triple]) -> dict[str, dict[tuple, set]]:
    """For each target, map the two visible positions to all known answers."""
    index: dict[str, dict[tuple, set]] = {target: defaultdict(set) for target in TARGETS}
    for triple in triples:
        h, r, t = triple
        index["head"][(r, t)].add(h)
        index["relation"][(h, t)].add(r)
        index["tail"][(h, r)].add(t)
    return index


def _key(triple: Triple, target: str) -> tuple:
    h, r, t = triple
    return {"head": (r, t), "relation": (h, t), "tail": (h, r)}[target]


def _summarise(
    raw: dict[str, list], filtered: dict[str, list], ks: Sequence[int], return_ranks: bool = False
) -> dict[str, dict]:
    report: dict[str, dict] = {}
    for target in raw:
        metrics = ranking_metrics(raw[target], ks)
        metrics.update({f"filtered_{name}": value for name, value in ranking_metrics(filtered[target], ks).items()})
        metrics["count"] = len(raw[target])
        if return_ranks:
            metrics["ranks"] = list(raw[target])
            metrics["filtered_ranks"] = list(filtered[target])
        report[target] = metrics
    if "head" in raw and "tail" in raw:
        both_raw = raw["head"] + raw["tail"]
        both_filtered = filtered["head"] + filtered["tail"]
        metrics = ranking_metrics(both_raw, ks)
        metrics.update({f"filtered_{name}": value for name, value in ranking_metrics(both_filtered, ks).items()})
        metrics["count"] = len(both_raw)
        report["entity"] = metrics
    return report


def evaluate_link_prediction(
    test_triples: Sequence[Triple],
    score_fn: Callable[[list[Triple]], Sequence[float]],
    *,
    entities: Sequence[Hashable],
    relations: Sequence[Hashable] | None = None,
    known_triples: Iterable[Triple] | None = None,
    targets: Iterable[str] = ("head", "tail"),
    ks: Sequence[int] = (1, 3, 10),
    tie_breaking: str = "realistic",
    higher_is_better: bool = True,
    return_ranks: bool = False,
) -> dict[str, dict]:
    """Evaluate a triple-scoring model on head, tail, and/or relation prediction.

    For every test triple and target, all candidate triples are built by
    replacing that position with each entity (or relation), scored with
    ``score_fn(list_of_triples) -> scores``, and the true triple is ranked.

    ``known_triples`` should contain every true triple you know of (train,
    validation, and test); it defaults to ``test_triples``. It is used for the
    filtered metrics.

    Returns one dict per target (``"head"``, ``"tail"``, ``"relation"``) and,
    when both head and tail are evaluated, ``"entity"`` (their combination, the
    usual headline number). Each dict holds ``mr``, ``mrr``, ``hits@k``, the
    same keys prefixed with ``filtered_``, and ``count``. With
    ``return_ranks=True``, each per-target dict also holds ``ranks`` and
    ``filtered_ranks`` (one per test triple, in order), e.g. for
    :func:`CREvaluator.knowledge_graph.entity_learning_metrics`.
    """
    chosen = _check_targets(targets)
    if "relation" in chosen and not relations:
        raise ValueError("relations are required for relation prediction")
    candidates = {"head": list(entities), "tail": list(entities), "relation": list(relations or [])}
    for target in chosen:
        if len(set(candidates[target])) != len(candidates[target]):
            raise ValueError(f"{target} candidates must be unique")
    positions = {target: {value: i for i, value in enumerate(candidates[target])} for target in chosen}
    known = _answer_index(list(test_triples) if known_triples is None else known_triples)

    raw: dict[str, list] = {target: [] for target in chosen}
    filtered: dict[str, list] = {target: [] for target in chosen}
    for triple in test_triples:
        triple = tuple(triple)
        for target in chosen:
            position = _POSITION[target]
            answer = triple[position]
            if answer not in positions[target]:
                raise ValueError(f"{target} {answer!r} of {triple} is not among the candidates")
            corrupted = []
            for value in candidates[target]:
                candidate = list(triple)
                candidate[position] = value
                corrupted.append(tuple(candidate))
            scores = list(score_fn(corrupted))
            if len(scores) != len(corrupted):
                raise ValueError("score_fn must return one score per candidate triple")
            target_index = positions[target][answer]
            filter_indices = [
                positions[target][value]
                for value in known[target].get(_key(triple, target), ())
                if value in positions[target]
            ]
            options = {"tie_breaking": tie_breaking, "higher_is_better": higher_is_better}
            raw[target].append(rank_of_target(scores, target_index, **options))
            filtered[target].append(rank_of_target(scores, target_index, filter_indices=filter_indices, **options))
    return _summarise(raw, filtered, ks, return_ranks)


def evaluate_ranked_predictions(
    test_triples: Sequence[Triple],
    predictions: Sequence[Sequence[Hashable]],
    *,
    target: str = "tail",
    known_triples: Iterable[Triple] | None = None,
    num_candidates: int | None = None,
    ks: Sequence[int] = (1, 3, 10),
    return_ranks: bool = False,
) -> dict[str, dict]:
    """Evaluate ordered predictions (e.g. LLM or beam-search outputs).

    ``predictions[i]`` is the ranked list of answers predicted for the hidden
    ``target`` position of ``test_triples[i]``, best first. Returns the same
    structure as :func:`evaluate_link_prediction` for that single target.
    Answers missing from a list count as misses; pass ``num_candidates`` to
    give them the worst rank so MR can be computed.
    """
    [target] = _check_targets([target])
    if len(predictions) != len(test_triples):
        raise ValueError("Provide one prediction list per test triple")
    known = _answer_index(list(test_triples) if known_triples is None else known_triples)
    raw, filtered = {target: []}, {target: []}
    for triple, ranked in zip(test_triples, predictions):
        triple = tuple(triple)
        answer = triple[_POSITION[target]]
        raw[target].append(rank_from_predictions(ranked, answer, num_candidates=num_candidates))
        filtered[target].append(
            rank_from_predictions(
                ranked, answer, known_true=known[target].get(_key(triple, target), ()), num_candidates=num_candidates
            )
        )
    return _summarise(raw, filtered, ks, return_ranks)


__all__ = [
    "mean_rank",
    "mean_reciprocal_rank",
    "hits_at_k",
    "ranking_metrics",
    "rank_of_target",
    "rank_from_predictions",
    "evaluate_link_prediction",
    "evaluate_ranked_predictions",
]
