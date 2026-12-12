"""Knowledge-graph evaluation: link prediction and entity learning.

* Link prediction (MR, MRR, Hits@k, raw and filtered; head, tail, and
  relation prediction), also available as
  :mod:`CREvaluator.metrics.link_prediction`.
* :mod:`~CREvaluator.knowledge_graph.entity_learning`: metrics split by seen,
  emerging, and unseen entities, and entity coverage of extracted graphs.

Only NumPy is required.
"""

from ..metrics.link_prediction import (
    evaluate_link_prediction,
    evaluate_ranked_predictions,
    hits_at_k,
    mean_rank,
    mean_reciprocal_rank,
    rank_from_predictions,
    rank_of_target,
    ranking_metrics,
)
from .entity_learning import entity_coverage, entity_learning_metrics, split_by_entity_novelty

__all__ = [
    "entity_coverage",
    "entity_learning_metrics",
    "evaluate_link_prediction",
    "evaluate_ranked_predictions",
    "hits_at_k",
    "mean_rank",
    "mean_reciprocal_rank",
    "rank_from_predictions",
    "rank_of_target",
    "ranking_metrics",
    "split_by_entity_novelty",
]
