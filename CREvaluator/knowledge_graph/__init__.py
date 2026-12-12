"""Knowledge-graph evaluation: link prediction and entity learning.

* Link prediction (MR, MRR, Hits@k, raw and filtered; head, tail, and
  relation prediction), also available as
  :mod:`CREvaluator.metrics.link_prediction`.
* :mod:`~CREvaluator.knowledge_graph.entity_learning`: metrics split by seen,
  emerging, and unseen entities, and entity coverage of extracted graphs.

* :mod:`~CREvaluator.knowledge_graph.models`: trainable GNN link predictors
  (GCN, R-GCN, relation-aware GAT) and lightweight KGE decoders in pure
  PyTorch (``pip install "crevaluator[torch]"``). For the full KG-embedding
  model zoo use PyKEEN through
  :mod:`CREvaluator.integrations.pykeen` (``pip install "crevaluator[kge]"``).

The metrics need only NumPy; model names are imported lazily.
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

_MODEL_EXPORTS = {
    "ComplEx", "DistMult", "GAT", "GATLayer", "GCN", "GCNLayer", "GNNLinkPredictor", "KGEModel", "RGCN",
    "RGCNLayer", "RotatE", "TransE", "TripleIndex", "evaluate_kg_model", "make_score_fn", "train_link_predictor",
}


def __getattr__(name):
    if name in _MODEL_EXPORTS:
        from . import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ComplEx",
    "DistMult",
    "GAT",
    "GCN",
    "GNNLinkPredictor",
    "RGCN",
    "RotatE",
    "TransE",
    "TripleIndex",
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
    "evaluate_kg_model",
    "make_score_fn",
    "split_by_entity_novelty",
    "train_link_predictor",
]
