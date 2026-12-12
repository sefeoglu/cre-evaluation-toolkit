"""Trainable knowledge-graph models (pure PyTorch).

* KG embeddings: :class:`TransE`, :class:`DistMult`, :class:`ComplEx`,
  :class:`RotatE`.
* GNN encoders with a KGE decoder: :class:`GCN`, :class:`RGCN`, and
  relation-aware :class:`GAT` (graph attention).
* :class:`TripleIndex`, :func:`train_link_predictor`, and
  :func:`evaluate_kg_model` to train and rank with the link-prediction
  metrics.

Requires PyTorch: ``pip install "crevaluator[torch]"``.
"""

from .embeddings import DECODERS, ComplEx, DistMult, KGEModel, RotatE, TransE, decode
from .gnn import ENCODERS, GAT, GCN, RGCN, GATLayer, GCNLayer, GNNLinkPredictor, RGCNLayer
from .training import TripleIndex, evaluate_kg_model, make_score_fn, train_link_predictor

__all__ = [
    "ComplEx",
    "DECODERS",
    "DistMult",
    "ENCODERS",
    "GAT",
    "GATLayer",
    "GCN",
    "GCNLayer",
    "GNNLinkPredictor",
    "KGEModel",
    "RGCN",
    "RGCNLayer",
    "RotatE",
    "TransE",
    "TripleIndex",
    "decode",
    "evaluate_kg_model",
    "make_score_fn",
    "train_link_predictor",
]
