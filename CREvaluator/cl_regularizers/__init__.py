"""Regularization-based continual-learning methods for Hugging Face ``Trainer``.

Each method is a mixin plus ready-made ``Trainer`` and ``Seq2SeqTrainer``
subclasses that add a quadratic penalty keeping important parameters close to
their values after earlier tasks:

* :mod:`~CREvaluator.cl_regularizers.ewc`: Elastic Weight Consolidation
* :mod:`~CREvaluator.cl_regularizers.mas`: Memory Aware Synapses
* :mod:`~CREvaluator.cl_regularizers.si`: Synaptic Intelligence

All trainers share the same workflow: ``train()`` on a task, then
``consolidate()`` before moving to the next one.

Requires PyTorch and transformers: ``pip install "crevaluator[huggingface]"``.

Reference: S. Efeoglu and A. Paschke. "SHACL-Based Symbolic Memory for
Continual Relation Extraction and Hallucination Resolution." Journal of Web
Semantics, 2026. https://doi.org/10.1016/j.websem.2026.100892
"""

from ._base import accumulate_importance, freeze_old_params, quadratic_penalty, snapshot_params
from .ewc import EWCMixin, EWCSeq2SeqTrainer, EWCTrainer, compute_fisher
from .mas import MASMixin, MASSeq2SeqTrainer, MASTrainer, compute_mas_importance
from .si import SIMixin, SISeq2SeqTrainer, SITrainer

__all__ = [
    "EWCMixin",
    "EWCTrainer",
    "EWCSeq2SeqTrainer",
    "compute_fisher",
    "MASMixin",
    "MASTrainer",
    "MASSeq2SeqTrainer",
    "compute_mas_importance",
    "SIMixin",
    "SITrainer",
    "SISeq2SeqTrainer",
    "snapshot_params",
    "freeze_old_params",
    "accumulate_importance",
    "quadratic_penalty",
]
