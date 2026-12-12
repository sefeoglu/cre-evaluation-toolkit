"""Semantic reliability of predicted relations and knowledge graphs.

* :mod:`~CREvaluator.semantic_reliability.shacl`: SHACL validation of
  predicted triples (requires ``pip install "crevaluator[semantic]"``).
* :mod:`~CREvaluator.semantic_reliability.schema`: schema-aware
  categorization of predictions (correct, canonical synonym, inverse,
  in-schema error, out-of-schema hallucination).
* :mod:`~CREvaluator.semantic_reliability.consistency`: agreement across
  runs and checkpoints, self-consistency, functional and inverse consistency.
* :mod:`~CREvaluator.semantic_reliability.uncertainty`: calibration (ECE,
  Brier) and predictive uncertainty (entropy, mutual information).

Reference: S. Efeoglu and A. Paschke. "SHACL-Based Symbolic Memory for
Continual Relation Extraction and Hallucination Resolution." Journal of Web
Semantics, 2026. https://doi.org/10.1016/j.websem.2026.100892
"""

from .consistency import (
    agreement_rate,
    functional_violations,
    inverse_consistency,
    majority_vote,
    prediction_stability,
    self_consistency,
)
from .schema import CATEGORIES, categorize_relations, hallucination_report, schema_conformance_rate
from .uncertainty import (
    brier_score,
    expected_calibration_error,
    maximum_calibration_error,
    mutual_information,
    predictive_entropy,
    reliability_bins,
    sequence_confidence,
)

_SHACL_EXPORTS = {"SHACLReport", "to_term", "triples_to_graph", "validate_triples"}


def __getattr__(name):
    if name in _SHACL_EXPORTS:
        from . import shacl

        return getattr(shacl, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CATEGORIES",
    "SHACLReport",
    "agreement_rate",
    "brier_score",
    "categorize_relations",
    "expected_calibration_error",
    "functional_violations",
    "hallucination_report",
    "inverse_consistency",
    "majority_vote",
    "maximum_calibration_error",
    "mutual_information",
    "prediction_stability",
    "predictive_entropy",
    "reliability_bins",
    "schema_conformance_rate",
    "self_consistency",
    "sequence_confidence",
    "to_term",
    "triples_to_graph",
    "validate_triples",
]
