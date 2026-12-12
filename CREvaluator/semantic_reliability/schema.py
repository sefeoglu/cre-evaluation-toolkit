"""Schema-aware categorization of predicted relations (no extra dependencies).

LLMs often predict relations that are wrong under a closed schema but still
semantically valid: a synonym of the gold relation, or its inverse. Counting
these as plain errors overstates hallucination. Following Efeoglu and Paschke,
"SHACL-Based Symbolic Memory for Continual Relation Extraction and
Hallucination Resolution" (Journal of Web Semantics, 2026), each prediction is
put in one category:

* ``correct``: equals the gold relation.
* ``canonical``: a known synonym of the gold relation (same canonical form).
* ``inverse``: the inverse of the gold relation (head and tail swapped).
* ``in_schema_error``: a different relation from the schema; a genuine error.
* ``out_of_schema``: not in the schema and not resolvable; a hallucination
  candidate that may need human validation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

CATEGORIES = ("correct", "canonical", "inverse", "in_schema_error", "out_of_schema")


def _norm(text: str) -> str:
    return " ".join(str(text).strip().lower().replace("_", " ").split())


def categorize_relations(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    schema: Iterable[str],
    canonical: Mapping[str, str] | None = None,
    inverse: Mapping[str, str] | None = None,
) -> list[str]:
    """Assign each predicted relation one of :data:`CATEGORIES`.

    * ``schema``: the allowed relation labels.
    * ``canonical``: maps surface forms (synonyms, paraphrases) to a canonical
      relation, e.g. ``{"founder of": "founded by"}``.
    * ``inverse``: maps a relation to its inverse, e.g.
      ``{"parent of": "child of"}``. It is applied in both directions.

    Matching ignores case, surrounding whitespace, and underscores.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    schema_set = {_norm(label) for label in schema}
    canon = {_norm(k): _norm(v) for k, v in (canonical or {}).items()}
    inv: dict[str, str] = {}
    for k, v in (inverse or {}).items():
        inv[_norm(k)] = _norm(v)
        inv.setdefault(_norm(v), _norm(k))

    def canonical_form(label: str) -> str:
        return canon.get(label, label)

    categories = []
    for prediction, reference in zip(predictions, references):
        pred, ref = _norm(prediction), _norm(reference)
        if pred == ref:
            categories.append("correct")
        elif canonical_form(pred) == canonical_form(ref):
            categories.append("canonical")
        elif inv.get(canonical_form(pred)) == canonical_form(ref) or inv.get(pred) == ref:
            categories.append("inverse")
        elif pred in schema_set or canonical_form(pred) in schema_set:
            categories.append("in_schema_error")
        else:
            categories.append("out_of_schema")
    return categories


def hallucination_report(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    schema: Iterable[str],
    canonical: Mapping[str, str] | None = None,
    inverse: Mapping[str, str] | None = None,
) -> dict[str, float | int | dict]:
    """Summarize :func:`categorize_relations` into rates.

    Returns ``strict_accuracy`` (exact matches), ``resolved_accuracy``
    (correct + canonical + inverse), ``hallucination_rate`` (out of schema),
    ``in_schema_error_rate``, per-category ``counts``, and ``total``.
    """
    categories = categorize_relations(
        predictions, references, schema=schema, canonical=canonical, inverse=inverse
    )
    if not categories:
        raise ValueError("predictions must not be empty")
    counts = Counter(categories)
    total = len(categories)
    return {
        "strict_accuracy": counts["correct"] / total,
        "resolved_accuracy": (counts["correct"] + counts["canonical"] + counts["inverse"]) / total,
        "hallucination_rate": counts["out_of_schema"] / total,
        "in_schema_error_rate": counts["in_schema_error"] / total,
        "counts": {category: counts[category] for category in CATEGORIES},
        "total": total,
    }


def schema_conformance_rate(predictions: Sequence[str], schema: Iterable[str]) -> float:
    """Share of predicted relations that belong to ``schema``."""
    if not predictions:
        raise ValueError("predictions must not be empty")
    schema_set = {_norm(label) for label in schema}
    return sum(_norm(p) in schema_set for p in predictions) / len(predictions)


__all__ = ["CATEGORIES", "categorize_relations", "hallucination_report", "schema_conformance_rate"]
