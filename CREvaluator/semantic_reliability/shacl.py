"""SHACL validation of predicted knowledge-graph triples.

Requires ``rdflib`` and ``pyshacl``: ``pip install "crevaluator[semantic]"``.

Predicted triples (plain strings or RDF terms) are converted into an RDF
graph and validated against SHACL shapes, for example domain/range
constraints, cardinality, or allowed predicates. The result reports which
triples violate the shapes, which helps separate genuine schema errors from
semantically valid predictions.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

try:
    from pyshacl import validate as _pyshacl_validate
    from rdflib import RDF, Graph, Literal, Namespace, URIRef
    from rdflib.term import Node
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "CREvaluator.semantic_reliability.shacl requires rdflib and pyshacl. "
        'Install them with: pip install "crevaluator[semantic]"'
    ) from exc

SH = Namespace("http://www.w3.org/ns/shacl#")


def to_term(value: Any, namespace: str) -> Node:
    """Convert a label or IRI to an RDF term.

    RDF terms are returned unchanged; strings starting with ``http://``,
    ``https://``, or ``urn:`` become IRIs; other strings become
    ``namespace + label`` with spaces replaced by underscores.
    """
    if isinstance(value, Node):
        return value
    text = str(value).strip()
    if text.startswith(("http://", "https://", "urn:")):
        return URIRef(text)
    return URIRef(namespace + quote(text.replace(" ", "_"), safe="_-.~"))


def triples_to_graph(
    triples: Iterable[tuple[Hashable, Hashable, Hashable]],
    *,
    namespace: str = "http://example.org/",
    entity_types: Mapping[Hashable, Hashable] | None = None,
    literal_relations: Iterable[Hashable] = (),
) -> Graph:
    """Build an RDF graph from ``(head, relation, tail)`` triples.

    ``entity_types`` adds ``rdf:type`` statements (needed when shapes target
    classes). Objects of ``literal_relations`` become literals instead of IRIs.
    """
    graph = Graph()
    graph.bind("ex", Namespace(namespace))
    literal = {str(r) for r in literal_relations}
    for head, relation, tail in triples:
        obj = Literal(tail) if str(relation) in literal else to_term(tail, namespace)
        graph.add((to_term(head, namespace), to_term(relation, namespace), obj))
    for entity, cls in (entity_types or {}).items():
        graph.add((to_term(entity, namespace), RDF.type, to_term(cls, namespace)))
    return graph


def _load_graph(source: Graph | str | Path, fmt: str) -> Graph:
    if isinstance(source, Graph):
        return source
    graph = Graph()
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).exists()):
        graph.parse(str(source), format=fmt)
    else:
        graph.parse(data=source, format=fmt)
    return graph


@dataclass
class SHACLReport:
    """Result of :func:`validate_triples`."""

    conforms: bool
    total_triples: int
    violations: list[dict[str, Any]] = field(default_factory=list)
    violating_triples: list[tuple] = field(default_factory=list)
    text: str = ""

    @property
    def violation_rate(self) -> float:
        """Share of input triples involved in at least one violation."""
        return len(self.violating_triples) / self.total_triples if self.total_triples else 0.0

    @property
    def conformance_rate(self) -> float:
        return 1.0 - self.violation_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "conforms": self.conforms,
            "total_triples": self.total_triples,
            "violation_rate": self.violation_rate,
            "conformance_rate": self.conformance_rate,
            "violations": self.violations,
            "violating_triples": [list(map(str, t)) for t in self.violating_triples],
        }


def validate_triples(
    triples: Sequence[tuple[Hashable, Hashable, Hashable]],
    shapes: Graph | str | Path,
    *,
    namespace: str = "http://example.org/",
    entity_types: Mapping[Hashable, Hashable] | None = None,
    literal_relations: Iterable[Hashable] = (),
    ontology: Graph | str | Path | None = None,
    shapes_format: str = "turtle",
    inference: str = "none",
) -> SHACLReport:
    """Validate predicted triples against SHACL ``shapes``.

    ``shapes`` (and ``ontology``) may be an ``rdflib.Graph``, a file path, or a
    Turtle string. Labels are mapped to IRIs in ``namespace`` (see
    :func:`to_term`), so write shapes using the same namespace.

    A triple counts as violating when a validation result's focus node is its
    subject and the result path is its predicate, or when the result concerns
    its subject without a path (node-level constraints).
    """
    triples = [tuple(t) for t in triples]
    data = triples_to_graph(
        triples, namespace=namespace, entity_types=entity_types, literal_relations=literal_relations
    )
    shapes_graph = _load_graph(shapes, shapes_format)
    ont_graph = _load_graph(ontology, shapes_format) if ontology is not None else None
    conforms, results_graph, results_text = _pyshacl_validate(
        data, shacl_graph=shapes_graph, ont_graph=ont_graph, inference=inference,
        abort_on_first=False, allow_warnings=True,
    )

    violations = []
    for result in results_graph.subjects(RDF.type, SH.ValidationResult):
        def value(predicate):
            return results_graph.value(result, predicate)

        violations.append({
            "focus_node": value(SH.focusNode),
            "path": value(SH.resultPath),
            "value": value(SH.value),
            "message": str(value(SH.resultMessage) or ""),
            "severity": str(value(SH.resultSeverity) or "").rsplit("#", 1)[-1],
            "constraint": str(value(SH.sourceConstraintComponent) or "").rsplit("#", 1)[-1],
        })

    literal = {str(r) for r in literal_relations}
    violating = []
    for triple in triples:
        head, relation, tail = triple
        s, p = to_term(head, namespace), to_term(relation, namespace)
        o = Literal(tail) if str(relation) in literal else to_term(tail, namespace)
        for v in violations:
            if v["focus_node"] == s and (v["path"] is None or v["path"] == p):
                violating.append(triple)
                break
            if v["focus_node"] == o and v["path"] is None:
                violating.append(triple)
                break

    return SHACLReport(
        conforms=bool(conforms),
        total_triples=len(triples),
        violations=violations,
        violating_triples=violating,
        text=results_text,
    )


__all__ = ["SHACLReport", "to_term", "triples_to_graph", "validate_triples"]
