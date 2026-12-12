Semantic reliability
====================

:mod:`CREvaluator.semantic_reliability` checks whether predicted relations and
triples are trustworthy, beyond plain accuracy: do they respect the schema,
are they consistent, and is the model's confidence calibrated? The approach
follows the Journal of Web Semantics paper (see :doc:`citation`).

SHACL validation
----------------

Validate predicted triples against SHACL shapes (requires
``pip install "crevaluator[semantic]"``):

.. code-block:: python

    from CREvaluator.semantic_reliability import validate_triples

    shapes = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix ex: <http://example.org/> .
    ex:FoundedBy a sh:NodeShape ;
        sh:targetSubjectsOf ex:founded_by ;
        sh:property [ sh:path ex:founded_by ; sh:class ex:Person ] .
    """
    report = validate_triples(
        [("Acme", "founded by", "Alice"), ("Globex", "founded by", "Paris")],
        shapes,
        entity_types={"Alice": "Person", "Paris": "City"},
    )
    report.conforms, report.violation_rate, report.violating_triples

Labels are mapped to IRIs in ``namespace`` (default ``http://example.org/``,
spaces become underscores); full IRIs such as Wikidata URIs are kept as is.
Shapes and an optional ontology can be Turtle strings, file paths, or
``rdflib.Graph`` objects.

Schema categories and hallucination
-----------------------------------

A prediction that misses the gold label may still be a synonym or the inverse
relation. ``hallucination_report`` separates these from true errors:

.. code-block:: python

    from CREvaluator.semantic_reliability import hallucination_report

    report = hallucination_report(
        predictions, references,
        schema=relation_types,
        canonical={"founder": "founded by"},     # synonyms -> canonical relation
        inverse={"parent of": "child of"},
    )
    report["strict_accuracy"], report["resolved_accuracy"], report["hallucination_rate"]

Categories: ``correct``, ``canonical``, ``inverse``, ``in_schema_error``, and
``out_of_schema`` (hallucination candidates). Plot them with
:func:`~CREvaluator.viz.plot_prediction_categories`.

Consistency
-----------

* ``agreement_rate(run_a, run_b)``: same answers across two runs.
* ``self_consistency(samples_per_input)``: agreement of sampled generations
  with their majority answer.
* ``prediction_stability(predictions_by_checkpoint)``: agreement between
  consecutive continual-learning checkpoints on a fixed test set.
* ``functional_violations(triples, functional_relations)`` and
  ``inverse_consistency(triples, inverse_pairs)``: logical consistency of a
  predicted graph.

Uncertainty
-----------

* ``expected_calibration_error`` / ``maximum_calibration_error`` and
  ``reliability_bins``: does confidence match accuracy? Plot with
  :func:`~CREvaluator.viz.plot_reliability_diagram`.
* ``brier_score``: squared error of predicted probabilities.
* ``predictive_entropy`` and ``mutual_information``: total and epistemic
  uncertainty (from repeated stochastic predictions).
* ``sequence_confidence(token_logprobs)``: confidence of a generated answer.

API
---

.. automodule:: CREvaluator.semantic_reliability.shacl
    :members: validate_triples, SHACLReport, triples_to_graph, to_term

.. automodule:: CREvaluator.semantic_reliability.schema
    :members:

.. automodule:: CREvaluator.semantic_reliability.consistency
    :members:

.. automodule:: CREvaluator.semantic_reliability.uncertainty
    :members:
