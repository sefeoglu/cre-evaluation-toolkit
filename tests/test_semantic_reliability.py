import importlib.util
import math
import unittest

import numpy as np

from CREvaluator.semantic_reliability import (
    agreement_rate,
    brier_score,
    categorize_relations,
    expected_calibration_error,
    functional_violations,
    hallucination_report,
    inverse_consistency,
    majority_vote,
    maximum_calibration_error,
    mutual_information,
    prediction_stability,
    predictive_entropy,
    reliability_bins,
    schema_conformance_rate,
    self_consistency,
    sequence_confidence,
)

HAS_SHACL = importlib.util.find_spec("pyshacl") is not None and importlib.util.find_spec("rdflib") is not None


class UncertaintyTests(unittest.TestCase):
    def test_ece_hand_computed(self):
        conf = [0.95, 0.85, 0.15, 0.35]
        correct = [1, 0, 0, 1]
        # bins: (0.9,1]: conf .95 acc 1 -> .05; (0.8,.9]: .85 vs 0 -> .85; (.1,.2]: .15 vs 0 -> .15; (.3,.4]: .35 vs 1 -> .65
        self.assertAlmostEqual(expected_calibration_error(conf, correct), (0.05 + 0.85 + 0.15 + 0.65) / 4)
        self.assertAlmostEqual(maximum_calibration_error(conf, correct), 0.85)
        self.assertEqual(sum(b["count"] for b in reliability_bins(conf, correct)), 4)
        self.assertEqual(expected_calibration_error([1.0, 1.0], [True, True]), 0.0)
        self.assertEqual(len(reliability_bins([0.0, 1.0], [0, 1], n_bins=2)), 2)  # edges land in end bins

    def test_validation(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([1.5], [1])
        with self.assertRaises(ValueError):
            expected_calibration_error([0.5], [2])
        with self.assertRaises(ValueError):
            brier_score([[0.5, 0.6]], [0])

    def test_brier_entropy_mutual_information(self):
        self.assertAlmostEqual(brier_score([[1.0, 0.0], [0.5, 0.5]], [0, 1]), (0 + 0.5) / 2)
        entropy = predictive_entropy([[0.5, 0.5], [1.0, 0.0]])
        self.assertAlmostEqual(entropy[0], math.log(2))
        self.assertAlmostEqual(entropy[1], 0.0)
        self.assertAlmostEqual(predictive_entropy([0.5, 0.5], normalize=True)[0], 1.0)
        agree = np.array([[[0.9, 0.1]], [[0.9, 0.1]]])
        disagree = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
        self.assertAlmostEqual(mutual_information(agree)[0], 0.0)
        self.assertAlmostEqual(mutual_information(disagree)[0], math.log(2))
        self.assertAlmostEqual(sequence_confidence([math.log(0.5), math.log(0.5)]), 0.5)


class ConsistencyTests(unittest.TestCase):
    def test_agreement_and_self_consistency(self):
        self.assertEqual(agreement_rate(["Founded by", "x"], ["founded by ", "y"]), 0.5)
        self.assertEqual(majority_vote(["a", "b", "b"]), "b")
        self.assertEqual(majority_vote(["a", "b"]), "a")
        self.assertAlmostEqual(self_consistency([["a", "a", "b"], ["c", "c", "c"]]), (2 / 3 + 1) / 2)
        self.assertEqual(prediction_stability([["a", "b"], ["a", "c"], ["a", "c"]]), [0.5, 1.0])
        with self.assertRaises(ValueError):
            prediction_stability([["a"]])

    def test_graph_consistency(self):
        triples = [("ann", "born_in", "paris"), ("ann", "born_in", "rome"), ("bob", "born_in", "oslo"),
                   ("ann", "parent_of", "bob"), ("bob", "child_of", "ann"), ("cat", "parent_of", "dan"),
                   ("eve", "married_to", "fay")]
        violations = functional_violations(triples, ["born_in"])
        self.assertEqual(violations, [("ann", "born_in", {"paris", "rome"})])
        score = inverse_consistency(triples, {"parent_of": "child_of", "child_of": "parent_of", "married_to": "married_to"})
        self.assertAlmostEqual(score, 2 / 4)
        self.assertIsNone(inverse_consistency(triples, {"unknown": "unknown"}))


class SchemaTests(unittest.TestCase):
    schema = ["founded by", "parent of", "child of", "located in"]
    canonical = {"founder": "founded by", "established by": "founded by"}
    inverse = {"parent of": "child of"}

    def test_categories(self):
        predictions = ["Founded_By", "established by", "child of", "located in", "works for"]
        references = ["founded by", "founded by", "parent of", "founded by", "founded by"]
        self.assertEqual(
            categorize_relations(predictions, references, schema=self.schema, canonical=self.canonical, inverse=self.inverse),
            ["correct", "canonical", "inverse", "in_schema_error", "out_of_schema"],
        )
        report = hallucination_report(predictions, references, schema=self.schema,
                                      canonical=self.canonical, inverse=self.inverse)
        self.assertAlmostEqual(report["strict_accuracy"], 0.2)
        self.assertAlmostEqual(report["resolved_accuracy"], 0.6)
        self.assertAlmostEqual(report["hallucination_rate"], 0.2)
        self.assertEqual(report["total"], 5)
        self.assertAlmostEqual(schema_conformance_rate(predictions, self.schema), 3 / 5)


@unittest.skipUnless(HAS_SHACL, "pyshacl and rdflib are not installed")
class SHACLTests(unittest.TestCase):
    shapes = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:FoundedByShape a sh:NodeShape ;
    sh:targetSubjectsOf ex:founded_by ;
    sh:property [ sh:path ex:founded_by ; sh:class ex:Person ;
                  sh:message "founded_by must point to a Person" ] .

ex:PersonShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [ sh:path ex:born_in ; sh:maxCount 1 ] .
"""

    def test_validate_triples(self):
        from CREvaluator.semantic_reliability import validate_triples

        triples = [("Acme", "founded by", "Alice"), ("Globex", "founded by", "Paris"),
                   ("Alice", "born in", "Rome"), ("Alice", "born in", "Oslo")]
        types = {"Alice": "Person", "Paris": "City", "Acme": "Organization", "Globex": "Organization"}
        report = validate_triples(triples, self.shapes, entity_types=types)
        self.assertFalse(report.conforms)
        self.assertIn(("Globex", "founded by", "Paris"), report.violating_triples)
        self.assertIn(("Alice", "born in", "Rome"), report.violating_triples)
        self.assertNotIn(("Acme", "founded by", "Alice"), report.violating_triples)
        self.assertAlmostEqual(report.violation_rate, 3 / 4)
        self.assertTrue(any("Person" in v["message"] for v in report.violations))
        self.assertEqual(report.to_dict()["total_triples"], 4)

        ok = validate_triples([("Acme", "founded by", "Alice")], self.shapes, entity_types=types)
        self.assertTrue(ok.conforms)
        self.assertEqual(ok.violation_rate, 0.0)

    def test_terms_and_graph(self):
        from rdflib import Literal, URIRef

        from CREvaluator.semantic_reliability import to_term, triples_to_graph

        self.assertEqual(to_term("New York", "http://x.org/"), URIRef("http://x.org/New_York"))
        self.assertEqual(to_term("https://www.wikidata.org/entity/Q1", "http://x.org/"),
                         URIRef("https://www.wikidata.org/entity/Q1"))
        graph = triples_to_graph([("a", "age", "42")], literal_relations=["age"])
        self.assertIn(Literal("42"), set(graph.objects()))


if __name__ == "__main__":
    unittest.main()
