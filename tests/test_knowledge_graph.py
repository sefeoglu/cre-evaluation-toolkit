import unittest

from CREvaluator.knowledge_graph import (
    entity_coverage,
    entity_learning_metrics,
    evaluate_link_prediction,
    split_by_entity_novelty,
)


class EntityLearningTests(unittest.TestCase):
    test = [("ann", "knows", "bob"), ("ann", "knows", "zed"), ("yan", "knows", "zed")]

    def test_split_and_metrics(self):
        groups = split_by_entity_novelty(self.test, seen_entities=["ann", "bob"])
        self.assertEqual(groups, {"seen": [0], "emerging": [1], "unseen": [2]})
        report = entity_learning_metrics(self.test, [1, 4, None], seen_entities=["ann", "bob"])
        self.assertEqual(report["seen"]["mrr"], 1.0)
        self.assertEqual(report["emerging"]["mrr"], 0.25)
        self.assertEqual(report["unseen"]["mrr"], 0.0)
        self.assertEqual(report["seen"]["count"], 1)
        self.assertIsNone(entity_learning_metrics(self.test[:1], [1], seen_entities=["ann", "bob"])["unseen"])
        with self.assertRaises(ValueError):
            entity_learning_metrics(self.test, [1], seen_entities=[])

    def test_with_link_prediction_ranks(self):
        entities = ["ann", "bob", "yan", "zed"]

        def score(triples):
            return [1.0 if t in self.test else 0.0 for t in triples]

        report = evaluate_link_prediction(self.test, score, entities=entities, targets=("tail",), return_ranks=True)
        self.assertEqual(len(report["tail"]["filtered_ranks"]), 3)
        split = entity_learning_metrics(self.test, report["tail"]["filtered_ranks"], seen_entities=["ann", "bob"])
        self.assertEqual(split["seen"]["mrr"], 1.0)

    def test_entity_coverage(self):
        result = entity_coverage([("Ann", "knows", "Bob"), ("Ann", "likes", "Cat")], [("ann", "knows", "bob"), ("bob", "x", "dan")])
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertAlmostEqual(result["recall"], 2 / 3)
        self.assertAlmostEqual(result["f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
