import unittest

from CREvaluator.metrics.link_prediction import (
    evaluate_link_prediction,
    evaluate_ranked_predictions,
    hits_at_k,
    mean_rank,
    mean_reciprocal_rank,
    rank_from_predictions,
    rank_of_target,
    ranking_metrics,
)


class BasicMetricTests(unittest.TestCase):
    def test_mr_mrr_hits(self):
        ranks = [1, 2, 4, 20]
        self.assertAlmostEqual(mean_rank(ranks), 6.75)
        self.assertAlmostEqual(mean_reciprocal_rank(ranks), (1 + 0.5 + 0.25 + 0.05) / 4)
        self.assertAlmostEqual(hits_at_k(ranks, 1), 0.25)
        self.assertAlmostEqual(hits_at_k(ranks, 3), 0.5)
        self.assertAlmostEqual(hits_at_k(ranks, 10), 0.75)
        report = ranking_metrics(ranks)
        self.assertEqual(set(report), {"mr", "mrr", "hits@1", "hits@3", "hits@10"})

    def test_missing_ranks(self):
        ranks = [1, None]
        self.assertAlmostEqual(mean_reciprocal_rank(ranks), 0.5)
        self.assertAlmostEqual(hits_at_k(ranks, 10), 0.5)
        self.assertIsNone(ranking_metrics(ranks)["mr"])
        with self.assertRaises(ValueError):
            mean_rank(ranks)

    def test_validation(self):
        for bad in ([], [0], [float("nan")]):
            with self.assertRaises(ValueError):
                mean_reciprocal_rank(bad)
        with self.assertRaises(ValueError):
            hits_at_k([1], 0)


class RankingTests(unittest.TestCase):
    def test_rank_of_target_ties_and_filtering(self):
        scores = [0.9, 0.5, 0.5, 0.5, 0.1]  # target is index 1, tied with 2 and 3
        self.assertEqual(rank_of_target(scores, 1, tie_breaking="optimistic"), 2)
        self.assertEqual(rank_of_target(scores, 1, tie_breaking="pessimistic"), 4)
        self.assertEqual(rank_of_target(scores, 1), 3)
        # filtering removes the better-scored candidate 0 and the tie at 2
        self.assertEqual(rank_of_target(scores, 1, filter_indices=[0, 2, 1]), 1.5)
        self.assertEqual(rank_of_target([3.0, 1.0, 2.0], 1, higher_is_better=False), 1)
        with self.assertRaises(ValueError):
            rank_of_target(scores, 1, tie_breaking="bogus")
        with self.assertRaises(IndexError):
            rank_of_target(scores, 9)

    def test_rank_from_predictions(self):
        predictions = ["paris", "lyon", "paris", "nice", "rome"]
        self.assertEqual(rank_from_predictions(predictions, "nice"), 3)  # duplicate "paris" ignored
        self.assertEqual(rank_from_predictions(predictions, "nice", known_true=["paris", "nice"]), 2)
        self.assertIsNone(rank_from_predictions(predictions, "berlin"))
        self.assertEqual(rank_from_predictions(predictions, "berlin", num_candidates=100), 100)


class LinkPredictionTests(unittest.TestCase):
    """Toy KG: score = 1 for triples in a lookup table, else 0, plus a small id-based offset."""

    entities = ["alice", "bob", "carol", "dave"]
    relations = ["knows", "likes"]
    train = [("alice", "knows", "bob"), ("alice", "knows", "carol"), ("bob", "likes", "carol")]
    test = [("alice", "knows", "dave")]

    def score_fn(self, triples):
        preferred = {("alice", "knows", "bob"): 3.0, ("alice", "knows", "carol"): 2.0, ("alice", "knows", "dave"): 1.0,
                     ("carol", "knows", "dave"): 0.5, ("alice", "likes", "dave"): 0.2}
        return [preferred.get(triple, 0.0) for triple in triples]

    def test_head_tail_relation_raw_and_filtered(self):
        report = evaluate_link_prediction(
            self.test, self.score_fn, entities=self.entities, relations=self.relations,
            known_triples=self.train + self.test, targets=("head", "tail", "relation"),
        )
        # Tail (alice, knows, ?): bob 3 > carol 2 > dave 1 -> raw rank 3; bob, carol are known true -> filtered 1.
        self.assertEqual(report["tail"]["mr"], 3)
        self.assertEqual(report["tail"]["filtered_mr"], 1)
        self.assertAlmostEqual(report["tail"]["mrr"], 1 / 3)
        self.assertEqual(report["tail"]["filtered_mrr"], 1.0)
        self.assertEqual(report["tail"]["hits@1"], 0.0)
        self.assertEqual(report["tail"]["filtered_hits@1"], 1.0)
        # Head (?, knows, dave): alice 1 > carol 0.5 > others 0 -> rank 1 raw and filtered.
        self.assertEqual(report["head"]["mr"], 1)
        # Relation (alice, ?, dave): knows 1 > likes 0.2 -> rank 1.
        self.assertEqual(report["relation"]["filtered_mrr"], 1.0)
        # Entity = head + tail combined.
        self.assertEqual(report["entity"]["count"], 2)
        self.assertAlmostEqual(report["entity"]["mrr"], (1 + 1 / 3) / 2)
        self.assertAlmostEqual(report["entity"]["filtered_mrr"], 1.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            evaluate_link_prediction(self.test, self.score_fn, entities=self.entities, targets=("relation",))
        with self.assertRaises(ValueError):
            evaluate_link_prediction(self.test, self.score_fn, entities=["alice", "bob"])  # dave missing
        with self.assertRaises(ValueError):
            evaluate_link_prediction(self.test, lambda ts: [0.0], entities=self.entities)
        with self.assertRaises(ValueError):
            evaluate_link_prediction(self.test, self.score_fn, entities=self.entities, targets=("subject",))

    def test_ranked_predictions_for_generative_models(self):
        predictions = [["bob", "carol", "dave"], ["eve"]]
        test = [("alice", "knows", "dave"), ("bob", "likes", "carol")]
        report = evaluate_ranked_predictions(test, predictions, target="tail", known_triples=self.train + test)
        tail = report["tail"]
        self.assertAlmostEqual(tail["mrr"], (1 / 3 + 0) / 2)
        self.assertAlmostEqual(tail["filtered_mrr"], (1 + 0) / 2)
        self.assertIsNone(tail["mr"])
        with_worst = evaluate_ranked_predictions(test, predictions, known_triples=self.train + test, num_candidates=4)
        self.assertEqual(with_worst["tail"]["mr"], (3 + 4) / 2)


if __name__ == "__main__":
    unittest.main()
