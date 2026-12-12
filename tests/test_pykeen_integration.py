import importlib.util
import unittest

HAS_PYKEEN = importlib.util.find_spec("pykeen") is not None and importlib.util.find_spec("torch") is not None

N = 12
NEXT = [(f"e{i}", "next", f"e{(i + 1) % N}") for i in range(N)]
SKIP = [(f"e{i}", "skip", f"e{(i + 2) % N}") for i in range(N)]
TRIPLES = NEXT + SKIP
SMALL = {"embedding_dim": 16}


def _predictor(model="TransE", triples=TRIPLES, inverse=False, model_kwargs=None, **kwargs):
    from CREvaluator.integrations.pykeen import PyKEENLinkPredictor

    return PyKEENLinkPredictor(
        model,
        triples,
        model_kwargs=model_kwargs or SMALL,
        lr=0.01,
        random_seed=0,
        device="cpu",
        create_inverse_triples=inverse,
        **kwargs,
    )


def _pykeen_report(predictor, triples):
    """PyKEEN's own filtered evaluation of ``triples``, as a CREvaluator report."""
    from pykeen.evaluation import RankBasedEvaluator

    from CREvaluator.integrations.pykeen import pykeen_results_to_report

    ids = predictor.encode(triples)
    result = RankBasedEvaluator(filtered=True).evaluate(
        model=predictor.model, mapped_triples=ids, batch_size=64, additional_filter_triples=[ids], use_tqdm=False
    )
    return pykeen_results_to_report(result)


@unittest.skipUnless(HAS_PYKEEN, "pykeen (and torch) is not installed")
class VocabularyTests(unittest.TestCase):
    def test_build_vocabulary_shares_one_id_space(self):
        from CREvaluator.integrations.pykeen import build_vocabulary

        task_a = [("a", "r1", "b")]
        task_b = [("b", "r2", "c"), ("a", "r1", "d")]
        entities, relations = build_vocabulary(task_a, task_b)
        self.assertEqual(entities, {"a": 0, "b": 1, "c": 2, "d": 3})
        self.assertEqual(relations, {"r1": 0, "r2": 1})

    def test_non_string_labels_are_converted(self):
        from CREvaluator.integrations.pykeen import build_vocabulary, to_labeled_triples

        self.assertEqual(to_labeled_triples([(1, 2, 3)]), [("1", "2", "3")])
        entities, relations = build_vocabulary([(1, 2, 3)])
        self.assertEqual(entities, {"1": 0, "3": 1})
        self.assertEqual(relations, {"2": 0})

    def test_triples_outside_the_vocabulary_are_rejected(self):
        from CREvaluator.integrations.pykeen import make_triples_factory

        with self.assertRaisesRegex(KeyError, "not in the vocabulary"):
            make_triples_factory([("a", "r", "zzz")], {"a": 0}, {"r": 0})

    def test_encode_rejects_unknown_labels(self):
        predictor = _predictor()
        with self.assertRaisesRegex(KeyError, "not in the vocabulary"):
            predictor.encode([("e0", "next", "unknown")])
        self.assertEqual(tuple(predictor.encode(TRIPLES).shape), (len(TRIPLES), 3))
        self.assertEqual(tuple(predictor.encode([]).shape), (0, 3))


@unittest.skipUnless(HAS_PYKEEN, "pykeen (and torch) is not installed")
class TrainingTests(unittest.TestCase):
    def test_loss_falls_and_model_ranks_well(self):
        predictor = _predictor("RotatE")
        losses = predictor.fit(epochs=20, batch_size=8)
        self.assertEqual(len(losses), 20)
        self.assertLess(losses[-1], losses[0])
        report = predictor.evaluate(TRIPLES, known_triples=TRIPLES, ks=(1, 3))
        # chance-level filtered MRR on 12 entities is about 0.26
        self.assertGreater(report["entity"]["filtered_mrr"], 0.6)
        self.assertEqual(set(report), {"head", "tail", "entity"})
        for key in ("mr", "mrr", "hits@1", "hits@3", "filtered_mr", "filtered_mrr", "filtered_hits@1"):
            self.assertIn(key, report["tail"])

    def test_relation_prediction_target(self):
        predictor = _predictor("RotatE")
        predictor.fit(epochs=20, batch_size=8)
        report = predictor.evaluate(TRIPLES, targets=("relation",), known_triples=TRIPLES)
        self.assertEqual(set(report), {"relation"})
        self.assertGreaterEqual(report["relation"]["mrr"], 0.5)

    def test_continual_training_keeps_weights_and_optimizer(self):
        predictor = _predictor("TransE")
        first = predictor.fit(NEXT, epochs=15, batch_size=8)
        # PyKEEN treats num_epochs as a running total when continuing; each call must still run `epochs` more
        second = predictor.fit(NEXT, epochs=3, batch_size=8)
        third = predictor.fit(SKIP, epochs=2, batch_size=8)
        self.assertEqual((len(first), len(second), len(third)), (15, 3, 2))
        # a re-initialized model would start at the loss of the very first epoch again
        self.assertLess(second[0], first[0])
        self.assertNotEqual(second, first[-3:])
        self.assertTrue(predictor._started)

    def test_default_fit_uses_construction_triples(self):
        predictor = _predictor("TransE", triples=NEXT)
        self.assertEqual(len(predictor.fit(epochs=2, batch_size=8)), 2)

    def test_many_model_families_train_and_evaluate(self):
        families = {
            "TransE": "translational", "TransH": "translational", "DistMult": "bilinear",
            "ComplEx": "bilinear", "RotatE": "rotational", "HolE": "circular correlation",
            "TuckER": "tensor factorization", "ConvE": "convolutional", "QuatE": "quaternion",
        }
        for name, family in families.items():
            with self.subTest(model=name, family=family):
                predictor = _predictor(name)
                losses = predictor.fit(epochs=15, batch_size=8)
                self.assertLess(losses[-1], losses[0])
                report = predictor.evaluate(TRIPLES, known_triples=TRIPLES, targets=("head", "tail", "relation"))
                self.assertEqual(set(report), {"head", "tail", "relation", "entity"})
                self.assertGreater(report["entity"]["filtered_mrr"], 0.0)

    def test_available_models_lists_pykeen_models(self):
        from CREvaluator.integrations.pykeen import available_models

        names = available_models()
        for expected in ("transe", "rotate", "distmult", "complex", "tucker", "conve", "rgcn", "compgcn"):
            self.assertIn(expected, names)
        self.assertEqual(names, sorted(names))

    def test_models_with_message_passing(self):
        cases = [
            ("RGCN", {"embedding_dim": 16, "num_layers": 1}, False),
            ("CompGCN", {"embedding_dim": 16, "encoder_kwargs": {"num_layers": 1}}, True),
        ]
        for name, kwargs, inverse in cases:
            with self.subTest(model=name):
                predictor = _predictor(name, inverse=inverse, model_kwargs=kwargs)
                losses = predictor.fit(epochs=15, batch_size=8)
                self.assertLess(losses[-1], losses[0])
                report = predictor.evaluate(TRIPLES, known_triples=TRIPLES)
                self.assertGreater(report["entity"]["filtered_mrr"], 0.0)


@unittest.skipUnless(HAS_PYKEEN, "pykeen (and torch) is not installed")
class AgreementWithPyKEENTests(unittest.TestCase):
    def test_filtered_metrics_match_pykeen_evaluator(self):
        for name in ("TransE", "RotatE"):
            with self.subTest(model=name):
                predictor = _predictor(name)
                predictor.fit(epochs=10, batch_size=8)
                ours = predictor.evaluate(TRIPLES, known_triples=TRIPLES, ks=(1, 3, 10))
                theirs = _pykeen_report(predictor, TRIPLES)
                for side in ("head", "tail", "entity"):
                    for key, expected in theirs[side].items():
                        self.assertAlmostEqual(ours[side][key], expected, places=5, msg=f"{name} {side} {key}")

    def test_inverse_relation_models_are_scored_with_the_right_relation(self):
        # With inverse triples PyKEEN stores relation r at id 2r; scoring raw ids would use the wrong
        # relation. Tail ranking is identical to PyKEEN's, which proves the ids are mapped.
        for name, kwargs in (("TransE", SMALL), ("CompGCN", {"embedding_dim": 16, "encoder_kwargs": {"num_layers": 1}})):
            with self.subTest(model=name):
                predictor = _predictor(name, inverse=True, model_kwargs=kwargs)
                predictor.fit(epochs=10, batch_size=8)
                ours = predictor.evaluate(TRIPLES, known_triples=TRIPLES, ks=(1, 3, 10))
                theirs = _pykeen_report(predictor, TRIPLES)
                for key, expected in theirs["tail"].items():
                    self.assertAlmostEqual(ours["tail"][key], expected, places=5, msg=f"{name} tail {key}")

    def test_results_to_report_maps_pykeen_metric_names(self):
        from CREvaluator.integrations.pykeen import pykeen_results_to_report

        class FakeResults:
            def get_metric(self, name):
                side, rank_type, metric = name.split(".")
                self.last = (side, rank_type)
                base = {"head": 10.0, "tail": 20.0, "both": 15.0}[side]
                return {"arithmetic_mean_rank": base, "inverse_harmonic_mean_rank": 1 / base}.get(metric, base / 100)

        report = pykeen_results_to_report(FakeResults(), ks=(1, 10))
        self.assertEqual(report["head"]["filtered_mr"], 10.0)
        self.assertAlmostEqual(report["tail"]["filtered_mrr"], 0.05)
        self.assertAlmostEqual(report["entity"]["filtered_hits@10"], 0.15)
        self.assertEqual(set(report["entity"]), {"filtered_mr", "filtered_mrr", "filtered_hits@1", "filtered_hits@10"})
        raw = pykeen_results_to_report(FakeResults(), ks=(3,), filtered=False)
        self.assertEqual(set(raw["head"]), {"mr", "mrr", "hits@3"})


@unittest.skipUnless(HAS_PYKEEN, "pykeen (and torch) is not installed")
class ContinualEvaluationTests(unittest.TestCase):
    def test_evaluate_tasks_fills_the_accuracy_matrix(self):
        from CREvaluator.integrations import ContinualEvaluator
        from CREvaluator.integrations.pykeen import build_vocabulary, evaluate_tasks

        tasks = [NEXT, SKIP]
        entity_to_id, relation_to_id = build_vocabulary(*tasks)
        predictor = _predictor("RotatE", triples=tasks[0], entity_to_id=entity_to_id, relation_to_id=relation_to_id)
        evaluator = ContinualEvaluator(number_of_tasks=2)
        for task, triples in enumerate(tasks):
            predictor.fit(triples, epochs=25, batch_size=8)
            scores = evaluate_tasks(
                predictor, tasks, evaluator=evaluator, checkpoint=task, known_triples=TRIPLES
            )
            self.assertEqual(len(scores), 2)
        matrix = evaluator.matrix
        self.assertEqual((len(matrix), len(matrix[0])), (2, 2))
        self.assertTrue(all(0.0 <= value <= 1.0 for row in matrix for value in row))
        # right after training on a task, that task is ranked clearly above chance (about 0.26)
        self.assertGreater(matrix[0][0], 0.5)
        self.assertGreater(matrix[1][1], 0.5)
        self.assertIn("backward_transfer", evaluator.summary())

    def test_evaluate_tasks_without_an_evaluator(self):
        from CREvaluator.integrations.pykeen import evaluate_tasks

        predictor = _predictor("TransE")
        predictor.fit(epochs=5, batch_size=8)
        scores = evaluate_tasks(predictor, [NEXT, SKIP], metric="filtered_hits@3", target="tail", known_triples=TRIPLES)
        self.assertEqual(len(scores), 2)
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))

    def test_evaluate_tasks_validates_arguments(self):
        from CREvaluator.integrations import ContinualEvaluator
        from CREvaluator.integrations.pykeen import evaluate_tasks

        predictor = _predictor("TransE")
        evaluator = ContinualEvaluator(number_of_tasks=2)
        with self.assertRaisesRegex(ValueError, "both evaluator and checkpoint"):
            evaluate_tasks(predictor, [NEXT, SKIP], evaluator=evaluator)
        with self.assertRaisesRegex(ValueError, "target must be one of"):
            evaluate_tasks(predictor, [NEXT, SKIP], target="nope")
        with self.assertRaisesRegex(KeyError, "not in report"):
            evaluate_tasks(predictor, [NEXT, SKIP], metric="filtered_hits@99")
        with self.assertRaisesRegex(ValueError, "one test set per task"):
            evaluate_tasks(predictor, [NEXT], evaluator=evaluator, checkpoint=0)


@unittest.skipUnless(HAS_PYKEEN, "pykeen (and torch) is not installed")
class PipelineInteropTests(unittest.TestCase):
    def test_wrapping_a_trained_model_does_not_reinitialize_it(self):
        import torch
        from pykeen.pipeline import pipeline
        from pykeen.triples import TriplesFactory

        import numpy as np

        factory = TriplesFactory.from_labeled_triples(np.array(TRIPLES, dtype=str))
        result = pipeline(
            training=factory,
            testing=factory,
            model="TransE",
            model_kwargs={"embedding_dim": 16},
            training_kwargs={"num_epochs": 10, "batch_size": 8, "use_tqdm": False},
            optimizer_kwargs={"lr": 0.01},
            random_seed=0,
            device="cpu",
            use_testing_data=True,
        )
        before = {name: tensor.detach().clone() for name, tensor in result.model.state_dict().items()}

        from CREvaluator.integrations.pykeen import PyKEENLinkPredictor

        predictor = PyKEENLinkPredictor.from_pipeline_result(result, device="cpu")
        self.assertIs(predictor.model, result.model)
        self.assertTrue(predictor._started)
        for name, tensor in predictor.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[name]), name)

        ours = predictor.evaluate(TRIPLES, known_triples=TRIPLES)
        theirs = _pykeen_report(predictor, TRIPLES)
        self.assertAlmostEqual(ours["entity"]["filtered_mrr"], theirs["entity"]["filtered_mrr"], places=5)
        # training continues from the pipeline's weights instead of restarting
        losses = predictor.fit(epochs=1, batch_size=8)
        self.assertEqual(len(losses), 1)
        after = predictor.evaluate(TRIPLES, known_triples=TRIPLES)["entity"]["filtered_mrr"]
        self.assertGreater(after, 0.35)  # a freshly initialized TransE ranks near chance (about 0.26)

    def test_a_stateless_optimizer_is_rejected_for_a_given_model(self):
        from pykeen.models import TransE

        from CREvaluator.integrations.pykeen import PyKEENLinkPredictor, make_triples_factory, build_vocabulary

        entity_to_id, relation_to_id = build_vocabulary(TRIPLES)
        factory = make_triples_factory(TRIPLES, entity_to_id, relation_to_id)
        model = TransE(triples_factory=factory, embedding_dim=8)
        with self.assertRaisesRegex(ValueError, "stateless optimizer"):
            PyKEENLinkPredictor(model, TRIPLES, optimizer="sgd", device="cpu")
        PyKEENLinkPredictor(model, TRIPLES, optimizer="adam", device="cpu")  # accepted


class ImportGuardTests(unittest.TestCase):
    @unittest.skipIf(HAS_PYKEEN, "pykeen is installed")
    def test_import_without_pykeen_explains_how_to_install(self):
        with self.assertRaisesRegex(ImportError, r"crevaluator\[kge\]"):
            import CREvaluator.integrations.pykeen  # noqa: F401


if __name__ == "__main__":
    unittest.main()
