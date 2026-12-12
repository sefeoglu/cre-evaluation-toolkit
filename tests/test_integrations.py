import importlib.util
import tempfile
import unittest
from pathlib import Path

from CREvaluator.integrations import ContinualEvaluator

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = HAS_TORCH and importlib.util.find_spec("transformers") is not None


class ContinualEvaluatorTests(unittest.TestCase):
    def build(self):
        evaluator = ContinualEvaluator(3, baseline_accuracies=[0.1, 0.2, 0.3])
        matrix = [
            [0.80, 0.35, 0.25],
            [0.68, 0.75, 0.40],
            [0.61, 0.70, 0.82],
        ]
        for checkpoint, row in enumerate(matrix):
            evaluator.evaluate(checkpoint, lambda task, row=row: row[task])
        return evaluator, matrix

    def test_matches_direct_metrics(self):
        from CREvaluator.metrics import ContinualLearningMetrics

        evaluator, matrix = self.build()
        expected = ContinualLearningMetrics(matrix, baseline_accuracies=[0.1, 0.2, 0.3]).summary()
        self.assertEqual(evaluator.matrix, matrix)
        self.assertEqual(evaluator.summary(), expected)
        self.assertEqual(evaluator.completed_checkpoints(), 3)

    def test_partial_rows_and_validation(self):
        evaluator = ContinualEvaluator(2)
        evaluator.evaluate(0, lambda task: 0.9, tasks=[0])
        self.assertEqual(evaluator.matrix, [[0.9, None], [None, None]])
        self.assertEqual(evaluator.completed_checkpoints(), 1)
        with self.assertRaises(ValueError):
            evaluator.record(1, 0, 1.5)
        with self.assertRaises(IndexError):
            evaluator.record(2, 0, 0.5)
        with self.assertRaises(ValueError):
            evaluator.record_checkpoint(1, [0.5])

    def test_json_round_trip(self):
        evaluator, _ = self.build()
        with tempfile.TemporaryDirectory() as folder:
            path = evaluator.save_json(Path(folder) / "run" / "matrix.json")
            loaded = ContinualEvaluator.load_json(path)
        self.assertEqual(loaded.to_dict(), evaluator.to_dict())


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class PyTorchIntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch

        class FixedModel(torch.nn.Module):
            """Predicts class 1 when the first feature is positive."""

            def forward(self, inputs):
                return torch.stack([-inputs[:, 0], inputs[:, 0]], dim=-1)

        self.torch = torch
        self.model = FixedModel()

    def loader(self, features, labels):
        from torch.utils.data import DataLoader, TensorDataset

        dataset = TensorDataset(
            self.torch.tensor(features, dtype=self.torch.float32),
            self.torch.tensor(labels),
        )
        return DataLoader(dataset, batch_size=2)

    def test_accuracy_with_tuple_batches(self):
        from CREvaluator.integrations.pytorch import accuracy

        loader = self.loader([[1.0], [-1.0], [2.0], [-3.0]], [1, 0, 0, 0])
        self.assertAlmostEqual(accuracy(self.model, loader), 0.75)
        self.assertTrue(self.model.training)

    def test_accuracy_with_dict_batches_and_ignore_index(self):
        from CREvaluator.integrations.pytorch import accuracy

        class DictModel(self.torch.nn.Module):
            def forward(self, input_ids):
                return {"logits": self.torch.stack([-input_ids, input_ids], dim=-1)}

        DictModel.torch = self.torch
        batches = [
            {"input_ids": self.torch.tensor([1.0, -1.0]), "labels": self.torch.tensor([1, -100])},
            {"input_ids": self.torch.tensor([2.0]), "labels": self.torch.tensor([0])},
        ]
        self.assertAlmostEqual(accuracy(DictModel(), batches), 0.5)

    def test_evaluate_tasks_records_rows(self):
        from CREvaluator.integrations.pytorch import evaluate_tasks

        loaders = [self.loader([[1.0], [2.0]], [1, 1]), self.loader([[1.0], [2.0]], [0, 1])]
        evaluator = ContinualEvaluator(2)
        scores = evaluate_tasks(self.model, loaders, evaluator=evaluator, checkpoint=0)
        self.assertEqual(scores, [1.0, 0.5])
        self.assertEqual(evaluator.matrix[0], [1.0, 0.5])
        with self.assertRaises(ValueError):
            evaluate_tasks(self.model, loaders, evaluator=evaluator)


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class HuggingFaceIntegrationTests(unittest.TestCase):
    def test_compute_metrics_fn(self):
        import numpy as np
        from transformers import EvalPrediction

        from CREvaluator.integrations.huggingface import compute_metrics_fn

        logits = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
        labels = np.array([1, 0, 0, -100])
        result = compute_metrics_fn()(EvalPrediction(predictions=logits, label_ids=labels))
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertEqual(set(result), {"accuracy", "precision", "recall"})

    def test_evaluate_tasks_with_trainer(self):
        import torch
        from transformers import Trainer, TrainingArguments

        from CREvaluator.integrations.huggingface import evaluate_tasks

        class TinyClassifier(torch.nn.Module):
            def forward(self, features, labels=None):
                logits = torch.stack([-features[:, 0], features[:, 0]], dim=-1)
                loss = None if labels is None else torch.nn.functional.cross_entropy(logits, labels)
                return {"loss": loss, "logits": logits}

        def dataset(values, labels):
            return [
                {"features": torch.tensor([value]), "labels": torch.tensor(label)}
                for value, label in zip(values, labels)
            ]

        with tempfile.TemporaryDirectory() as folder:
            args = TrainingArguments(output_dir=folder, report_to=[], use_cpu=True)
            trainer = Trainer(model=TinyClassifier(), args=args)
            evaluator = ContinualEvaluator(2)
            scores = evaluate_tasks(
                trainer,
                [dataset([1.0, -1.0], [1, 0]), dataset([1.0, 1.0], [0, 1])],
                evaluator=evaluator,
                checkpoint=1,
            )
        self.assertEqual(scores, [1.0, 0.5])
        self.assertEqual(evaluator.matrix[1], [1.0, 0.5])


if __name__ == "__main__":
    unittest.main()
