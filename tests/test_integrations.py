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


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<eos>", "<unk>"] + [f"w{i}" for i in range(29)]
    vocab = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )


def tiny_gpt2():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=1, n_head=2,
                        pad_token_id=0, eos_token_id=1, bos_token_id=1)
    return GPT2LMHeadModel(config)


def tiny_t5():
    import torch
    from transformers import T5Config, T5ForConditionalGeneration

    torch.manual_seed(0)
    config = T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
                      decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
    return T5ForConditionalGeneration(config)


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class GenerativeModelTests(unittest.TestCase):
    def test_resolve_task_type(self):
        from transformers import BertConfig, BertForSequenceClassification

        from CREvaluator.integrations.huggingface import resolve_task_type

        bert = BertForSequenceClassification(BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                                                        num_attention_heads=2, intermediate_size=32))
        self.assertEqual(resolve_task_type(tiny_gpt2()), "causal_lm")
        self.assertEqual(resolve_task_type(tiny_t5()), "seq2seq")
        self.assertEqual(resolve_task_type(bert), "classification")
        self.assertEqual(resolve_task_type(bert, "seq2seq"), "seq2seq")
        with self.assertRaises(ValueError):
            resolve_task_type(bert, "bogus")

    def test_shifted_and_sequence_level_scores(self):
        import numpy as np
        from transformers import EvalPrediction

        from CREvaluator.integrations.huggingface import compute_metrics_fn

        # Row 1: logits at t predict label t+1 -> after shifting, both labelled tokens match.
        # Row 2: one of two labelled tokens wrong.
        predicted = np.array([[5, 6, 9], [7, 8, 9]])
        labels = np.array([[-100, 5, 6], [-100, 7, 4]])
        causal = compute_metrics_fn(task_type="causal_lm")(EvalPrediction(predictions=predicted, label_ids=labels))
        self.assertAlmostEqual(causal["token_accuracy"], 3 / 4)
        self.assertAlmostEqual(causal["sequence_accuracy"], 1 / 2)
        seq2seq = compute_metrics_fn(task_type="seq2seq")(EvalPrediction(predictions=predicted, label_ids=labels))
        self.assertAlmostEqual(seq2seq["token_accuracy"], 0.0)
        with self.assertRaises(ValueError):
            compute_metrics_fn(task_type="auto")

    def test_trainer_accuracy_for_causal_lm_matches_manual_shift(self):
        import torch
        from transformers import Trainer, TrainingArguments

        from CREvaluator.integrations.huggingface import evaluate_tasks, trainer_accuracy
        from CREvaluator.integrations.pytorch import accuracy

        model = tiny_gpt2()
        generator = torch.Generator().manual_seed(1)
        ids = torch.randint(3, 32, (8, 6), generator=generator)
        labels = ids.clone()
        labels[:, :2] = -100  # prompt tokens are not scored
        data = [{"input_ids": i, "attention_mask": torch.ones_like(i), "labels": l} for i, l in zip(ids, labels)]

        model.eval()  # reference without dropout, as the helpers evaluate in eval mode
        with torch.no_grad():
            predicted = model(input_ids=ids).logits.argmax(-1)[:, :-1]
        target = labels[:, 1:]
        keep = target != -100
        expected = float((predicted[keep] == target[keep]).float().mean())
        expected_sequences = float(((predicted == target) | ~keep).all(dim=1).float().mean())

        with tempfile.TemporaryDirectory() as folder:
            args = TrainingArguments(output_dir=folder, report_to=[], use_cpu=True, per_device_eval_batch_size=4)
            trainer = Trainer(model=model, args=args)
            self.assertAlmostEqual(trainer_accuracy(trainer, data), expected)
            self.assertAlmostEqual(trainer_accuracy(trainer, data, level="sequence"), expected_sequences)
            self.assertIsNone(trainer.preprocess_logits_for_metrics)
            evaluator = ContinualEvaluator(1)
            evaluate_tasks(trainer, [data], evaluator=evaluator, checkpoint=0)
            self.assertAlmostEqual(evaluator.matrix[0][0], expected)

        batches = [{key: torch.stack([row[key] for row in data[i:i + 4]]) for key in data[0]} for i in (0, 4)]
        self.assertAlmostEqual(accuracy(model, batches, shift_labels=True), expected)

    def test_trainer_accuracy_for_seq2seq(self):
        import torch
        from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

        from CREvaluator.integrations.huggingface import trainer_accuracy

        model = tiny_t5()
        generator = torch.Generator().manual_seed(2)
        data = [{"input_ids": torch.randint(2, 32, (5,), generator=generator),
                 "labels": torch.randint(2, 32, (3,), generator=generator)} for _ in range(6)]
        inputs = torch.stack([row["input_ids"] for row in data])
        labels = torch.stack([row["labels"] for row in data])
        model.eval()
        with torch.no_grad():
            expected = float((model(input_ids=inputs, labels=labels).logits.argmax(-1) == labels).float().mean())
        with tempfile.TemporaryDirectory() as folder:
            args = Seq2SeqTrainingArguments(output_dir=folder, report_to=[], use_cpu=True)
            trainer = Seq2SeqTrainer(model=model, args=args)
            self.assertAlmostEqual(trainer_accuracy(trainer, data), expected)

    def test_decoder_only_generation_left_pads_and_strips_prompt(self):
        from CREvaluator.integrations.huggingface import generate_predictions, generation_accuracy

        model, tokenizer = tiny_gpt2(), tiny_tokenizer()
        prompts = ["w1 w2 w3 w4 w5", "w6", "w7 w8", "w9 w10 w11"]
        batched = generate_predictions(model, tokenizer, prompts, batch_size=4, max_new_tokens=4)
        single = generate_predictions(model, tokenizer, prompts, batch_size=1, max_new_tokens=4)
        self.assertEqual(batched, single)
        self.assertEqual(len(batched), 4)
        self.assertEqual(tokenizer.padding_side, "right")
        for prompt, text in zip(prompts, batched):
            self.assertLessEqual(len(text.split()), 4)
            self.assertFalse(text.startswith(prompt))
        self.assertEqual(generation_accuracy(model, tokenizer, prompts, batched, max_new_tokens=4), 1.0)

    def test_seq2seq_generation_and_task_matrix(self):
        from CREvaluator.integrations.huggingface import evaluate_generation_tasks, generate_predictions

        model, tokenizer = tiny_t5(), tiny_tokenizer()
        model.train()
        prompts = ["w1 w2", "w3 w4 w5"]
        outputs = generate_predictions(model, tokenizer, prompts, max_new_tokens=3)
        self.assertTrue(model.training)
        evaluator = ContinualEvaluator(2)
        scores = evaluate_generation_tasks(
            model, tokenizer,
            [(prompts, outputs), (prompts, ["no match", "no match"])],
            evaluator=evaluator, checkpoint=0, max_new_tokens=3,
        )
        self.assertEqual(scores, [1.0, 0.0])
        custom = evaluate_generation_tasks(
            model, tokenizer, [(prompts, outputs)], max_new_tokens=3, score_fn=lambda p, r: 0.5,
        )
        self.assertEqual(custom, [0.5])


if __name__ == "__main__":
    unittest.main()
