import importlib.util
import tempfile
import unittest
from types import SimpleNamespace

HAS_DEPS = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def make_classifier():
    import torch

    class TinyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.body = torch.nn.Linear(4, 8)
            self.head = torch.nn.Linear(8, 2)

        def forward(self, features, labels=None, note=None):
            logits = self.head(torch.relu(self.body(features)))
            loss = None if labels is None else torch.nn.functional.cross_entropy(logits, labels)
            return {"loss": loss, "logits": logits}

    return TinyClassifier()


def make_task(seed, flip=False, size=64):
    import torch

    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(size, 4, generator=generator)
    labels = (features[:, 0] > 0).long()
    if flip:
        labels = 1 - labels
    return [{"features": f, "labels": y} for f, y in zip(features, labels)]


def loader(dataset, batch_size=16):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size)


def training_args(folder, **overrides):
    from transformers import TrainingArguments

    options = dict(
        output_dir=folder,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=5e-2,
        save_strategy="no",
        logging_strategy="no",
        report_to=[],
        use_cpu=True,
        disable_tqdm=True,
        seed=0,
    )
    options.update(overrides)
    return TrainingArguments(**options)


def distance(model, anchor):
    return sum(float((p.detach() - anchor[n]).pow(2).sum()) for n, p in model.named_parameters() if n in anchor)


@unittest.skipUnless(HAS_DEPS, "torch and transformers are not installed")
class ImportanceEstimationTests(unittest.TestCase):
    def test_fisher_respects_frozen_params_and_restores_state(self):
        from CREvaluator.cl_regularizers import compute_fisher

        model = make_classifier()
        model.body.weight.requires_grad_(False)
        model.train()
        fisher = compute_fisher(model, loader(make_task(0)))

        self.assertNotIn("body.weight", fisher)
        self.assertIn("head.weight", fisher)
        self.assertFalse(model.body.weight.requires_grad)
        self.assertTrue(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(bool((value >= 0).all()) for value in fisher.values()))
        self.assertGreater(float(fisher["head.weight"].sum()), 0)

    def test_fisher_requires_labels(self):
        from CREvaluator.cl_regularizers import compute_fisher

        unlabeled = [{"features": item["features"]} for item in make_task(0)]
        with self.assertRaisesRegex(ValueError, "labels"):
            compute_fisher(make_classifier(), loader(unlabeled))

    def test_mas_works_without_labels_and_ignores_non_tensor_fields(self):
        from CREvaluator.cl_regularizers import compute_mas_importance

        batches = [{"features": item["features"], "note": "x"} for item in make_task(0)]
        importance = compute_mas_importance(make_classifier(), loader(batches), device="cpu", max_batches=2)
        self.assertGreater(float(importance["body.weight"].sum()), 0)

    def test_accumulate_importance(self):
        import torch

        from CREvaluator.cl_regularizers import accumulate_importance

        first = {"w": torch.ones(2)}
        merged = accumulate_importance(first, {"w": torch.full((2,), 2.0)}, decay=0.5)
        self.assertEqual(merged["w"].tolist(), [2.5, 2.5])
        self.assertEqual(first["w"].tolist(), [1.0, 1.0])
        self.assertEqual(accumulate_importance(None, first)["w"].tolist(), [1.0, 1.0])


@unittest.skipUnless(HAS_DEPS, "torch and transformers are not installed")
class RegularizedTrainerTests(unittest.TestCase):
    def run_two_tasks(self, trainer_cls, strength_kwarg, strength):
        with tempfile.TemporaryDirectory() as folder:
            trainer = trainer_cls(
                model=make_classifier(),
                args=training_args(folder),
                train_dataset=make_task(0),
                **{strength_kwarg: strength},
            )
            trainer.train()
            trainer.consolidate()
            anchor = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
            trainer.train_dataset = make_task(1, flip=True)
            trainer.train()
            return trainer, distance(trainer.model, anchor)

    def assert_regularizes(self, trainer_cls, strength_kwarg, strong):
        _, free = self.run_two_tasks(trainer_cls, strength_kwarg, 0.0)
        trainer, held = self.run_two_tasks(trainer_cls, strength_kwarg, strong)
        self.assertLess(held, 0.5 * free)
        return trainer

    def test_ewc_limits_drift(self):
        from CREvaluator.cl_regularizers import EWCTrainer

        trainer = self.assert_regularizes(EWCTrainer, "ewc_lambda", 1000.0)
        self.assertIsNotNone(trainer.fisher)

    def test_mas_limits_drift(self):
        from CREvaluator.cl_regularizers import MASTrainer

        self.assert_regularizes(MASTrainer, "mas_lambda", 100.0)

    def test_si_limits_drift_and_tracks_path_integral(self):
        from CREvaluator.cl_regularizers import SITrainer

        trainer = self.assert_regularizes(SITrainer, "si_lambda", 1000.0)
        self.assertEqual(trainer.consolidated_tasks, 1)
        self.assertTrue(any(float(w.abs().sum()) > 0 for w in trainer.w.values()))
        self.assertTrue(all(bool((omega >= 0).all()) for omega in trainer.omega.values()))
        self.assertGreater(sum(float(omega.sum()) for omega in trainer.omega.values()), 0)

    def test_penalty_excluded_from_eval_loss(self):
        from CREvaluator.cl_regularizers import EWCTrainer, compute_fisher, snapshot_params

        model = make_classifier()
        fisher = compute_fisher(model, loader(make_task(0)))
        anchor = {n: p + 1.0 for n, p in snapshot_params(model).items()}  # large penalty
        with tempfile.TemporaryDirectory() as folder:
            trainer = EWCTrainer(model=model, args=training_args(folder), fisher=fisher, old_params=anchor, ewc_lambda=10.0)
            batch = trainer._prepare_inputs(loader(make_task(0)).__iter__().__next__())
            penalty = float(trainer.regularization_loss(model).detach())
            model.eval()
            eval_loss = float(trainer.compute_loss(model, batch).detach())
            model.train()
            train_loss = float(trainer.compute_loss(model, batch).detach())
        self.assertGreater(penalty, 0)
        self.assertAlmostEqual(train_loss - eval_loss, 10.0 * penalty, places=4)

    def test_penalty_scale_with_gradient_accumulation(self):
        from CREvaluator.cl_regularizers._trainers import penalty_scale

        args = SimpleNamespace(gradient_accumulation_steps=4)
        scaled = SimpleNamespace(loss_is_scaled_for_ga=True, current_gradient_accumulation_steps=4, args=args)
        unscaled = SimpleNamespace(loss_is_scaled_for_ga=False, args=args)
        legacy = SimpleNamespace(model_accepts_loss_kwargs=True, compute_loss_func=None, args=args)
        self.assertEqual(penalty_scale(scaled, {}), 0.25)
        self.assertEqual(penalty_scale(unscaled, {}), 1.0)
        self.assertEqual(penalty_scale(legacy, {"num_items_in_batch": 10}), 0.25)
        self.assertEqual(penalty_scale(legacy, {}), 1.0)

    def test_seq2seq_trainers_with_t5(self):
        import torch
        from transformers import Seq2SeqTrainingArguments, T5Config, T5ForConditionalGeneration

        from CREvaluator.cl_regularizers import EWCSeq2SeqTrainer, MASSeq2SeqTrainer, SISeq2SeqTrainer

        config = T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
                          decoder_start_token_id=0, pad_token_id=0)
        generator = torch.Generator().manual_seed(0)
        data = [
            {"input_ids": torch.randint(1, 32, (5,), generator=generator),
             "labels": torch.randint(1, 32, (3,), generator=generator)}
            for _ in range(16)
        ]
        for trainer_cls, kwargs in [
            (EWCSeq2SeqTrainer, {"ewc_lambda": 1.0}),
            (MASSeq2SeqTrainer, {"mas_lambda": 1.0}),
            (SISeq2SeqTrainer, {"si_lambda": 1.0}),
        ]:
            with self.subTest(trainer=trainer_cls.__name__), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(0)
                args = Seq2SeqTrainingArguments(
                    output_dir=folder, num_train_epochs=1, per_device_train_batch_size=8,
                    gradient_accumulation_steps=2, save_strategy="no", logging_strategy="no",
                    report_to=[], use_cpu=True, disable_tqdm=True,
                )
                trainer = trainer_cls(model=T5ForConditionalGeneration(config), args=args, train_dataset=data, **kwargs)
                trainer.train()
                trainer.consolidate()
                result = trainer.train()
                self.assertTrue(torch.isfinite(torch.tensor(result.training_loss)))


@unittest.skipUnless(HAS_DEPS, "torch and transformers are not installed")
class DecoderOnlyTests(unittest.TestCase):
    def gpt2(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        torch.manual_seed(0)
        config = GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=2, pad_token_id=0,
                            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
        return GPT2LMHeadModel(config)

    def data(self, seed, size=16, length=6):
        import torch

        generator = torch.Generator().manual_seed(seed)
        ids = torch.randint(2, 32, (size, length), generator=generator)
        labels = ids.clone()
        labels[:, :2] = -100
        return [{"input_ids": i, "attention_mask": torch.ones_like(i), "labels": l} for i, l in zip(ids, labels)]

    def test_mas_ignores_right_padding_for_causal_lm(self):
        import torch

        from CREvaluator.cl_regularizers import compute_mas_importance

        model = self.gpt2()
        batch = {key: torch.stack([row[key] for row in self.data(0, size=4)]) for key in ("input_ids", "attention_mask")}
        padded = {
            "input_ids": torch.cat([batch["input_ids"], torch.zeros(4, 3, dtype=torch.long)], dim=1),
            "attention_mask": torch.cat([batch["attention_mask"], torch.zeros(4, 3, dtype=torch.long)], dim=1),
        }
        plain = compute_mas_importance(model, [batch])
        masked = compute_mas_importance(model, [padded])
        for name in plain:
            torch.testing.assert_close(plain[name], masked[name], rtol=1e-4, atol=1e-6)

    def test_all_regularizers_train_causal_lm(self):
        import torch

        from CREvaluator.cl_regularizers import EWCTrainer, MASTrainer, SITrainer

        for trainer_cls, kwargs in [
            (EWCTrainer, {"ewc_lambda": 1.0}),
            (MASTrainer, {"mas_lambda": 1.0}),
            (SITrainer, {"si_lambda": 1.0}),
        ]:
            with self.subTest(trainer=trainer_cls.__name__), tempfile.TemporaryDirectory() as folder:
                args = training_args(folder, num_train_epochs=1, per_device_train_batch_size=8,
                                     gradient_accumulation_steps=2, learning_rate=1e-2)
                trainer = trainer_cls(model=self.gpt2(), args=args, train_dataset=self.data(0), **kwargs)
                trainer.train()
                trainer.consolidate()
                trainer.train_dataset = self.data(1)
                result = trainer.train()
                self.assertTrue(torch.isfinite(torch.tensor(result.training_loss)))
                penalty = trainer.regularization_loss(trainer.model)
                self.assertGreater(float(penalty.detach()), 0)


if __name__ == "__main__":
    unittest.main()
