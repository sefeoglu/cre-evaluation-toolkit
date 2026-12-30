import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from CREvaluator.memory_replay import (
    INSTRUCTION_TEMPLATE,
    EpisodicMemory,
    generation_prompts,
    kmeans_select,
    mix_with_memory,
    postprocess_answer,
    read_json,
    relation_metrics,
    select_memory,
    write_json,
)

HAS_DEPS = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
ROOT = Path(__file__).resolve().parents[1]
WORDS = ["<pad>", "<eos>", "<unk>"] + [f"w{i}" for i in range(29)]


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.WordPiece(prefix="##")  # joins tokens with spaces
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def tiny_gpt2():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=64, n_embd=16, n_layer=1, n_head=2,
                                      pad_token_id=0, eos_token_id=1, bos_token_id=1))


def tiny_t5():
    import torch
    from transformers import T5Config, T5ForConditionalGeneration

    torch.manual_seed(0)
    return T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1,
                                               num_heads=2, decoder_start_token_id=0, pad_token_id=0,
                                               eos_token_id=1))


class SelectionTests(unittest.TestCase):
    def test_kmeans_select_picks_one_per_cluster(self):
        rng = np.random.default_rng(0)
        centers = np.array([[0, 0], [10, 10], [-10, 10]])
        points = np.vstack([center + rng.normal(scale=0.1, size=(5, 2)) for center in centers])
        chosen = kmeans_select(points, 3)
        self.assertEqual(len(set(chosen)), 3)
        self.assertEqual(sorted(index // 5 for index in chosen), [0, 1, 2])
        self.assertEqual(kmeans_select(points[:2], 5), [0, 1])
        self.assertEqual(kmeans_select(np.zeros((0, 2)), 3), [])
        self.assertEqual(len(set(kmeans_select(np.zeros((6, 2)), 3))), 3)  # duplicates still unique

    def test_select_memory_per_label(self):
        examples = [{"prompt": f"p{i}", "relation": "a" if i < 6 else "b"} for i in range(9)]
        embeddings = np.arange(18, dtype=float).reshape(9, 2)
        chosen = select_memory(examples, 2, embeddings=embeddings, labels=["a", "b", "missing"])
        self.assertEqual([e["relation"] for e in chosen].count("a"), 2)
        self.assertEqual([e["relation"] for e in chosen].count("b"), 2)
        only_b = select_memory(examples, 5, labels=["b"], strategy="random")
        self.assertEqual(len(only_b), 3)
        self.assertTrue(all(e["relation"] == "b" for e in only_b))
        with self.assertRaises(ValueError):
            select_memory(examples, 2)  # kmeans without embeddings

    def test_episodic_memory_and_mixing(self):
        memory = EpisodicMemory()
        memory.add("task1", [{"prompt": "a", "relation": "x"}])
        memory.add("task2", [{"prompt": "b", "relation": "y"}, {"prompt": "c", "relation": "y"}])
        self.assertEqual(len(memory), 3)
        self.assertEqual(len(memory.samples(["task2"])), 2)
        with tempfile.TemporaryDirectory() as folder:
            restored = EpisodicMemory.load_json(memory.save_json(Path(folder) / "m" / "memory.json"))
        self.assertEqual(restored.samples(), memory.samples())
        mixed = mix_with_memory([{"prompt": "new", "relation": "z"}], memory.samples(), seed=1)
        self.assertEqual(len(mixed), 4)


class MetricsAndPromptTests(unittest.TestCase):
    def test_postprocess_answer(self):
        self.assertEqual(postprocess_answer("[INST] q [/INST] ### Answer: founded by \n extra"), "founded by")
        self.assertEqual(postprocess_answer("  member of  "), "member of")
        self.assertEqual(postprocess_answer(""), "")

    def test_relation_metrics(self):
        result = relation_metrics(
            ["### Answer: Founded By", "member of", "nonsense"],
            ["founded by", "located in", "member of"],
            labels=["founded by", "located in", "member of"],
        )
        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["recall"], 1 / 3)
        self.assertAlmostEqual(result["precision"], 1 / 2)  # "nonsense" is outside the label set

    def test_generation_prompts_template(self):
        prompts, refs = generation_prompts([{"prompt": "q", "relation": "r"}], template=INSTRUCTION_TEMPLATE)
        self.assertEqual(prompts, ["[INST] q [/INST] ### Answer:"])
        self.assertEqual(refs, ["r"])


@unittest.skipUnless(HAS_DEPS, "torch and transformers are not installed")
class TokenizationTests(unittest.TestCase):
    def test_causal_lm_masks_prompt_exactly(self):
        from CREvaluator.memory_replay import tokenize_causal_lm

        tokenizer = tiny_tokenizer()
        [feature] = tokenize_causal_lm([{"prompt": "w1 w2 w3", "relation": "w9 w10"}], tokenizer, template=None)
        ids = [tokenizer.convert_tokens_to_ids(t) for t in ["w1", "w2", "w3", "w9", "w10"]] + [tokenizer.eos_token_id]
        self.assertEqual(feature["input_ids"], ids)
        self.assertEqual(feature["labels"], [-100, -100, -100] + ids[3:])

        [short] = tokenize_causal_lm([{"prompt": "w1 w2 w3", "relation": "w9"}], tokenizer, template=None, max_length=3)
        self.assertEqual(short["labels"], [-100] + ids[3:4] + [tokenizer.eos_token_id])
        self.assertEqual(short["input_ids"][0], ids[2])  # prompt truncated from the left

    def test_seq2seq_tokenization(self):
        from CREvaluator.memory_replay import tokenize_seq2seq

        [feature] = tokenize_seq2seq([{"prompt": "w1 w2", "relation": "w9"}], tiny_tokenizer())
        self.assertEqual(len(feature["input_ids"]), 2)
        self.assertEqual(len(feature["labels"]), 1)


@unittest.skipUnless(HAS_DEPS, "torch and transformers are not installed")
class EmbeddingTests(unittest.TestCase):
    def test_embeddings_independent_of_batching(self):
        from CREvaluator.memory_replay import embed_texts

        texts = ["w1 w2 w3 w4 w5", "w6", "w7 w8"]
        for model in (tiny_gpt2(), tiny_t5()):
            with self.subTest(model=type(model).__name__):
                tokenizer = tiny_tokenizer()
                tokenizer.padding_side = "left"
                model.train()
                batched = embed_texts(model, tokenizer, texts, batch_size=3)
                single = embed_texts(model, tokenizer, texts, batch_size=1)
                np.testing.assert_allclose(batched, single, rtol=1e-4, atol=1e-5)
                self.assertEqual(batched.shape, (3, 16))
                self.assertTrue(model.training)
                self.assertEqual(tokenizer.padding_side, "left")

    def test_select_samples(self):
        from CREvaluator.memory_replay import select_samples

        examples = [{"prompt": f"w{i} w{i + 1}", "relation": "w20" if i % 2 else "w21"} for i in range(3, 13)]
        chosen = select_samples(tiny_gpt2(), tiny_tokenizer(), examples, 2, labels=["w20", "w21"])
        self.assertEqual(len(chosen), 4)
        self.assertEqual(select_samples(tiny_gpt2(), tiny_tokenizer(), examples, 0), [])


@unittest.skipUnless(HAS_DEPS, "torch and transformers are not installed")
class ExampleScriptTests(unittest.TestCase):
    def make_data(self, root, num_tasks=2):
        for task in range(1, num_tasks + 1):
            relations = [f"w{18 + 2 * task}", f"w{19 + 2 * task}"]
            examples = [
                {"prompt": f"w{3 + (i % 10)} w{4 + task}", "relation": relations[i % 2]} for i in range(12)
            ]
            write_json(examples, root / f"train/run_1/task{task}/train_1.json")
            write_json(examples[:4], root / f"test/run_1/task{task}/test_1.json")
            write_json(relations, root / f"relations/run_1/task{task}.json")

    def load_script(self):
        spec = importlib.util.spec_from_file_location("memory_replay_cre", ROOT / "examples" / "memory_replay_cre.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        return script

    def test_baselines(self):
        script = self.load_script()
        # method -> training examples per checkpoint
        for method, sizes in [("seqrun", [12, 12]), ("joint", [12, 24])]:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                tiny_gpt2().save_pretrained(root / "model")
                tiny_tokenizer().save_pretrained(root / "model")
                self.make_data(root)
                [evaluator] = script.main([
                    "--model-id", str(root / "model"), "--data-root", str(root), "--test-root", str(root / "test"),
                    "--output-dir", str(root / "out"), "--num-tasks", "2", "--method", method,
                    "--epochs", "1", "--batch-size", "4", "--max-new-tokens", "3",
                    "--max-source-length", "16", "--max-target-length", "4",
                ])
                self.assertEqual(evaluator.completed_checkpoints(), 2)
                out = root / "out" / "run_1"
                log = read_json(out / "log.json")
                self.assertEqual([entry["train_examples"] for entry in log], sizes)
                self.assertEqual([entry["replayed_examples"] for entry in log], [0, 0])
                self.assertFalse((out / "memory.json").exists())

    def test_default_output_dir_per_method(self):
        script = self.load_script()
        required = ["--model-id", "m", "--data-root", "d", "--test-root", "t"]
        for method, folder in [("replay", "memory_replay"), ("seqrun", "seqrun"), ("joint", "joint")]:
            args = script.parse_args(required + ["--method", method])
            self.assertEqual(args.output_dir, f"results/{folder}")

    def test_runs_end_to_end_for_both_model_types(self):
        script = self.load_script()

        for name, factory, mode in [("gpt2", tiny_gpt2, "mixed"), ("t5", tiny_t5, "sequential")]:
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                factory().save_pretrained(root / "model")
                tiny_tokenizer().save_pretrained(root / "model")
                self.make_data(root)
                [evaluator] = script.main([
                    "--model-id", str(root / "model"), "--data-root", str(root), "--test-root", str(root / "test"),
                    "--output-dir", str(root / "out"), "--num-tasks", "2", "--memory-size", "2",
                    "--replay-mode", mode, "--epochs", "1", "--batch-size", "4", "--max-new-tokens", "3",
                    "--max-source-length", "16", "--max-target-length", "4", "--eval-future",
                ])
                self.assertEqual(evaluator.completed_checkpoints(), 2)
                self.assertTrue(all(v is not None for row in evaluator.matrix for v in row))
                out = root / "out" / "run_1"
                for produced in ["accuracy_matrix.json", "summary.json", "memory.json", "log.json",
                                 "metrics/after_task2.json", "predictions/after_task1/task2.json"]:
                    self.assertTrue((out / produced).exists(), produced)
                self.assertEqual(len(EpisodicMemory.load_json(out / "memory.json")), 4)


if __name__ == "__main__":
    unittest.main()
