import importlib.util
import math
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None

N = 12
TRIPLES = [(f"e{i}", "next", f"e{(i + 1) % N}") for i in range(N)] + [
    (f"e{i}", "skip", f"e{(i + 2) % N}") for i in range(N)
]


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class DecoderTests(unittest.TestCase):
    def test_decoders_by_hand(self):
        import torch

        from CREvaluator.knowledge_graph.models import decode

        t = torch.tensor
        # TransE: -||h + r - t||_1 ; perfect translation scores 0
        self.assertAlmostEqual(float(decode("transe", t([1.0, 0.0]), t([0.0, 1.0]), t([1.0, 1.0]))), 0.0)
        self.assertAlmostEqual(float(decode("transe", t([1.0, 0.0]), t([0.0, 0.0]), t([0.0, 1.0]))), -2.0)
        # DistMult: sum(h * r * t)
        self.assertAlmostEqual(float(decode("distmult", t([1.0, 2.0]), t([3.0, 4.0]), t([5.0, 6.0]))), 15 + 48)
        # ComplEx: h=1+2i, r=3+4i, t=5+6i -> Re((h*r) * conj(t)) = 35
        self.assertAlmostEqual(float(decode("complex", t([1.0, 2.0]), t([3.0, 4.0]), t([5.0, 6.0]))), 35.0)
        # RotatE: rotating 1+0i by 90 degrees gives i, so t = 0+1i is a perfect match
        score = decode("rotate", t([1.0, 0.0]), t([math.pi / 2]), t([0.0, 1.0]))
        self.assertAlmostEqual(float(score), 0.0, places=3)
        with self.assertRaises(ValueError):
            decode("bogus", t([1.0]), t([1.0]), t([1.0]))

    def test_dimension_checks(self):
        from CREvaluator.knowledge_graph.models import ComplEx, GAT, RotatE

        with self.assertRaises(ValueError):
            ComplEx(5, 2, dim=7)
        with self.assertRaises(ValueError):
            RotatE(5, 2, dim=7)
        with self.assertRaises(ValueError):
            GAT(5, 2, dim=10, heads=4)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class LayerTests(unittest.TestCase):
    def test_gcn_layer_symmetric_normalisation(self):
        import torch

        from CREvaluator.knowledge_graph.models import GCNLayer

        layer = GCNLayer(2, 2)
        with torch.no_grad():
            layer.linear.weight.copy_(torch.eye(2))
            layer.linear.bias.zero_()
        x = torch.eye(2)
        out = layer(x, torch.tensor([[0], [1]]))  # one edge 0 -> 1, plus self-loops
        # node 0: only its self-loop (degree 1); node 1: edge from 0 (norm 1/sqrt2) and self-loop (norm 1/2)
        self.assertTrue(torch.allclose(out[0], torch.tensor([1.0, 0.0]), atol=1e-6))
        self.assertTrue(torch.allclose(out[1], torch.tensor([1 / math.sqrt(2), 0.5]), atol=1e-6))

    def test_gat_attention_is_normalised_per_node(self):
        import torch

        from CREvaluator.knowledge_graph.models import GATLayer

        torch.manual_seed(0)
        layer = GATLayer(8, 4, heads=2, num_relations=3)
        x = torch.randn(5, 8)
        edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 4, 4]])
        out = layer(x, edges, torch.tensor([0, 1, 2, 0, 1]))
        self.assertEqual(out.shape, (5, 8))  # heads * out_dim
        alpha = layer.attention_weights                       # (edges + self-loops, heads)
        destinations = torch.cat([edges[1], torch.arange(5)])
        for node in range(5):
            sums = alpha[destinations == node].sum(dim=0)
            self.assertTrue(torch.allclose(sums, torch.ones(2), atol=1e-5), (node, sums))

    def test_rgcn_uses_relation_types(self):
        import torch

        from CREvaluator.knowledge_graph.models import RGCNLayer

        torch.manual_seed(0)
        layer = RGCNLayer(4, 4, num_relations=3, num_bases=2)
        x = torch.randn(3, 4)
        edges = torch.tensor([[0, 1], [2, 2]])
        first = layer(x, edges, torch.tensor([0, 1]))
        second = layer(x, edges, torch.tensor([2, 2]))
        self.assertFalse(torch.allclose(first, second))
        self.assertTrue(torch.allclose(first[0], layer.self_loop(x)[0]))  # node 0 has no incoming edges


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class IndexAndTrainingTests(unittest.TestCase):
    def test_triple_index(self):
        from CREvaluator.knowledge_graph.models import TripleIndex

        index = TripleIndex.from_triples(TRIPLES[:3], [("x", "other", "y")])
        self.assertEqual(index.num_relations, 2)
        ids = index.encode(TRIPLES[:3])
        self.assertEqual(index.decode(ids), TRIPLES[:3])
        with self.assertRaisesRegex(KeyError, "not in the index"):
            index.encode([("zzz", "next", "e0")])
        self.assertEqual(index.encode([]).shape, (0, 3))

    def test_training_input_validation(self):
        import torch

        from CREvaluator.knowledge_graph.models import TransE, train_link_predictor

        model = TransE(4, 2, 8)
        with self.assertRaises(ValueError):
            train_link_predictor(model, torch.empty(0, 3, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "outside"):
            train_link_predictor(model, torch.tensor([[0, 0, 9]]))
        with self.assertRaises(ValueError):
            train_link_predictor(model, torch.tensor([[0, 0, 1]]), loss="bogus")

    def test_gnn_requires_graph(self):
        import torch

        from CREvaluator.knowledge_graph.models import GAT

        with self.assertRaisesRegex(RuntimeError, "set_graph"):
            GAT(5, 2, 8).score(torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))

    def test_every_model_trains_and_is_evaluated(self):
        import torch

        from CREvaluator.knowledge_graph.models import (
            GAT, GCN, RGCN, ComplEx, DistMult, RotatE, TransE, TripleIndex, evaluate_kg_model, train_link_predictor,
        )

        index = TripleIndex.from_triples(TRIPLES)
        ids = index.encode(TRIPLES)
        expectations = {  # minimum filtered MRR on the training graph (chance is about 0.26)
            "TransE": (TransE, {}, 0.6), "DistMult": (DistMult, {}, 0.6), "ComplEx": (ComplEx, {}, 0.6),
            "RotatE": (RotatE, {}, 0.6), "RGCN": (RGCN, {}, 0.6), "GAT": (GAT, {}, None), "GCN": (GCN, {}, None),
        }
        for name, (cls, kwargs, minimum) in expectations.items():
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = index.create_model(cls, 32, **kwargs)
                lr = 0.02 if name in ("GAT", "GCN", "RGCN") else 0.05
                history = train_link_predictor(model, ids, epochs=200, lr=lr, batch_size=8, seed=0)
                self.assertLess(history[-1], 0.8 * history[0])
                self.assertFalse(model.training)
                report = evaluate_kg_model(model, index, TRIPLES, known_triples=TRIPLES, targets=("head", "tail", "relation"))
                self.assertEqual(set(report), {"head", "tail", "relation", "entity"})
                self.assertGreaterEqual(report["entity"]["filtered_mrr"], report["entity"]["mrr"])
                if minimum is not None:
                    self.assertGreater(report["entity"]["filtered_mrr"], minimum)

    def test_penalty_fn_limits_drift_for_continual_training(self):
        import torch

        from CREvaluator.knowledge_graph.models import DistMult, TripleIndex, train_link_predictor

        index = TripleIndex.from_triples(TRIPLES)
        first, second = index.encode(TRIPLES[:12]), index.encode(TRIPLES[12:])
        drift = {}
        for weight in (0.0, 50.0):
            torch.manual_seed(0)
            model = DistMult(index.num_entities, index.num_relations, 16)
            train_link_predictor(model, first, epochs=60, lr=0.05, batch_size=6, seed=0)
            anchor = model.entity.weight.detach().clone()
            train_link_predictor(
                model, second, epochs=60, lr=0.05, batch_size=6, seed=1,
                penalty_fn=lambda m: (m.entity.weight - anchor).pow(2).sum(), penalty_weight=weight,
            )
            drift[weight] = float((model.entity.weight.detach() - anchor).pow(2).sum())
        self.assertLess(drift[50.0], 0.2 * drift[0.0])

    def test_lazy_exports_from_knowledge_graph(self):
        import CREvaluator.knowledge_graph as kg

        self.assertTrue(callable(kg.GAT) and callable(kg.train_link_predictor))
        with self.assertRaises(AttributeError):
            kg.DoesNotExist


if __name__ == "__main__":
    unittest.main()
