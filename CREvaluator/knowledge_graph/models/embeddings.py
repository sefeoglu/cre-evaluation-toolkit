"""Knowledge-graph embedding models: TransE, DistMult, ComplEx, RotatE.

Every model scores triples of integer ids with ``score(heads, relations,
tails)``; higher means more plausible. Use
:class:`~CREvaluator.knowledge_graph.models.TripleIndex` to map labels to ids
and :func:`~CREvaluator.knowledge_graph.models.train_link_predictor` to train.
"""

from __future__ import annotations

import math

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "CREvaluator.knowledge_graph.models requires PyTorch. "
        'Install it with: pip install "crevaluator[torch]"'
    ) from exc

DECODERS = ("transe", "distmult", "complex", "rotate")


def decode(decoder: str, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor, p_norm: int = 1) -> torch.Tensor:
    """Score embeddings with a KGE decoder (higher = more plausible).

    * ``transe``: ``-||h + r - t||_p``
    * ``distmult``: ``sum(h * r * t)``
    * ``complex``: ``Re(<h, r, conj(t)>)``; vectors hold real and imaginary halves.
    * ``rotate``: ``-sum |h * r - t|`` with ``r`` a rotation given as phases
      (``r`` has half the entity dimension).
    """
    if decoder == "transe":
        return -torch.norm(h + r - t, p=p_norm, dim=-1)
    if decoder == "distmult":
        return (h * r * t).sum(dim=-1)
    if decoder == "complex":
        hr, hi = h.chunk(2, dim=-1)
        rr, ri = r.chunk(2, dim=-1)
        tr, ti = t.chunk(2, dim=-1)
        return (hr * rr * tr + hi * rr * ti + hr * ri * ti - hi * ri * tr).sum(dim=-1)
    if decoder == "rotate":
        hr, hi = h.chunk(2, dim=-1)
        tr, ti = t.chunk(2, dim=-1)
        cos, sin = torch.cos(r), torch.sin(r)
        real = hr * cos - hi * sin - tr
        imag = hr * sin + hi * cos - ti
        return -torch.sqrt(real**2 + imag**2 + 1e-9).sum(dim=-1)
    raise ValueError(f"decoder must be one of {DECODERS}")


def relation_dim(decoder: str, dim: int) -> int:
    """Relation embedding size a decoder needs for entity dimension ``dim``."""
    if decoder in ("complex", "rotate") and dim % 2:
        raise ValueError(f"{decoder} needs an even embedding dimension")
    return dim // 2 if decoder == "rotate" else dim


class KGEModel(nn.Module):
    """Entity and relation embeddings combined by a decoder.

    Subclasses (such as the GNN models) override
    :meth:`entity_representations` to compute entity vectors from the graph.
    """

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, decoder: str = "distmult",
                 p_norm: int = 1) -> None:
        super().__init__()
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}")
        self.num_entities, self.num_relations, self.dim = num_entities, num_relations, dim
        self.decoder, self.p_norm = decoder, p_norm
        self.entity = nn.Embedding(num_entities, dim)
        self.relation = nn.Embedding(num_relations, relation_dim(decoder, dim))
        nn.init.xavier_uniform_(self.entity.weight)
        if decoder == "rotate":
            nn.init.uniform_(self.relation.weight, -math.pi, math.pi)
        else:
            nn.init.xavier_uniform_(self.relation.weight)

    def entity_representations(self) -> torch.Tensor:
        """Vectors for all entities, shape ``(num_entities, dim)``."""
        return self.entity.weight

    def score(self, heads: torch.Tensor, relations: torch.Tensor, tails: torch.Tensor,
              entities: torch.Tensor | None = None) -> torch.Tensor:
        """Plausibility of each ``(head, relation, tail)`` id triple.

        Pass precomputed ``entities`` (from :meth:`entity_representations`)
        to avoid recomputing them, which matters for GNN encoders.
        """
        z = self.entity_representations() if entities is None else entities
        return decode(self.decoder, z[heads], self.relation(relations), z[tails], self.p_norm)

    def forward(self, triples: torch.Tensor) -> torch.Tensor:
        """Score a ``(batch, 3)`` tensor of id triples."""
        return self.score(triples[:, 0], triples[:, 1], triples[:, 2])


class TransE(KGEModel):
    """TransE (Bordes et al., 2013): relations as translations, ``h + r ≈ t``."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, p_norm: int = 1) -> None:
        super().__init__(num_entities, num_relations, dim, decoder="transe", p_norm=p_norm)


class DistMult(KGEModel):
    """DistMult (Yang et al., 2015): bilinear diagonal scoring; symmetric relations."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64) -> None:
        super().__init__(num_entities, num_relations, dim, decoder="distmult")


class ComplEx(KGEModel):
    """ComplEx (Trouillon et al., 2016): complex embeddings; handles asymmetric relations."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64) -> None:
        super().__init__(num_entities, num_relations, dim, decoder="complex")


class RotatE(KGEModel):
    """RotatE (Sun et al., 2019): relations as rotations in complex space."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64) -> None:
        super().__init__(num_entities, num_relations, dim, decoder="rotate")


__all__ = ["DECODERS", "decode", "KGEModel", "TransE", "DistMult", "ComplEx", "RotatE"]
