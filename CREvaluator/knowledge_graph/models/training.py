"""Training and evaluation helpers for knowledge-graph models."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence

from ...metrics.resource_usage import ResourceMonitor
from .embeddings import KGEModel, torch

Triple = tuple[Hashable, Hashable, Hashable]


class TripleIndex:
    """Maps entity and relation labels to integer ids.

    Build it from *all* triples you will ever score (train, validation, test),
    since the models are transductive and cannot embed unseen labels::

        index = TripleIndex.from_triples(train, valid, test)
        train_ids = index.encode(train)
    """

    def __init__(self, entities: Iterable[Hashable] = (), relations: Iterable[Hashable] = ()) -> None:
        self.entities: list[Hashable] = []
        self.relations: list[Hashable] = []
        self.entity_id: dict[Hashable, int] = {}
        self.relation_id: dict[Hashable, int] = {}
        for entity in entities:
            self.add_entity(entity)
        for relation in relations:
            self.add_relation(relation)

    @classmethod
    def from_triples(cls, *triple_sets: Iterable[Triple]) -> "TripleIndex":
        index = cls()
        for triples in triple_sets:
            index.add_triples(triples)
        return index

    def add_entity(self, entity: Hashable) -> int:
        if entity not in self.entity_id:
            self.entity_id[entity] = len(self.entities)
            self.entities.append(entity)
        return self.entity_id[entity]

    def add_relation(self, relation: Hashable) -> int:
        if relation not in self.relation_id:
            self.relation_id[relation] = len(self.relations)
            self.relations.append(relation)
        return self.relation_id[relation]

    def add_triples(self, triples: Iterable[Triple]) -> None:
        for head, relation, tail in triples:
            self.add_entity(head)
            self.add_relation(relation)
            self.add_entity(tail)

    @property
    def num_entities(self) -> int:
        return len(self.entities)

    @property
    def num_relations(self) -> int:
        return len(self.relations)

    def encode(self, triples: Iterable[Triple]) -> torch.Tensor:
        """Return an ``(n, 3)`` long tensor of ``(head, relation, tail)`` ids."""
        rows = []
        for head, relation, tail in triples:
            try:
                rows.append((self.entity_id[head], self.relation_id[relation], self.entity_id[tail]))
            except KeyError as exc:
                raise KeyError(f"{exc.args[0]!r} is not in the index; build it from all triples") from None
        if not rows:
            return torch.empty(0, 3, dtype=torch.long)
        return torch.tensor(rows, dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> list[Triple]:
        """Inverse of :meth:`encode`."""
        return [(self.entities[h], self.relations[r], self.entities[t]) for h, r, t in ids.tolist()]

    def create_model(self, model_cls: type[KGEModel], dim: int = 64, **kwargs) -> KGEModel:
        """Instantiate ``model_cls`` with this index's vocabulary sizes."""
        return model_cls(self.num_entities, self.num_relations, dim, **kwargs)


def _default_loss(model: KGEModel) -> str:
    return "margin" if model.decoder in ("transe", "rotate") else "bce"


def train_link_predictor(
    model: KGEModel,
    train_triples: torch.Tensor,
    *,
    epochs: int = 100,
    lr: float = 1e-2,
    batch_size: int = 512,
    negatives: int = 8,
    loss: str = "auto",
    margin: float = 1.0,
    weight_decay: float = 0.0,
    penalty_fn: Callable[[torch.nn.Module], torch.Tensor] | None = None,
    penalty_weight: float = 1.0,
    optimizer: torch.optim.Optimizer | None = None,
    seed: int | None = None,
    verbose: bool = False,
) -> list[float]:
    """Train ``model`` on ``(n, 3)`` id triples with negative sampling.

    Each positive triple gets ``negatives`` corrupted triples (head or tail
    replaced by a random entity). ``loss`` is ``"bce"`` (logistic loss),
    ``"margin"`` (ranking loss with ``margin``), or ``"auto"`` (margin for
    TransE/RotatE, logistic otherwise).

    GNN models use ``train_triples`` as their message-passing graph, so
    scoring a training triple can see its own edge; this is the usual
    transductive setup.

    ``penalty_fn(model)`` adds ``penalty_weight * penalty_fn(model)`` to every
    batch loss, for example a quadratic EWC/SI penalty from
    :mod:`CREvaluator.cl_regularizers` to train continually on new tasks.
    Pass an existing ``optimizer`` to keep its state across tasks. Returns the
    mean loss of each epoch.

    Time, CPU, and GPU use of the whole call are logged at INFO level to the
    ``CREvaluator.resources`` logger (see :class:`~CREvaluator.metrics.ResourceMonitor`)
    and printed when ``verbose`` is true.
    """
    loss = _default_loss(model) if loss == "auto" else loss
    if loss not in ("bce", "margin"):
        raise ValueError("loss must be 'auto', 'bce', or 'margin'")
    triples = torch.as_tensor(train_triples, dtype=torch.long)
    if triples.ndim != 2 or triples.shape[1] != 3 or len(triples) == 0:
        raise ValueError("train_triples must be a non-empty (n, 3) tensor of ids")
    if int(triples[:, [0, 2]].max()) >= model.num_entities or int(triples[:, 1].max()) >= model.num_relations:
        raise ValueError("train_triples contain ids outside the model's vocabulary")
    device = model.entity.weight.device
    triples = triples.to(device)
    if hasattr(model, "set_graph"):
        model.set_graph(triples)

    with ResourceMonitor("train_link_predictor") as monitor:
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        history = []
        model.train()
        for epoch in range(epochs):
            order = torch.randperm(len(triples), generator=generator).to(device)
            total, batches = 0.0, 0
            for start in range(0, len(triples), batch_size):
                batch = triples[order[start:start + batch_size]]
                h, r, t = batch.unbind(-1)
                n = len(batch)
                entities = model.entity_representations()
                positive = model.score(h, r, t, entities=entities)

                corrupt_head = (torch.rand(n, negatives, generator=generator) < 0.5).to(device)
                random_entities = torch.randint(model.num_entities, (n, negatives), generator=generator).to(device)
                neg_h = torch.where(corrupt_head, random_entities, h.unsqueeze(1))
                neg_t = torch.where(corrupt_head, t.unsqueeze(1), random_entities)
                negative = model.score(neg_h.reshape(-1), r.repeat_interleave(negatives), neg_t.reshape(-1),
                                       entities=entities).view(n, negatives)

                if loss == "bce":
                    value = torch.nn.functional.softplus(-positive).mean() + torch.nn.functional.softplus(negative).mean()
                else:
                    value = torch.relu(margin - positive.unsqueeze(1) + negative).mean()
                if penalty_fn is not None:
                    value = value + penalty_weight * penalty_fn(model)

                optimizer.zero_grad()
                value.backward()
                optimizer.step()
                total += float(value.detach())
                batches += 1
            history.append(total / batches)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}  loss {history[-1]:.4f}")
        model.eval()
    if verbose:
        print(monitor.format())
    return history


def make_score_fn(
    model: KGEModel,
    index: TripleIndex,
    *,
    batch_size: int = 65536,
) -> Callable[[list[Triple]], list[float]]:
    """Adapt ``model`` to the ``score_fn`` expected by ``evaluate_link_prediction``.

    The model is switched to eval mode and entity representations are computed
    once, so create this after training and do not reuse it after the model
    changes.
    """
    model.eval()
    with torch.no_grad():
        entities = model.entity_representations()
    device = entities.device

    def score_fn(triples: list[Triple]) -> list[float]:
        ids = index.encode(triples).to(device)
        scores = []
        with torch.no_grad():
            for start in range(0, len(ids), batch_size):
                h, r, t = ids[start:start + batch_size].unbind(-1)
                scores.append(model.score(h, r, t, entities=entities).float().cpu())
        return torch.cat(scores).tolist()

    return score_fn


def evaluate_kg_model(
    model: KGEModel,
    index: TripleIndex,
    test_triples: Sequence[Triple],
    *,
    known_triples: Iterable[Triple] | None = None,
    targets: Iterable[str] = ("head", "tail"),
    ks: Sequence[int] = (1, 3, 10),
    return_ranks: bool = False,
    batch_size: int = 65536,
) -> dict[str, dict]:
    """Rank test triples with ``model`` (MR, MRR, Hits@k, raw and filtered).

    A convenience wrapper around
    :func:`CREvaluator.metrics.link_prediction.evaluate_link_prediction` using
    ``index`` for the candidate entities and relations.
    """
    from ...metrics.link_prediction import evaluate_link_prediction

    with ResourceMonitor("evaluate_kg_model"):  # logged to the CREvaluator.resources logger
        return evaluate_link_prediction(
            test_triples,
            make_score_fn(model, index, batch_size=batch_size),
            entities=index.entities,
            relations=index.relations,
            known_triples=known_triples,
            targets=targets,
            ks=ks,
            return_ranks=return_ranks,
        )


__all__ = ["TripleIndex", "train_link_predictor", "make_score_fn", "evaluate_kg_model"]
