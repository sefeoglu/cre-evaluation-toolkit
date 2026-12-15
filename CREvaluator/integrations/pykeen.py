"""PyKEEN integration: knowledge-graph embedding models with CREvaluator metrics.

`PyKEEN <https://github.com/pykeen/pykeen>`_ provides TransE, DistMult,
ComplEx, RotatE, R-GCN, CompGCN, and many more KG embedding models. This module
connects them to CREvaluator:

* :class:`PyKEENLinkPredictor` trains any PyKEEN model, also task after task for
  continual learning, and evaluates it with
  :func:`CREvaluator.metrics.link_prediction.evaluate_link_prediction`
  (MR, MRR, Hits@k, raw and filtered, head/tail/relation prediction).
* :func:`pykeen_results_to_report` converts PyKEEN's own ``pipeline`` results
  into the same report format.
* :func:`available_models` lists the model names (TransE, RotatE, DistMult, ComplEx,
  TuckER, ConvE, R-GCN, CompGCN, ...).
* :func:`evaluate_tasks` records per-task scores in a
  :class:`~CREvaluator.integrations.ContinualEvaluator`.

Triples are ``(head, relation, tail)`` tuples of labels (converted to strings
for PyKEEN) or PyKEEN ``TriplesFactory`` objects.

Requires PyKEEN: ``pip install "crevaluator[kge]"``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

try:
    import numpy as np
    import torch
    from pykeen.models import model_resolver
    from pykeen.optimizers import optimizer_resolver
    from pykeen.training import SLCWATrainingLoop
    from pykeen.triples import TriplesFactory
    from pykeen.utils import resolve_device, set_random_seed
except ImportError as exc:  # pragma: no cover - exercised only without pykeen
    raise ImportError(
        "CREvaluator.integrations.pykeen requires PyKEEN. "
        'Install it with: pip install "crevaluator[kge]"'
    ) from exc

from ..metrics.link_prediction import evaluate_link_prediction
from .tracker import ContinualEvaluator

Triple = tuple[Hashable, Hashable, Hashable]
LabeledTriple = tuple[str, str, str]


def available_models() -> list[str]:
    """Names (lower case) of the PyKEEN models that :class:`PyKEENLinkPredictor` accepts.

    Includes translational (TransE, TransH, TransR, TransD, TorusE), bilinear
    and factorization (DistMult, ComplEx, SimplE, HolE, RESCAL, TuckER, CP),
    rotational (RotatE, PairRE, QuatE), neural (ConvE, ERMLP, NTN) and
    graph-neural-network (R-GCN, CompGCN) models, among others. Names are
    matched case-insensitively.
    """
    return sorted(model_resolver.lookup_dict)


def to_labeled_triples(triples: Iterable[Triple] | TriplesFactory) -> list[LabeledTriple]:
    """Convert triples (or a ``TriplesFactory``) to ``(str, str, str)`` tuples."""
    if isinstance(triples, TriplesFactory):
        triples = triples.triples
    return [(str(h), str(r), str(t)) for h, r, t in triples]


def build_vocabulary(*triple_sets: Iterable[Triple] | TriplesFactory) -> tuple[dict[str, int], dict[str, int]]:
    """Entity and relation id maps covering every triple set, in order of first appearance.

    Pass the triples of *all* tasks so that every task shares one id space,
    which continual training requires.
    """
    entity_to_id: dict[str, int] = {}
    relation_to_id: dict[str, int] = {}
    for triples in triple_sets:
        for head, relation, tail in to_labeled_triples(triples):
            entity_to_id.setdefault(head, len(entity_to_id))
            relation_to_id.setdefault(relation, len(relation_to_id))
            entity_to_id.setdefault(tail, len(entity_to_id))
    return entity_to_id, relation_to_id


def make_triples_factory(
    triples: Iterable[Triple] | TriplesFactory,
    entity_to_id: Mapping[str, int],
    relation_to_id: Mapping[str, int],
    *,
    create_inverse_triples: bool = False,
) -> TriplesFactory:
    """Build a ``TriplesFactory`` that uses the given (shared) id maps."""
    labeled = to_labeled_triples(triples)
    for head, relation, tail in labeled:
        for kind, label, mapping in (("entity", head, entity_to_id), ("relation", relation, relation_to_id),
                                     ("entity", tail, entity_to_id)):
            if label not in mapping:
                raise KeyError(f"{kind} {label!r} is not in the vocabulary; build it with build_vocabulary(...)")
    array = np.array(labeled, dtype=str) if labeled else np.empty((0, 3), dtype=str)
    return TriplesFactory.from_labeled_triples(
        array,
        entity_to_id=dict(entity_to_id),
        relation_to_id=dict(relation_to_id),
        create_inverse_triples=create_inverse_triples,
        compact_id=False,
    )


class PyKEENLinkPredictor:
    """Train and evaluate a PyKEEN model with CREvaluator's link-prediction metrics.

    ``model`` is a PyKEEN model name (``"TransE"``, ``"RotatE"``, ``"RGCN"``,
    ...), a model class, or an already-built PyKEEN model instance.
    ``train_triples`` are the first task's triples, or a ``TriplesFactory``
    (then its vocabulary is used). Pass ``entity_to_id`` / ``relation_to_id``
    from :func:`build_vocabulary` when later tasks add entities.

    Continual learning::

        entity_to_id, relation_to_id = build_vocabulary(*all_task_triples)
        predictor = PyKEENLinkPredictor("TransE", tasks[0], entity_to_id=entity_to_id,
                                        relation_to_id=relation_to_id,
                                        model_kwargs={"embedding_dim": 64}, random_seed=0)
        for task, triples in enumerate(tasks):
            predictor.fit(triples, epochs=50)          # keeps weights and optimizer state
            evaluate_tasks(predictor, test_sets, evaluator=evaluator, checkpoint=task)

    The first :meth:`fit` initializes the model; later calls continue
    training. Models whose message passing uses the training graph (R-GCN,
    CompGCN) keep using the graph from construction. A model *instance* (for
    example from :meth:`from_pipeline_result`) is trained further, never
    re-initialized; its optimizer state starts fresh.
    """

    def __init__(
        self,
        model: str | type | torch.nn.Module,
        train_triples: Iterable[Triple] | TriplesFactory,
        *,
        entity_to_id: Mapping[str, int] | None = None,
        relation_to_id: Mapping[str, int] | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        optimizer: str = "adam",
        lr: float = 1e-3,
        negative_sampler: str | None = None,
        negative_sampler_kwargs: Mapping[str, Any] | None = None,
        create_inverse_triples: bool = False,
        random_seed: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if isinstance(train_triples, TriplesFactory):
            entity_to_id = entity_to_id or train_triples.entity_to_id
            relation_to_id = relation_to_id or train_triples.relation_to_id
            create_inverse_triples = train_triples.create_inverse_triples
        if entity_to_id is None or relation_to_id is None:
            built_entities, built_relations = build_vocabulary(train_triples)
            entity_to_id = entity_to_id or built_entities
            relation_to_id = relation_to_id or built_relations
        self.entity_to_id = dict(entity_to_id)
        self.relation_to_id = dict(relation_to_id)
        self.create_inverse_triples = create_inverse_triples
        self.factory = make_triples_factory(
            train_triples, self.entity_to_id, self.relation_to_id, create_inverse_triples=create_inverse_triples
        )
        self.device = resolve_device(device)
        if random_seed is not None:
            set_random_seed(random_seed)
        model_options = dict(model_kwargs or {})
        if random_seed is not None and not isinstance(model, torch.nn.Module):
            model_options.setdefault("random_seed", random_seed)  # else PyKEEN warns that no seed was given
        self.model = model_resolver.make(model, triples_factory=self.factory, **model_options)
        self.model = self.model.to(self.device)
        self.optimizer = optimizer_resolver.make(optimizer, params=self.model.get_grad_params(), lr=lr)
        self.training_loop = SLCWATrainingLoop(
            model=self.model,
            triples_factory=self.factory,
            optimizer=self.optimizer,
            negative_sampler=negative_sampler,
            negative_sampler_kwargs=dict(negative_sampler_kwargs or {}) or None,
        )
        # A model instance may already be trained; training must then continue, not re-initialize.
        self._started = isinstance(model, torch.nn.Module)
        if self._started:
            self._prime_optimizer()

    def _prime_optimizer(self) -> None:
        """Give the optimizer state so PyKEEN accepts ``continue_training``.

        PyKEEN re-initializes the weights unless training continues, and it
        refuses to continue with an optimizer that has never stepped. A step
        with zero gradients creates that state and leaves the weights unchanged.
        """
        params = list(self.model.get_grad_params())
        for param in params:
            param.grad = torch.zeros_like(param)
        self.optimizer.step()
        self.optimizer.zero_grad()
        if not self.optimizer.state:
            raise ValueError(
                f"Cannot continue training a given model with the stateless optimizer {self.optimizer!r}; "
                'use a stateful optimizer such as "adam" or "adagrad"'
            )

    @classmethod
    def from_pipeline_result(cls, result: Any, **kwargs: Any) -> "PyKEENLinkPredictor":
        """Wrap the trained model of a ``pykeen.pipeline.pipeline`` result."""
        return cls(result.model, result.training, **kwargs)

    @property
    def entities(self) -> list[str]:
        return list(self.entity_to_id)

    @property
    def relations(self) -> list[str]:
        return list(self.relation_to_id)

    def fit(
        self,
        triples: Iterable[Triple] | TriplesFactory | None = None,
        *,
        epochs: int = 100,
        batch_size: int = 256,
        use_tqdm: bool = False,
        **train_kwargs: Any,
    ) -> list[float]:
        """Train for ``epochs`` on ``triples`` (default: the construction triples).

        Returns the mean loss of each epoch run by this call. Extra keyword
        arguments go to PyKEEN's ``TrainingLoop.train``.
        """
        factory = self.factory if triples is None else make_triples_factory(
            triples, self.entity_to_id, self.relation_to_id, create_inverse_triples=self.create_inverse_triples
        )
        # PyKEEN's ``num_epochs`` is a running total when training continues, so ask for
        # "epochs already done + epochs" and keep only the losses of the new epochs.
        done = len(self.training_loop.losses_per_epochs)
        losses = self.training_loop.train(
            triples_factory=factory,
            num_epochs=done + epochs,
            batch_size=batch_size,
            use_tqdm=use_tqdm,
            continue_training=self._started,
            **train_kwargs,
        )
        self._started = True
        self.model.eval()
        return [float(loss) for loss in losses[done:]]

    def encode(self, triples: Iterable[Triple]) -> torch.Tensor:
        """``(n, 3)`` tensor of entity/relation ids."""
        rows = []
        for head, relation, tail in to_labeled_triples(triples):
            try:
                rows.append((self.entity_to_id[head], self.relation_to_id[relation], self.entity_to_id[tail]))
            except KeyError as exc:
                raise KeyError(f"{exc.args[0]!r} is not in the vocabulary") from None
        return torch.tensor(rows, dtype=torch.long) if rows else torch.empty(0, 3, dtype=torch.long)

    def score_fn(self, batch_size: int = 65536) -> Callable[[Sequence[Triple]], list[float]]:
        """Triple-scoring function for ``evaluate_link_prediction`` (higher = more plausible)."""
        self.model.eval()

        def score(triples: Sequence[Triple]) -> list[float]:
            ids = self.encode(triples)
            scores = []
            with torch.no_grad():
                for start in range(0, len(ids), batch_size):
                    batch = ids[start:start + batch_size].to(self.device)
                    scores.append(self.model.predict_hrt(batch).reshape(-1).float().cpu())
            return torch.cat(scores).tolist() if scores else []

        return score

    def evaluate(
        self,
        test_triples: Iterable[Triple] | TriplesFactory,
        *,
        known_triples: Iterable[Triple] | TriplesFactory | None = None,
        targets: Iterable[str] = ("head", "tail"),
        ks: Sequence[int] = (1, 3, 10),
        return_ranks: bool = False,
        batch_size: int = 65536,
    ) -> dict[str, dict]:
        """Rank ``test_triples`` against all entities (and relations).

        Returns the report of
        :func:`~CREvaluator.metrics.link_prediction.evaluate_link_prediction`.
        ``known_triples`` (train + validation + test) drive the filtered metrics.

        Every candidate is scored as the full triple ``(h, r, t)``. For models
        trained with ``create_inverse_triples=True`` PyKEEN's own evaluator
        ranks heads through the inverse relation instead, so head metrics
        differ slightly there (tail metrics are identical); use
        :func:`pykeen_results_to_report` to report PyKEEN's numbers.
        """
        return evaluate_link_prediction(
            to_labeled_triples(test_triples),
            self.score_fn(batch_size),
            entities=self.entities,
            relations=self.relations,
            known_triples=None if known_triples is None else to_labeled_triples(known_triples),
            targets=targets,
            ks=ks,
            return_ranks=return_ranks,
        )


def pykeen_results_to_report(
    results: Any,
    *,
    ks: Sequence[int] = (1, 3, 10),
    rank_type: str = "realistic",
    filtered: bool = True,
) -> dict[str, dict[str, float]]:
    """Convert PyKEEN rank-based results into a CREvaluator report.

    ``results`` is ``pipeline_result.metric_results`` (or the pipeline result
    itself). Returns ``"head"``, ``"tail"``, and ``"entity"`` (both) entries
    with ``mr``, ``mrr``, and ``hits@k``. PyKEEN evaluates filtered by
    default, so the keys carry the ``filtered_`` prefix; pass
    ``filtered=False`` if the evaluator ran unfiltered. PyKEEN does not
    evaluate relation prediction.
    """
    metric_results = getattr(results, "metric_results", results)
    prefix = "filtered_" if filtered else ""
    report: dict[str, dict[str, float]] = {}
    for side, name in (("head", "head"), ("tail", "tail"), ("both", "entity")):
        def metric(metric_name: str) -> float:
            return float(metric_results.get_metric(f"{side}.{rank_type}.{metric_name}"))

        entry = {
            f"{prefix}mr": metric("arithmetic_mean_rank"),
            f"{prefix}mrr": metric("inverse_harmonic_mean_rank"),
        }
        for k in ks:
            entry[f"{prefix}hits@{k}"] = metric(f"hits_at_{k}")
        report[name] = entry
    return report


def evaluate_tasks(
    predictor: PyKEENLinkPredictor,
    test_sets: Sequence[Iterable[Triple] | TriplesFactory],
    *,
    evaluator: ContinualEvaluator | None = None,
    checkpoint: int | None = None,
    metric: str = "filtered_mrr",
    target: str = "entity",
    known_triples: Iterable[Triple] | TriplesFactory | None = None,
    ks: Sequence[int] = (1, 3, 10),
) -> list[float]:
    """Score ``predictor`` on every task's test triples with one ranking metric.

    ``metric`` is e.g. ``"filtered_mrr"`` or ``"filtered_hits@10"`` and
    ``target`` is ``"entity"`` (head and tail combined), ``"head"``,
    ``"tail"``, or ``"relation"``. Use a metric in [0, 1] (MRR or Hits@k) so
    the scores can be recorded in a ``ContinualEvaluator`` accuracy matrix;
    mean rank is not bounded. ``known_triples`` should cover all tasks'
    train, validation, and test triples.
    """
    if (evaluator is None) != (checkpoint is None):
        raise ValueError("Pass both evaluator and checkpoint, or neither")
    targets = {"entity": ("head", "tail"), "head": ("head",), "tail": ("tail",), "relation": ("relation",)}
    if target not in targets:
        raise ValueError(f"target must be one of {tuple(targets)}")
    known = None if known_triples is None else to_labeled_triples(known_triples)

    def score(task: int) -> float:
        report = predictor.evaluate(test_sets[task], known_triples=known, targets=targets[target], ks=ks)
        values = report[target]
        if metric not in values:
            raise KeyError(f"metric {metric!r} not in report; available: {sorted(values)}")
        return values[metric]

    if evaluator is not None:
        if len(test_sets) != evaluator.number_of_tasks:
            raise ValueError("Provide one test set per task")
        return evaluator.evaluate(checkpoint, score)
    return [score(task) for task in range(len(test_sets))]


__all__ = [
    "PyKEENLinkPredictor",
    "available_models",
    "build_vocabulary",
    "evaluate_tasks",
    "make_triples_factory",
    "pykeen_results_to_report",
    "to_labeled_triples",
]
