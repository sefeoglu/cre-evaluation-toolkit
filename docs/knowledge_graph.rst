Knowledge graph
===============

:mod:`CREvaluator.knowledge_graph` evaluates knowledge-graph completion and
construction. The metrics need only NumPy. The embedding models need PyTorch
(``pip install "crevaluator[torch]"``) or PyKEEN
(``pip install "crevaluator[kge]"``).

Link prediction
---------------

Rank every candidate for the hidden position of each test triple and report
Mean Rank (MR), Mean Reciprocal Rank (MRR), and Hits@1/3/10, both raw and
filtered (other known true triples removed), for head, tail, and relation
prediction:

.. code-block:: python

    from CREvaluator.knowledge_graph import evaluate_link_prediction

    report = evaluate_link_prediction(
        test_triples,                        # [(head, relation, tail), ...]
        score_fn=model_score,                # list of triples -> scores (higher = more plausible)
        entities=entities,
        relations=relations,
        known_triples=train + valid + test,  # for the filtered metrics
        targets=("head", "tail", "relation"),
        return_ranks=True,
    )
    report["entity"]["filtered_mrr"]         # head + tail combined
    report["relation"]["filtered_hits@1"]

Generative models that output ranked answer lists (e.g. LLM beam outputs) use
``evaluate_ranked_predictions(test_triples, ranked_answers, target="tail", ...)``.
See :doc:`metrics` for the full link-prediction API and :doc:`conventions`
for definitions.

Entity learning
---------------

New tasks bring new entities. ``entity_learning_metrics`` splits link
prediction results into triples whose entities were all **seen** in training,
**emerging** triples (one new entity), and **unseen** triples (both new):

.. code-block:: python

    from CREvaluator.knowledge_graph import entity_learning_metrics

    split = entity_learning_metrics(
        test_triples, report["tail"]["filtered_ranks"], seen_entities=train_entities,
    )
    split["seen"]["mrr"], split["emerging"]["mrr"], split["unseen"]["mrr"]

``entity_coverage(predicted_triples, reference_triples)`` gives entity-level
precision, recall, and F1 of an extracted graph.

KG embedding models
-------------------

Two ways to get a model, both evaluated with the same metrics as above.

PyKEEN models
~~~~~~~~~~~~~

:class:`~CREvaluator.integrations.pykeen.PyKEENLinkPredictor` wraps any
`PyKEEN <https://github.com/pykeen/pykeen>`_ model by name: translational
(TransE, TransH, TransR, TransD, TorusE), bilinear and factorization
(DistMult, ComplEx, SimplE, HolE, RESCAL, TuckER), rotational (RotatE, PairRE,
QuatE), neural (ConvE, ERMLP, NTN), and graph neural networks (R-GCN,
CompGCN). ``available_models()`` lists every accepted name. Training continues
across tasks, keeping the weights and optimizer state, so one predictor serves
a whole continual-learning run:

.. code-block:: python

    from CREvaluator.integrations import ContinualEvaluator
    from CREvaluator.integrations.pykeen import (
        PyKEENLinkPredictor, build_vocabulary, evaluate_tasks,
    )

    # train triples per task; the vocabulary must cover every task
    entity_to_id, relation_to_id = build_vocabulary(*train_tasks, *test_tasks)
    predictor = PyKEENLinkPredictor(
        "RotatE", train_tasks[0],                 # or "TransE", "DistMult", "TuckER", ...
        entity_to_id=entity_to_id, relation_to_id=relation_to_id,
        model_kwargs={"embedding_dim": 64}, lr=1e-3, random_seed=0,
    )
    evaluator = ContinualEvaluator(number_of_tasks=len(train_tasks))
    for task, triples in enumerate(train_tasks):
        predictor.fit(triples, epochs=50)         # epochs run by this call
        evaluate_tasks(
            predictor, test_tasks, evaluator=evaluator, checkpoint=task,
            metric="filtered_mrr", known_triples=all_triples,
        )
    print(evaluator.summary())

    # one-off ranking report: MR, MRR, Hits@k, raw and filtered, per target
    report = predictor.evaluate(
        test_triples, known_triples=all_triples, targets=("head", "tail", "relation"),
    )

Results of PyKEEN's own ``pipeline`` can be reused:
``PyKEENLinkPredictor.from_pipeline_result(result)`` continues training the
trained model, and ``pykeen_results_to_report(result)`` turns its metrics into
the report format above. Filtered metrics equal PyKEEN's ``RankBasedEvaluator``.

.. note::

    Models that need inverse triples (CompGCN) are built with
    ``create_inverse_triples=True``. PyKEEN then ranks heads through the
    inverse relation, while CREvaluator scores the full triple, so head
    metrics differ slightly from PyKEEN's own; tail metrics are identical.
    R-GCN and CompGCN keep using the graph they were built with.

PyTorch-only models
~~~~~~~~~~~~~~~~~~~

Without PyKEEN, :mod:`CREvaluator.knowledge_graph.models` provides the
decoders ``TransE``, ``DistMult``, ``ComplEx``, and ``RotatE``, and the graph
neural networks ``GCN``, ``RGCN``, and ``GAT`` (graph attention with
relation-aware, multi-head attention) with any of those decoders:

.. code-block:: python

    from CREvaluator.knowledge_graph.models import (
        GAT, RotatE, TripleIndex, evaluate_kg_model, train_link_predictor,
    )

    index = TripleIndex.from_triples(train, test)         # labels <-> ids
    train_ids = index.encode(train)

    model = index.create_model(RotatE, 64)                # embedding model
    train_link_predictor(model, train_ids, epochs=200, lr=0.05, seed=0)

    gat = index.create_model(GAT, 64, decoder="distmult", heads=4)
    gat.set_graph(train_ids)                              # message-passing graph
    train_link_predictor(gat, train_ids, epochs=200, lr=0.02, seed=0)

    report = evaluate_kg_model(
        gat, index, test, known_triples=train + test, targets=("head", "tail"),
    )

``train_link_predictor`` accepts a ``penalty_fn`` so a continual-learning
penalty (for example an EWC-style quadratic term from
:mod:`CREvaluator.cl_regularizers`) can be added to the loss.

Use with continual learning
---------------------------

MRR and Hits@k lie in [0, 1], so they can be recorded per task in a
:class:`~CREvaluator.integrations.ContinualEvaluator` to measure backward
transfer and forgetting of a continually updated KG model:

.. code-block:: python

    evaluator.record(checkpoint, task, report["entity"]["filtered_mrr"])

Plot results with :func:`~CREvaluator.viz.plot_ranking_metrics`.

API
---

.. automodule:: CREvaluator.knowledge_graph.entity_learning
    :members:

.. automodule:: CREvaluator.knowledge_graph.models
    :members:

.. automodule:: CREvaluator.integrations.pykeen
    :members:
