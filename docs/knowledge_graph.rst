Knowledge graph
===============

:mod:`CREvaluator.knowledge_graph` evaluates knowledge-graph completion and
construction. It needs only NumPy.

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
