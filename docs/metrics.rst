Standalone metrics
==================

Each metric is also available as a plain function in its own module.

Average accuracy
----------------

.. automodule:: CREvaluator.metrics.average_accuracy
    :members:

Area under curve
----------------

.. automodule:: CREvaluator.metrics.area_under_curve
    :members:

Learning accuracy
-----------------

.. automodule:: CREvaluator.metrics.learning_accuracy
    :members:

Learning curve area
-------------------

Chaudhry et al. (2019): the area under ``Z_b``, the mean accuracy on each task
after its ``b``-th mini-batch of training (``a_{i,b,i}``), so it measures how
quickly a method learns. Record the accuracy on task ``i`` every few
mini-batches while training task ``i`` and pass one list per task.

.. code-block:: python

    from CREvaluator.metrics.learning_curve_area import learning_curve_area

    curves = [[0.1, 0.5, 0.8], [0.2, 0.6, 0.9]]  # curves[i][b]: task i after b mini-batches
    learning_curve_area(curves)            # LCA over all mini-batches
    learning_curve_area(curves, beta=1)    # LCA_1: only the first mini-batch

.. automodule:: CREvaluator.metrics.learning_curve_area
    :members:

Backward transfer
-----------------

.. automodule:: CREvaluator.metrics.backward_transfer
    :members:

Forward transfer
----------------

.. automodule:: CREvaluator.metrics.forward_transfer
    :members:

Forgetting measure
------------------

.. automodule:: CREvaluator.metrics.forgetting_measure
    :members:

Average forgetting
------------------

.. automodule:: CREvaluator.metrics.average_forgetting
    :members:

Precision
---------

.. automodule:: CREvaluator.metrics.precision
    :members:

Recall
------

.. automodule:: CREvaluator.metrics.recall
    :members:

Whole accuracy
--------------

.. automodule:: CREvaluator.metrics.whole_accuracy
    :members:

Seen class accuracy
-------------------

.. automodule:: CREvaluator.metrics.seen_class_accuracy
    :members:

Unseen class accuracy
---------------------

.. automodule:: CREvaluator.metrics.unseen_class_accuracy
    :members:

Average error
-------------

.. automodule:: CREvaluator.metrics.average_error
    :members:

Root mean square error
----------------------

.. automodule:: CREvaluator.metrics.root_mean_square_error
    :members:

Reward
------

.. automodule:: CREvaluator.metrics.reward
    :members:

Time evaluator
--------------

.. automodule:: CREvaluator.metrics.time_evaluator
    :members:

Resource usage (time, CPU, GPU)
-------------------------------

:class:`~CREvaluator.metrics.ResourceMonitor` measures wall time, CPU use, and
GPU use (CUDA, or MPS memory) of a training or evaluation block. It is used
inside :func:`~CREvaluator.knowledge_graph.models.train_link_predictor` and
:func:`~CREvaluator.knowledge_graph.models.evaluate_kg_model`, which log a
summary line to the ``CREvaluator.resources`` logger at INFO level.
Machine-wide CPU use needs ``pip install "crevaluator[monitor]"``.

.. code-block:: python

    import logging
    from CREvaluator.metrics import ResourceMonitor

    logging.basicConfig(level=logging.INFO)
    with ResourceMonitor("train task 1") as monitor:
        train(model, data)
    print(monitor.report)  # seconds, cpu_seconds, cpu_percent, gpu_memory_mb, ...

.. automodule:: CREvaluator.metrics.resource_usage
    :members:

Link prediction (knowledge graphs)
----------------------------------

Ranking metrics for knowledge-graph completion: Mean Rank (MR), Mean
Reciprocal Rank (MRR), Hits@1/3/10, and their filtered variants, for head
(subject), tail (object), and relation (predicate) prediction.

.. code-block:: python

    from CREvaluator.metrics.link_prediction import evaluate_link_prediction

    report = evaluate_link_prediction(
        test_triples,                      # [(head, relation, tail), ...]
        score_fn=model_score,              # list of triples -> list of scores (higher = more plausible)
        entities=all_entities,
        relations=all_relations,
        known_triples=train + valid + test,  # used for the filtered metrics
        targets=("head", "tail", "relation"),
    )
    report["tail"]["filtered_mrr"], report["entity"]["filtered_hits@10"]

For generative models that output a ranked list of answers (for example LLM
beam outputs), use ``evaluate_ranked_predictions``:

.. code-block:: python

    from CREvaluator.metrics.link_prediction import evaluate_ranked_predictions

    report = evaluate_ranked_predictions(
        test_triples, ranked_tails, target="tail",
        known_triples=train + valid + test, num_candidates=len(all_entities),
    )

Each target's result holds ``mr``, ``mrr``, ``hits@1``, ``hits@3``,
``hits@10``, the same keys prefixed with ``filtered_``, and ``count``. When
head and tail are both evaluated, ``"entity"`` combines them. Ties in scores
use realistic ranking by default (the mean of the optimistic and pessimistic
rank). MRR and Hits@k lie in [0, 1] and can be recorded in a
:class:`~CREvaluator.integrations.ContinualEvaluator` to track forgetting
across tasks; MR is unbounded and lower is better.

.. automodule:: CREvaluator.metrics.link_prediction
    :members:

