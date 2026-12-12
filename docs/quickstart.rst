Quickstart
==========

Pass a square matrix to :class:`~CREvaluator.metrics.ContinualLearningMetrics`.
Each row is an evaluation checkpoint after learning a task; each column is an
evaluation task. Scores are fractions from 0 to 1.

.. code-block:: python

    from CREvaluator.metrics import ContinualLearningMetrics

    accuracies = [
        [0.80, 0.35, 0.25],  # after task 1; future-task scores support FWT
        [0.68, 0.75, 0.40],  # after task 2
        [0.61, 0.70, 0.82],  # after task 3
    ]
    baselines = [0.10, 0.20, 0.30]

    metrics = ContinualLearningMetrics(accuracies, baseline_accuracies=baselines)
    report = metrics.summary()
    print(report["average_accuracy"])
    print(report["backward_transfer"])
    print(report["forward_transfer"])

The summary includes final and per-checkpoint average accuracy, normalized
AUC, learning accuracy, backward transfer, average forgetting, and forward
transfer. Forward transfer requires one baseline accuracy per task. A one-task
sequence has no transfer, forgetting, or multi-checkpoint AUC; those summary
values are ``None``. See :doc:`conventions` for the exact definitions.

Standalone metrics
------------------

Standalone metrics remain available from their modules (see :doc:`metrics`):

.. code-block:: python

    from CREvaluator.metrics.precision import precision
    from CREvaluator.metrics.recall import recall

    macro_precision = precision(y_true, y_pred)
    macro_recall = recall(y_true, y_pred)

Knowledge-graph link prediction
-------------------------------

MR, MRR, Hits@1/3/10 (raw and filtered) for head, tail, and relation
prediction:

.. code-block:: python

    from CREvaluator.metrics.link_prediction import evaluate_link_prediction

    report = evaluate_link_prediction(
        test_triples, score_fn=model_score, entities=entities, relations=relations,
        known_triples=train + valid + test, targets=("head", "tail", "relation"),
    )
    report["tail"]["filtered_mrr"]

See :doc:`metrics` for details and ranked-list (generative) evaluation.

JSON-backed BWT workflow
------------------------

The original JSON-backed BWT workflow is also supported:

.. code-block:: python

    from CREvaluator.metrics import backward_transfer

    bwt = backward_transfer.bwt("results", "data", number_of_tasks=10)

Building the matrix during training
-----------------------------------

:class:`~CREvaluator.integrations.ContinualEvaluator` records one row per
checkpoint while you train, then computes the same summary:

.. code-block:: python

    from CREvaluator.integrations import ContinualEvaluator

    evaluator = ContinualEvaluator(number_of_tasks=3, baseline_accuracies=baselines)
    for task_id, train_data in enumerate(tasks):
        train(model, train_data)
        evaluator.evaluate(task_id, lambda t: my_accuracy(model, test_sets[t]))

    evaluator.summary()

Next steps: :doc:`viz`, :doc:`integrations`, and the :doc:`tutorials`.
