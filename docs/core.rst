Continual learning metrics
==========================

Pass a square matrix to :class:`~CREvaluator.metrics.ContinualLearningMetrics`.
Each row is an evaluation checkpoint after learning a task; each column is an
evaluation task. Scores are fractions from 0 to 1.

.. note::

    Forward transfer requires one baseline accuracy per task. A one-task
    sequence has no transfer, forgetting, or multi-checkpoint AUC; those
    summary values are ``None``.

.. autoclass:: CREvaluator.metrics.ContinualLearningMetrics
    :members:
