Metric conventions
==================

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Metric
      - Definition
    * - Average accuracy
      - Mean accuracy on tasks learned at each checkpoint; the final value is the final average accuracy.
    * - Learning accuracy
      - Mean diagonal score, measured immediately after each task is learned.
    * - Backward transfer (BWT)
      - Mean final accuracy minus accuracy immediately after learning, over all earlier tasks.
    * - Forward transfer (FWT)
      - Mean pre-learning accuracy minus task baseline for each later task.
    * - Forgetting
      - Best prior post-learning accuracy minus final accuracy, reported per task and averaged.
    * - AUC
      - Trapezoidal area under the average-accuracy trajectory; normalized by default in the aggregate API.

For FWT, provide pre-learning scores in the matrix cells for future tasks and
pass the corresponding baseline scores as ``baseline_accuracies``. Use ``None``
only for matrix cells that were not evaluated.
