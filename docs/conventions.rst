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
    * - Learning curve area (LCA)
      - Mean over mini-batches ``b = 0..beta`` of ``Z_b``, the mean accuracy on each task after its ``b``-th mini-batch (Chaudhry et al., 2019); higher means faster learning.
    * - Backward transfer (BWT)
      - Mean final accuracy minus accuracy immediately after learning, over all earlier tasks.
    * - Forward transfer (FWT)
      - Mean pre-learning accuracy minus task baseline for each later task.
    * - Forgetting
      - Best prior post-learning accuracy minus final accuracy, reported per task and averaged.
    * - AUC
      - Trapezoidal area under the average-accuracy trajectory; normalized by default in the aggregate API.
    * - Mean Rank (MR)
      - Average rank of the correct entity or relation among all candidates (1 = best); lower is better.
    * - Mean Reciprocal Rank (MRR)
      - Average of ``1 / rank``; in (0, 1], higher is better.
    * - Hits@1 / Hits@3 / Hits@10
      - Share of test triples whose correct answer is the first prediction, or within the top three or top ten.
    * - Filtered MR / MRR / Hits@k
      - The same metrics after removing other known true triples (train, validation, test) from the candidates.
    * - Head / tail / relation prediction
      - Rank candidates for the subject in ``(?, r, t)``, the object in ``(h, r, ?)``, or the predicate in ``(h, ?, t)``; ``entity`` combines head and tail.

For FWT, provide pre-learning scores in the matrix cells for future tasks and
pass the corresponding baseline scores as ``baseline_accuracies``. Use ``None``
only for matrix cells that were not evaluated.
