Visualization
=============

.. code-block:: python

    import matplotlib.pyplot as plt
    from CREvaluator.viz import plot_accuracy_matrix, plot_average_accuracy_curve, plot_summary

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    plot_accuracy_matrix(accuracies, ax=left)
    plot_average_accuracy_curve(metrics, ax=right)
    plot_summary(report)
    plt.show()

Passing an existing Matplotlib ``Axes`` object lets you compose plots into
custom layouts.

.. automodule:: CREvaluator.viz.plotting
    :members:
