CREvaluator: Continual learning evaluation metrics for Python
=============================================================

.. image:: assets/crevaluator-logo.svg
    :width: 120
    :alt: CREvaluator logo

CREvaluator is a lightweight library for measuring performance across
sequential learning tasks. It provides a unified API for accuracy
trajectories, transfer, forgetting, and additional classification and
regression metrics.

Architecture
------------

.. image:: assets/architecture.svg
    :alt: CREvaluator architecture: Continual Learning, Knowledge Graph, and Semantic Reliability feeding unified evaluation and visualization
    :align: center

* **Continual learning**: accuracy matrices, BWT/FWT, forgetting, plus EWC/MAS/SI
  regularizers and memory replay (:doc:`core`, :doc:`cl_regularizers`, :doc:`memory_replay`).
* **Knowledge graph**: MRR/Hits@K link prediction and entity learning (:doc:`knowledge_graph`).
* **Semantic reliability**: SHACL validation, consistency, and uncertainty (:doc:`semantic_reliability`).
* **Unified evaluation & visualization**: framework integrations and plots (:doc:`integrations`, :doc:`viz`).

Get started with :doc:`installation` and the :doc:`quickstart`::

    pip install crevaluator

.. code-block:: python

    from CREvaluator.metrics import ContinualLearningMetrics

    metrics = ContinualLearningMetrics(accuracies, baseline_accuracies=baselines)
    metrics.summary()

Features
--------

* One object, all continual learning metrics: average accuracy, AUC, learning
  accuracy, backward/forward transfer, and forgetting from a single accuracy
  matrix.

* Standalone metrics: precision, recall, whole/seen/unseen-class accuracy,
  average error, RMSE, reward, and elapsed time.

  .. code-block:: python

      >>> from CREvaluator.metrics.precision import precision
      >>> precision(y_true, y_pred)

* Plotting helpers for accuracy-matrix heatmaps, learning curves, and summary
  charts with Matplotlib.

* PyTorch and Hugging Face ``transformers`` integrations that fill the accuracy
  matrix during training (see :doc:`integrations`).

* EWC, MAS, and SI regularizers as drop-in Hugging Face ``Trainer`` /
  ``Seq2SeqTrainer`` replacements for classifiers, Seq2Seq, and decoder-only
  models (see :doc:`cl_regularizers`).

* K-means memory replay for continual relation extraction with Seq2Seq and
  decoder-only models (see :doc:`memory_replay`).

* Jupyter notebook tutorials (see :doc:`tutorials`).

Contents
--------

.. toctree::
    :maxdepth: 2
    :caption: Getting started

    installation
    quickstart

.. toctree::
    :maxdepth: 2
    :caption: Continual learning

    core
    cl_regularizers
    memory_replay

.. toctree::
    :maxdepth: 2
    :caption: Knowledge graph

    knowledge_graph

.. toctree::
    :maxdepth: 2
    :caption: Semantic reliability

    semantic_reliability

.. toctree::
    :maxdepth: 2
    :caption: Unified evaluation & visualization

    integrations
    viz

.. toctree::
    :maxdepth: 2
    :caption: Resources

    tutorials
    conventions
    metrics
    citation
    license

Indices and tables
------------------

* :ref:`genindex`
* :ref:`search`
