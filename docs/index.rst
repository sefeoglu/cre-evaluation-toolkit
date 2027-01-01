CREvaluator: Evaluation and tooling for continual learning in Python
====================================================================

.. image:: assets/crevaluator-logo.svg
    :width: 120
    :alt: CREvaluator logo

CREvaluator is an open-source Python framework for continual learning,
knowledge graph learning, and semantic reliability evaluation. It provides a
unified environment for training, benchmarking, evaluating, and visualizing
adaptive learning systems.

* **Continual learning**: accuracy matrices, BWT/FWT, forgetting, plus EWC/MAS/SI
  regularizers and memory replay (:doc:`core`, :doc:`cl_regularizers`, :doc:`memory_replay`).
* **CRE benchmark**: registry and runners for prior continual relation extraction
  methods such as RP-CRE, CRL, ACA, KIP-Framework, CEAR, and DP-CRE (:doc:`benchmark`).
* **Knowledge graph**: MRR/Hits@K link prediction, entity learning, and KG embedding
  models such as TransE, RotatE, GAT, and any PyKEEN model (:doc:`knowledge_graph`).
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

* Data samplers that split a relation extraction dataset into tasks of new
  relations, including a few-shot setting (see :doc:`samplers`).

* A registry of prior CRE methods with their repositories and seeds, plus runners
  for their original implementations (see :doc:`benchmark`).

* Knowledge-graph link prediction (MR, MRR, Hits@1/3/10, raw and filtered, for
  head, tail, and relation prediction) and entity learning (see
  :doc:`knowledge_graph`).

* KG embedding models trained and evaluated task by task: TransE, DistMult,
  ComplEx, RotatE, and GCN/R-GCN/GAT in pure PyTorch, plus any
  `PyKEEN <https://github.com/pykeen/pykeen>`_ model (see
  :doc:`knowledge_graph`).

* Semantic reliability: SHACL validation, schema categories and hallucination
  checks, consistency, and calibration (see :doc:`semantic_reliability`).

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
    samplers
    benchmark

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
