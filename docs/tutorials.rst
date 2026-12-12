Tutorials
=========

Jupyter notebook tutorials live in the
`notebooks/ <https://github.com/sefeoglu/cre-evaluation-toolkit/tree/master/notebooks>`_
folder of the repository. Every notebook runs on a CPU in under a minute and
needs no dataset downloads.

.. list-table::
    :header-rows: 1
    :widths: 35 65

    * - Notebook
      - Covers
    * - `01_getting_started <https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/01_getting_started.ipynb>`_
      - The accuracy matrix, ``ContinualLearningMetrics``, standalone metrics,
        plotting, and ``ContinualEvaluator`` with JSON export.
    * - `02_pytorch_continual_learning <https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/02_pytorch_continual_learning.ipynb>`_
      - Training a PyTorch model on a task sequence and comparing fine-tuning
        against experience replay.
    * - `03_huggingface_trainer <https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/03_huggingface_trainer.ipynb>`_
      - Using ``compute_metrics_fn`` and ``evaluate_tasks`` with a
        ``transformers.Trainer`` across sequential tasks.

To run them locally::

    git clone https://github.com/sefeoglu/cre-evaluation-toolkit.git
    cd cre-evaluation-toolkit
    pip install -e ".[notebooks]"
    jupyter notebook notebooks/
