Tutorials
=========

Jupyter notebook tutorials live in the
`notebooks/ <https://github.com/sefeoglu/cre-evaluation-toolkit/tree/master/notebooks>`_
folder of the repository. Notebooks 01 to 04 run on a CPU in under a minute and
need no dataset downloads. Notebook 05 needs DRKG from a separate repository
(see below) and takes a few minutes.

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
    * - `04_kg_embeddings_link_prediction <https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/04_kg_embeddings_link_prediction.ipynb>`_
      - Knowledge graph link prediction: TransE, DistMult, ComplEx, RotatE,
        GCN, R-GCN, and GAT (with attention inspection), per-relation and
        relation-prediction results, and the same metrics for PyKEEN models
        (the PyKEEN part needs ``pip install "crevaluator[kge]"``).
    * - `05_rdf2vec_memory_replay_drift <https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/05_rdf2vec_memory_replay_drift.ipynb>`_
      - Task-incremental RDF2Vec on DRKG, using the typed tasks T1 to T5 of
        `evolving-kg-biomedical <https://github.com/sefeoglu/evolving-kg-biomedical>`_.
        Compares fine-tuning, replay of stored random walks, and replay of
        stored entity embeddings (random or k-means selection) with
        ``EpisodicMemory`` and ``select_memory``, and measures forgetting and
        embedding drift. DRKG is not bundled: run ``scripts/download_data.py`` in
        that repository and set ``EVOLVING_KG_DIR`` to its location.

To run them locally::

    git clone https://github.com/sefeoglu/cre-evaluation-toolkit.git
    cd cre-evaluation-toolkit
    pip install -e ".[notebooks]"
    jupyter notebook notebooks/
