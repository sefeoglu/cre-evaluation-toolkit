Data sampler
============

:mod:`CREvaluator.samplers` splits a relation extraction dataset into a sequence
of tasks, each introducing new relations. There are three samplers:
`RP-CRE sampler`_, `ERDA sampler`_ and `SCKD sampler`_.

RP-CRE sampler
--------------

:mod:`CREvaluator.samplers.cre_full_sampler` is the RP-CRE sampler, for
continual relation extraction with all training samples of each relation (up to
the limits in `Train and test split`_). It is adapted from the
`original sampler <https://github.com/fd2014cl/RP-CRE/blob/master/sampler.py>`__
(Cui et al., *Refining Sample Embeddings with Relation Prototypes to Enhance
Continual Relation Extraction*, ACL-IJCNLP 2021).

The sampler needs ``transformers``, installed with
``pip install "crevaluator[huggingface]"``.

Usage
~~~~~

.. code-block:: python

    from CREvaluator.samplers.cre_full_sampler import data_sampler

    sampler = data_sampler()          # settings from cre_full_config.ini

    for train, valid, test, current, history_test, seen in sampler:
        ...                           # train on `train`, evaluate on `history_test`

Each step returns:

==================  ============================================================
Value               Content
==================  ============================================================
``train``           training samples of the new relations, keyed by relation name
``valid``           validation samples of the new relations (empty lists unless
                    ``task_name = FewRel``)
``test``            test samples of the new relations
``current``         names of the new relations
``history_test``    test samples of all relations seen so far
``seen``            names of all relations seen so far
==================  ============================================================

``history_test`` and ``seen`` are the same objects at every step and grow as you
iterate, so copy them if you need the state of an earlier task.

A sample is a dict with ``relation`` (the integer relation id) and ``tokens``
(the BERT token ids, padded or truncated to ``max_length``).

A sampler can be iterated once. Create a new one for another run.

Configuration
~~~~~~~~~~~~~

``config`` can be left out, be a path to an ``.ini`` file, or be an object with
the settings as attributes:

.. code-block:: python

    from CREvaluator.samplers.cre_full_sampler import data_sampler, load_config

    sampler = data_sampler("my_config.ini", seed=7)

    config = load_config()            # the bundled defaults
    config.rel_per_task = 8
    sampler = data_sampler(config)

:func:`load_config` reads all sections of the file into one set of attributes and
converts numbers to ``int`` or ``float``. The sampler uses these settings; the
other entries in the bundled file are for model training.

===================  =========================================  =================================================
Setting              Default                                    Meaning
===================  =========================================  =================================================
``bert_path``        ``./pretrained_models/bert-base-uncased``  tokenizer name or folder
``max_length``       ``256``                                    token length of every sample
``task_name``        ``Tacred``                                 ``FewRel`` or any other name; selects the split
``data_file``        ``./data/data_with_marker_tacred.json``    samples
``relation_file``    ``./data/id2rel_tacred.json``              relation names
``num_of_relation``  ``40``                                     number of entries in ``relation_file``
``rel_per_task``     ``4``                                      new relations per task
``seed``             ``2021``                                   used when ``seed`` is not passed to the sampler
``num_of_train``     ``420``                                    training samples per relation (FewRel only)
``num_of_val``       ``140``                                    validation samples per relation (FewRel only)
===================  =========================================  =================================================

Relative paths are resolved from the current working directory. The data files
and the BERT model are not included in the package.

The number of tasks is ``len(relations) // rel_per_task``; relations left over
after that division are not used.

Data format
~~~~~~~~~~~

``relation_file`` is a JSON list of relation names. A relation's position in the
list is its id:

.. code-block:: json

    ["per:city_of_birth", "org:founded_by"]

``data_file`` is a JSON object that maps each relation name to its samples:

.. code-block:: json

    {
      "org:founded_by": [
        {
          "relation": "org:founded_by",
          "tokens": ["[E11]", "Acme", "[E12]", "was", "founded", "by",
                     "[E21]", "Jane", "Doe", "[E22]", "."]
        }
      ]
    }

``[E11]``/``[E12]`` mark the head entity and ``[E21]``/``[E22]`` the tail
entity. The sampler adds these four markers to the tokenizer as special tokens.

Train and test split
~~~~~~~~~~~~~~~~~~~~

The samples of each relation are shuffled with the seed and then split:

* **FewRel**: the first ``num_of_train`` samples are used for training, the next
  ``num_of_val`` for validation, and the rest for testing.
* **Other datasets**: the first fifth is used for testing, at most 41 samples,
  and up to 320 of the remaining samples for training. There is no validation
  set.

ERDA sampler
------------

:mod:`CREvaluator.samplers.erda_sampler` yields the tasks of few-shot
continual relation extraction for the ERDA baseline. It is adapted from the
`CFRL sampler <https://github.com/qcwthu/Continual_Fewshot_Relation_Learning/blob/master/dataprocess.py>`_
(Qin and Joty, *Continual Few-shot Relation Learning via Embedding Space
Regularization and Data Augmentation*, ACL 2022). It needs only NumPy.

.. code-block:: python

    from CREvaluator.samplers.erda_sampler import data_sampler

    sampler = data_sampler()          # settings from erda_config.ini

    for train, valid, test_per_task, all_test, seen, current in sampler:
        ...

Each step returns:

=================  =============================================================
Value              Content
=================  =============================================================
``train``          training samples of the current task
``valid``          validation samples of the current task
``test_per_task``  one list of test samples for every task so far
``all_test``       test samples of all tasks, including future ones
``seen``           ids of all relations seen so far
``current``        ids of the current relations
=================  =============================================================

``seen`` is the same object at every step and grows as you iterate. Unlike the
RP-CRE sampler, this one can be iterated again. Each iteration starts at the
first task.

The relations are grouped into ``num_clusters`` tasks by the cluster labels in
the data. The last cluster is the base task and always comes first. The seed
sets the order of the others.

A sample is a list:

=====  ========================================================================
Index  Content
=====  ========================================================================
0      relation id
1      negative candidate ids, restricted to the seen relations
2      token ids of the sentence
3, 4   token ids and word positions of the head entity
5, 6   token ids and word positions of the tail entity
7, 8   Wikidata ids of the head and tail entity
9      sentence text
10     number of tokens, at most ``max_length``
11     type label, ``1``
=====  ========================================================================

If none of a sample's candidates has been seen, its last two candidates are kept
when ``task_name`` is ``FewRel`` or ``TacRed``. With any other name the sample
is dropped.

Settings
~~~~~~~~

``config`` and ``seed`` work as above. ``erda_config.ini`` has these settings:

=====================  ========================================================
Setting                Meaning
=====================  ========================================================
``task_name``          ``FewRel`` (default) or ``TacRed``
``relation_file``      one relation name per line; ids start at 1
``rel_index_file``     NumPy array of relation ids
``rel_feature_file``   relation features, in the order of ``rel_index_file``
``rel_cluster_label``  cluster of each relation, in the order of
                       ``rel_index_file``
``training_file``      training samples
``valid_file``         validation samples
``test_file``          test samples
``word2id_file``       GloVe vocabulary as a JSON object from word to id
``num_clusters``       number of tasks (default ``8``)
``max_length``         maximum number of tokens (default ``128``)
``seed``               used when ``seed`` is not passed to the sampler
                       (default ``100``)
=====================  ========================================================

The default paths follow the layout of the
`CFRL repository <https://github.com/qcwthu/Continual_Fewshot_Relation_Learning>`_
and are resolved from the current working directory, so run the sampler from the
root of a copy of it or set your own paths. The package includes neither the
data nor the GloVe vocabulary.

A sample file has one tab-separated sample per line: relation id, candidate ids
separated by spaces, sentence, head entity, head positions, tail entity, tail
positions, head id and tail id. Positions count words, so a custom
``tokenizer`` passed to :class:`data_sampler` must be word-level.

SCKD sampler
------------

:mod:`CREvaluator.samplers.sckd_sampler` yields the tasks of few-shot continual
relation extraction for the SCKD baseline (Wang et al., *Serial Contrastive
Knowledge Distillation for Continual Few-shot Relation Extraction*, Findings of
ACL 2023). It is written for CREvaluator to yield the same tasks and samples as
the sampler of the `SCKD repository <https://github.com/nju-websoft/SCKD>`_,
which is licensed under GPL-3.0; no code is copied from it.

It needs ``transformers``, installed with
``pip install "crevaluator[huggingface]"``.

.. code-block:: python

    from CREvaluator.samplers.sckd_sampler import data_sampler

    sampler = data_sampler()          # settings from sckd_config.ini

    for train, valid, test, current, history_test, seen in sampler:
        ...                           # train on `train`, evaluate on `history_test`

Each step returns the same values as the RP-CRE sampler: ``train``,
``valid``, ``test`` and ``history_test`` are keyed by relation name, and
``current`` and ``seen`` are lists of relation names. ``history_test`` and
``seen`` grow as you iterate. A sampler can be iterated once.

A sample is a dict:

==============  ================================================================
Key             Content
==============  ================================================================
``relation``    relation id, starting at 0
``neg_labels``  candidate relation ids, including relations not seen yet
``tokens``      BERT token ids of the sentence, padded or truncated to
                ``max_length``, with the head entity between ``[E11]`` and
                ``[E12]`` and the tail entity between ``[E21]`` and ``[E22]``
==============  ================================================================

``sampler.get_id2sent()`` returns the token ids of all samples, numbered in the
order they were read: training, validation, test.

The relations are grouped into tasks as for the ERDA sampler: the last cluster
comes first and the seed sets the order of the others.

.. note::

    As in the original, ``data_sampler(seed=s)`` and ``sampler.set_seed(s)``
    give different task orders. The original ``main.py`` passes the seed to the
    constructor and uses ``100 + 100 * round`` for each of its rounds.

Settings
~~~~~~~~

``config`` can be left out, be a path to an ``.ini`` file, or be an object with
the settings as attributes. ``sckd_config.ini`` has these settings:

=====================  ========================================================
Setting                Meaning
=====================  ========================================================
``relation_file``      one relation name per line
``rel_index_file``     NumPy array of relation ids, starting at 1
``rel_cluster_label``  cluster of each relation, in the order of
                       ``rel_index_file``
``training_file``      training samples
``valid_file``         validation samples
``test_file``          test samples
``num_clusters``       number of tasks (default ``8``)
``bert_path``          tokenizer name or folder (default ``./bert-base-uncased``)
``max_length``         token length of every sample (default ``256``)
``seed``               used when ``seed`` is not passed to the sampler
                       (default ``100``)
=====================  ========================================================

Sample files have the same format as for the ERDA sampler. The default paths
follow the layout of the SCKD repository and are resolved from the current
working directory. The package includes neither the data nor the BERT model.
