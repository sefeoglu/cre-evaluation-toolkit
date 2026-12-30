Data sampler
============

:mod:`CREvaluator.samplers.cre_full_sampler` splits a relation extraction
dataset into a sequence of tasks, each introducing new relations. It is adapted
from the
`RP-CRE sampler <https://github.com/fd2014cl/RP-CRE/blob/master/sampler.py>`_
(Cui et al., *Refining Sample Embeddings with Relation Prototypes to Enhance
Continual Relation Extraction*, ACL-IJCNLP 2021).

The sampler needs ``transformers``, installed with
``pip install "crevaluator[huggingface]"``.

Usage
-----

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
-------------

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
-----------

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
--------------------

The samples of each relation are shuffled with the seed and then split:

* **FewRel**: the first ``num_of_train`` samples are used for training, the next
  ``num_of_val`` for validation, and the rest for testing.
* **Other datasets**: the first fifth is used for testing, at most 41 samples,
  and up to 320 of the remaining samples for training. There is no validation
  set.
