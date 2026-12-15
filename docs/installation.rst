Installation
============

Requires Python 3.10 or newer.

.. code-block:: bash

    pip install crevaluator

The package is published on `PyPI <https://pypi.org/project/CREvaluator/>`_.
The wheel includes the vendored benchmark code (see :doc:`benchmark`), but not
its datasets or each method's own requirements.

To get the latest development version straight from GitHub:

.. code-block:: bash

    pip install "git+https://github.com/sefeoglu/cre-evaluation-toolkit.git"

Optional extras
---------------

The core package depends only on NumPy, scikit-learn, and Matplotlib. Framework
features are installed as extras:

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Command
      - Adds
    * - ``pip install "crevaluator[torch]"``
      - PyTorch helpers in :mod:`CREvaluator.integrations.pytorch`.
    * - ``pip install "crevaluator[huggingface]"``
      - PyTorch, ``transformers``, and ``accelerate`` for the Hugging Face
        integration, the :doc:`cl_regularizers`, and the model-based parts of
        :doc:`memory_replay`.
        The methods run through :doc:`benchmark` also need their own
        requirements (listed in each vendored ``requirements.txt``).
    * - ``pip install "crevaluator[semantic]"``
      - ``rdflib`` and ``pyshacl`` for SHACL validation in
        :doc:`semantic_reliability`.
    * - ``pip install "crevaluator[kge]"``
      - PyTorch and `PyKEEN <https://github.com/pykeen/pykeen>`_ for the
        knowledge-graph embedding models in
        :mod:`CREvaluator.integrations.pykeen` (TransE, RotatE, ...). The
        pure-PyTorch models in :mod:`CREvaluator.knowledge_graph.models`
        only need the ``torch`` extra.
    * - ``pip install "crevaluator[notebooks]"``
      - Jupyter plus the above, to run the :doc:`tutorials`.

The memory-replay example script additionally uses ``peft`` for ``--lora``
and ``bitsandbytes`` (CUDA only) for ``--load-in-4bit``.

Development install
-------------------

.. code-block:: bash

    git clone https://github.com/sefeoglu/cre-evaluation-toolkit.git
    cd cre-evaluation-toolkit
    pip install -e ".[test,huggingface,semantic,kge]"
    python -m pytest tests
