Benchmark
=========

Repositories and random-seed configurations of the prior continual relation
extraction (CRE) methods evaluated in the benchmark. A random seed of 2021 is
specified in the corresponding implementations (e.g., in the main script or
``config.ini``/``config.py``).

.. list-table::
    :header-rows: 1
    :widths: 20 45 35

    * - Method
      - Repository
      - Random Seed / Configuration
    * - RP-CRE
      - https://github.com/fd2014cl/RP-CRE
      - 2021
    * - CRL
      - https://github.com/thuiar/CRL/
      - 2021
    * - ACA
      - https://github.com/Wangpeiyi9979/ACA
      - 2021
    * - KIP-Framework
      - https://github.com/HITSZ-HLT/KIL-Frame/
      - 2021
    * - CEAR
      - https://github.com/nju-websoft/CEAR
      - 2021
    * - CREST
      - --
      - Follows the settings of Cui et al. (2021), as reported in the paper
    * - DP-CRE
      - https://github.com/kg4sci/DP-CRE/
      - 2021

Repository links were accessed on October 9, 2026.

.. code-block:: python

    from CREvaluator.benchmark import list_methods, get_method, to_latex

    get_method("CEAR").repository
    print(to_latex())

.. automodule:: CREvaluator.benchmark.methods
    :members:

.. automodule:: CREvaluator.benchmark.render
    :members:

Tools
-----

The original implementations of RP-CRE, CRL, ACA, KIP-Framework and DP-CRE are
vendored under ``CREvaluator/benchmark/_vendor`` (code only; datasets, BERT
weights and checkpoints are not included) and can be run directly from
Python. Each run happens in a scratch copy of the method's source tree
(``work_dir``, default ``~/.cache/crevaluator/benchmark/runs/<name>``) with
your ``data_dir`` linked in as ``data/`` and ``datasets/``, so the original
relative paths keep working. Names are matched ignoring case and separators,
so ``RPCRE``, ``rp_cre`` and ``RP-CRE`` are the same method.

.. list-table::
    :header-rows: 1
    :widths: 16 20 24 14 26

    * - Method
      - Source
      - Entry point
      - Seed
      - Notes
    * - RP-CRE
      - vendored (``rp_cre``)
      - ``main.py``
      - ``config.ini``
      - Seed 2021 is read from the config file, so ``seed=`` is not accepted.
    * - CRL
      - vendored (``crl``)
      - ``run_continual.py``
      - ``--seed``
      - Default 2021.
    * - ACA
      - vendored (``aca``)
      - ``main/rp_cre.py``
      - ``--seed``
      - Default 2021. ``main/emar.py`` is the EMAR variant; the README of ACA
        does not say which one the benchmark uses.
    * - KIP-Framework
      - vendored (``kip_framework``)
      - ``KIP_frame.py``
      - ``config_dir/*.ini``
      - Seed 2021 is read from the config file, so ``seed=`` is not accepted.
    * - CEAR
      - fetched on first use
      - ``main.py``
      - ``--seed``
      - GPL-3.0, so not vendored. Its ``main.py`` defaults to seed **2022**
        and its shell scripts do not set one; pass ``seed=2021`` to match the
        table above.
    * - DP-CRE
      - vendored (``dp_cre``)
      - ``main.py``
      - ``--seed``
      - Default 2021.
    * - CREST
      - none
      - --
      - --
      - No public repository; follows the settings of Cui et al. (2021).

Everything except CEAR ships inside the `PyPI package <https://pypi.org/project/CREvaluator/>`_,
so ``pip install crevaluator`` is enough to run them once their own
dependencies and your data are in place.

Pinned upstream commits are listed in ``_vendor/NOTICE.md``. CEAR is cloned
at its pinned commit into ``~/.cache/crevaluator/benchmark`` (override with
the ``CREVALUATOR_CACHE`` environment variable).

.. warning::

    The vendored code belongs to its authors, not to CREvaluator's MIT license,
    and the upstream repositories declared no license at the time of vendoring.
    See ``_vendor/NOTICE.md``. Confirm redistribution terms before publishing
    a release.

Each method needs its own dependencies (torch, transformers, ...), listed in
the ``requirements.txt`` inside its vendored folder; they are not installed by
CREvaluator. The methods write results in their own formats, so these runners
do not yet convert them into a :class:`~CREvaluator.metrics.ContinualLearningMetrics`
accuracy matrix; load the produced accuracies into
:class:`~CREvaluator.metrics.ContinualLearningMetrics` yourself.

.. code-block:: python

    from CREvaluator.benchmark import get_tool, fetch_all

    tool = get_tool("RPCRE")
    tool.run(data_dir="/path/to/data", work_dir="runs/rp_cre")

    get_tool("DP-CRE").run(["--task_name", "FewRel"], seed=2021, data_dir="/path/to/data")
    get_tool("CEAR").run(seed=2021, data_dir="/path/to/data")  # fetched on first use

.. automodule:: CREvaluator.benchmark.tools
    :members:
