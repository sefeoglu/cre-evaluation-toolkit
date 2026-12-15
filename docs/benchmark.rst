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
Python. Each run happens in a scratch copy of the method's source tree with
your ``data_dir`` linked in, so the original relative paths keep working.

CEAR is GPL-3.0 and therefore not vendored; ``fetch()`` clones it on demand at
a pinned commit into ``~/.cache/crevaluator/benchmark`` (override with
``CREVALUATOR_CACHE``). CREST has no public repository and is not available.

.. warning::

    The vendored code belongs to its authors, not to CREvaluator's MIT license,
    and the upstream repositories declared no license at the time of vendoring.
    See ``_vendor/NOTICE.md``.

.. code-block:: python

    from CREvaluator.benchmark import get_tool, fetch_all

    tool = get_tool("RPCRE")
    tool.run(data_dir="/path/to/data", work_dir="runs/rp_cre")

    get_tool("DP-CRE").run(["--task_name", "FewRel"], seed=2021, data_dir="/path/to/data")
    get_tool("CEAR").run(seed=2021, data_dir="/path/to/data")  # fetched on first use

.. automodule:: CREvaluator.benchmark.tools
    :members:
