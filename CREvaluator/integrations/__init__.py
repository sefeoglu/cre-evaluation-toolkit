"""Integrations with training frameworks.

``ContinualEvaluator`` has no extra dependencies. Framework helpers live in
submodules that are imported explicitly so PyTorch and transformers stay
optional:

* :mod:`CREvaluator.integrations.pytorch` (``pip install "crevaluator[torch]"``)
* :mod:`CREvaluator.integrations.huggingface` (``pip install "crevaluator[huggingface]"``)
* :mod:`CREvaluator.integrations.pykeen` (``pip install "crevaluator[kge]"``)
"""

from .tracker import ContinualEvaluator

__all__ = ["ContinualEvaluator"]
