"""Repositories and random-seed configurations of evaluated CRE methods.

A random seed of 2021 is specified in the corresponding implementations
(e.g., in the main script or ``config.ini``/``config.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

DEFAULT_SEED = 2021
ACCESSED_ON = "October 9, 2026"


@dataclass(frozen=True)
class MethodSpec:
    """A prior CRE method with its repository and seed configuration."""

    name: str
    repository: Optional[str]
    seed: Optional[int] = DEFAULT_SEED
    configuration: str = str(DEFAULT_SEED)

    @property
    def has_repository(self) -> bool:
        return self.repository is not None


_METHODS = (
    MethodSpec("RP-CRE", "https://github.com/fd2014cl/RP-CRE"),
    MethodSpec("CRL", "https://github.com/thuiar/CRL/"),
    MethodSpec("ACA", "https://github.com/Wangpeiyi9979/ACA"),
    MethodSpec("KIP-Framework", "https://github.com/HITSZ-HLT/KIL-Frame/"),
    MethodSpec("CEAR", "https://github.com/nju-websoft/CEAR"),
    MethodSpec(
        "CREST",
        None,
        seed=None,
        configuration=(
            "Follows the settings of Cui et al. (2021), "
            "'Refining Sample Embeddings with Relation Prototypes to "
            "Enhance Continual Relation Extraction', as reported in the paper"
        ),
    ),
    MethodSpec("DP-CRE", "https://github.com/kg4sci/DP-CRE/"),
)


def list_methods() -> List[MethodSpec]:
    """Return all benchmarked CRE methods."""
    return list(_METHODS)


def _norm(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def get_method(name: str) -> MethodSpec:
    """Look up a method by name, ignoring case and separators (``RPCRE`` == ``RP-CRE``)."""
    for method in _METHODS:
        if _norm(method.name) == _norm(name):
            return method
    raise KeyError(f"Unknown CRE method: {name!r}")


