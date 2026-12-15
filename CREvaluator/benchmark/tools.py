"""Run the original implementations of benchmarked CRE methods from CREvaluator.

The source of RP-CRE, CRL, ACA, KIP-Framework and DP-CRE is vendored under
``CREvaluator/benchmark/_vendor`` (code only: datasets, figures, checkpoints
and embeddings are excluded; see ``_vendor/NOTICE.md``). Each method is run as
a subprocess in a scratch copy of its directory, with your ``data_dir`` linked
in. CEAR is GPL-3.0 and therefore not vendored; it is fetched on demand from
its pinned upstream commit instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .methods import MethodSpec, _norm, get_method, list_methods

VENDOR_ROOT = Path(__file__).parent / "_vendor"
PathLike = Union[str, os.PathLike]


def default_cache_dir() -> Path:
    """Cache location; override with ``CREVALUATOR_CACHE``."""
    env = os.environ.get("CREVALUATOR_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "crevaluator" / "benchmark"


@dataclass(frozen=True)
class CRETool:
    """A runnable CRE method: pinned upstream repo plus entry point."""

    name: str
    repo_url: str
    commit: str
    entry_point: str  # script path relative to the repo root
    workdir: str = "."  # directory (relative to repo root) to run in
    license: Optional[str] = None
    seed_flag: Optional[str] = None  # CLI flag for the seed, if supported
    vendor_dir: Optional[str] = None  # folder under _vendor/, if vendored

    @property
    def vendored(self) -> bool:
        return self.vendor_dir is not None

    @property
    def spec(self) -> MethodSpec:
        return get_method(self.name)

    def path(self, cache_dir: Optional[PathLike] = None) -> Path:
        """Source directory: the vendored copy, or the fetched clone."""
        if self.vendor_dir is not None:
            return VENDOR_ROOT / self.vendor_dir
        return Path(cache_dir or default_cache_dir()) / self.name

    def is_fetched(self, cache_dir: Optional[PathLike] = None) -> bool:
        if self.vendored:
            return self.path().is_dir()
        return (self.path(cache_dir) / ".git").is_dir()

    def fetch(self, cache_dir: Optional[PathLike] = None, update: bool = False) -> Path:
        """Clone the repository at the pinned commit (no-op if present)."""
        dest = self.path(cache_dir)
        if self.vendored or (self.is_fetched(cache_dir) and not update):
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest / ".git").is_dir():
            _git("init", "-q", str(dest))
            _git("-C", str(dest), "remote", "add", "origin", self.repo_url)
        _git("-C", str(dest), "fetch", "-q", "--depth", "1", "origin", self.commit)
        _git("-C", str(dest), "checkout", "-q", "FETCH_HEAD")
        return dest

    def command(
        self,
        args: Sequence[str] = (),
        seed: Optional[int] = None,
        cache_dir: Optional[PathLike] = None,
        python: str = sys.executable,
    ) -> List[str]:
        """Build the command line for this method (does not run it)."""
        cmd = [python, str(self.path(cache_dir) / self.workdir / self.entry_point)]
        cmd += list(args)
        if seed is not None:
            if self.seed_flag is None:
                raise ValueError(
                    f"{self.name} takes its seed from a config file, not a CLI flag"
                )
            cmd += [self.seed_flag, str(seed)]
        return cmd

    def run(
        self,
        args: Sequence[str] = (),
        seed: Optional[int] = None,
        data_dir: Optional[PathLike] = None,
        work_dir: Optional[PathLike] = None,
        cache_dir: Optional[PathLike] = None,
        fetch: bool = True,
        check: bool = True,
        **kwargs,
    ) -> subprocess.CompletedProcess:
        """Run the method in a scratch copy of its source tree.

        ``data_dir`` (datasets, BERT weights, ...) is symlinked into the copy
        as ``data/`` and ``datasets/`` so the relative paths the original
        scripts use keep working. Outputs are written under ``work_dir``.
        """
        if fetch:
            self.fetch(cache_dir)
        src = self.path(cache_dir)
        work = Path(work_dir) if work_dir else default_cache_dir() / "runs" / self.name
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(src, work, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        if data_dir is not None:
            for name in ("data", "datasets"):
                link = work / self.workdir / name
                if link.is_symlink() or link.exists():
                    shutil.rmtree(link) if link.is_dir() and not link.is_symlink() else link.unlink()
                link.symlink_to(Path(data_dir).resolve(), target_is_directory=True)
        cwd = work / self.workdir
        cmd = [sys.executable, self.entry_point, *args]
        if seed is not None:
            if self.seed_flag is None:
                raise ValueError(
                    f"{self.name} takes its seed from a config file, not a CLI flag"
                )
            cmd += [self.seed_flag, str(seed)]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(cwd)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}
        kwargs.setdefault("env", env)
        return subprocess.run(cmd, cwd=cwd, check=check, **kwargs)


def _git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


_TOOLS: Dict[str, CRETool] = {
    t.name: t
    for t in (
        CRETool("RP-CRE", "https://github.com/fd2014cl/RP-CRE",
                "210b3975bf5416343bd11323e9ca5026796b867e", "main.py", vendor_dir="rp_cre"),
        CRETool("CRL", "https://github.com/thuiar/CRL",
                "bcc06732b2ebcc3c8d4adaa5c838b7ce03e5df20", "run_continual.py",
                seed_flag="--seed", vendor_dir="crl"),
        CRETool("ACA", "https://github.com/Wangpeiyi9979/ACA",
                "898238415202d4bd6b7b555660b82732ab03483e", "main/rp_cre.py",
                seed_flag="--seed", vendor_dir="aca"),
        CRETool("KIP-Framework", "https://github.com/HITSZ-HLT/KIL-Frame",
                "78e2b4df3c8043960b8309c18fdb015aa31619d3", "KIP_frame.py",
                workdir=".", vendor_dir="kip_framework"),
        CRETool("CEAR", "https://github.com/nju-websoft/CEAR",
                "8a38336ca3a7ce8ddb073a4de36310d3603ca447", "main.py",
                license="GPL-3.0", seed_flag="--seed"),
        CRETool("DP-CRE", "https://github.com/kg4sci/DP-CRE",
                "a22c48db8f1c98044bf675c8f573d237bc990dcb", "main.py",
                seed_flag="--seed", vendor_dir="dp_cre"),
    )
}


def list_tools() -> List[CRETool]:
    """Runnable tools (CREST has no public repository and is excluded)."""
    return [_TOOLS[m.name] for m in list_methods() if m.name in _TOOLS]


def get_tool(name: str) -> CRETool:
    for key, tool in _TOOLS.items():
        if _norm(key) == _norm(name):
            return tool
    if any(_norm(m.name) == _norm(name) for m in list_methods()):
        raise KeyError(f"{name} has no public repository to fetch")
    raise KeyError(f"Unknown CRE method: {name!r}")


def fetch_all(cache_dir: Optional[PathLike] = None) -> Dict[str, Path]:
    """Fetch every available tool and return their local paths."""
    return {t.name: t.fetch(cache_dir) for t in list_tools()}
