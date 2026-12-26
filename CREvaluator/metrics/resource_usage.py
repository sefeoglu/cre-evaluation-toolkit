"""Wall time, CPU, and GPU usage of a training or evaluation block."""

from __future__ import annotations

import logging
import sys
import threading
from time import perf_counter, process_time
from typing import Any

from .time_evaluator import time_evaluator

logger = logging.getLogger("CREvaluator.resources")

_MB = 1024 ** 2


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _psutil():
    try:
        import psutil
    except ImportError:
        return None
    return psutil


def _peak_rss_mb() -> float | None:
    """Peak resident memory of the whole process so far (not just the block), in MB."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / _MB if sys.platform == "darwin" else peak / 1024


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class ResourceMonitor:
    """Measure time, CPU use, and GPU use of the ``with`` block it wraps.

    ::

        with ResourceMonitor("train task 1") as monitor:
            train(model, data)
        print(monitor.report)

    The report (also available as ``monitor.report`` after the block) holds

    * ``seconds``: wall-clock time (GPU work is synchronised before it stops),
    * ``cpu_seconds`` and ``cpu_percent``: CPU time used by this process and
      its share of one core (above 100 when several threads run),
    * ``system_cpu_percent``: mean machine-wide CPU use while the block ran
      (needs ``psutil``, ``pip install "crevaluator[monitor]"``),
    * ``gpu_backend`` (``"cuda"``, ``"mps"``, or ``None``), ``gpu_memory_mb``
      (peak allocated on CUDA, allocated at exit on MPS), and
      ``gpu_utilization_percent`` (mean over samples; CUDA with ``pynvml``),
    * ``peak_rss_mb``: peak resident memory of the process so far.

    Values that cannot be measured on the machine are ``None``. The summary
    line is sent to the ``CREvaluator.resources`` logger at INFO level when
    ``log`` is true (enable it with ``logging.basicConfig(level=logging.INFO)``).
    Sampling runs in a background thread every ``interval`` seconds.
    """

    def __init__(self, name: str = "block", *, interval: float = 0.5, log: bool = True) -> None:
        self.name = name
        self.interval = interval
        self.log = log
        self.report: dict[str, Any] = {}

    def __enter__(self) -> "ResourceMonitor":
        torch = _torch()
        self._backend = None
        if torch is not None and torch.cuda.is_available():
            self._backend = "cuda"
            torch.cuda.reset_peak_memory_stats()
        elif torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._backend = "mps"
        self._psutil = _psutil()
        if self._psutil is not None:
            self._psutil.cpu_percent(None)  # prime the counter
        self._cpu_samples: list[float] = []
        self._gpu_samples: list[float] = []
        self._gpu_util = self._backend == "cuda"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self._cpu_start = process_time()
        self._start = perf_counter()
        return self

    def _sample(self) -> None:
        torch = _torch()
        while not self._stop.wait(self.interval):
            if self._psutil is not None:
                self._cpu_samples.append(self._psutil.cpu_percent(None))
            if self._gpu_util:
                try:
                    self._gpu_samples.append(float(torch.cuda.utilization()))
                except Exception:  # pynvml missing or no NVML access: stop trying
                    self._gpu_util = False

    def __exit__(self, *exc) -> None:
        torch = _torch()
        if self._backend == "cuda":
            torch.cuda.synchronize()
        elif self._backend == "mps":
            torch.mps.synchronize()
        seconds = time_evaluator(self._start)
        cpu_seconds = process_time() - self._cpu_start
        self._stop.set()
        self._thread.join()
        gpu_memory = None
        if self._backend == "cuda":
            gpu_memory = torch.cuda.max_memory_allocated() / _MB
        elif self._backend == "mps":
            gpu_memory = torch.mps.current_allocated_memory() / _MB
        self.report = {
            "name": self.name,
            "seconds": seconds,
            "cpu_seconds": cpu_seconds,
            "cpu_percent": 100 * cpu_seconds / seconds if seconds > 0 else None,
            "system_cpu_percent": _mean(self._cpu_samples),
            "gpu_backend": self._backend,
            "gpu_memory_mb": gpu_memory,
            "gpu_utilization_percent": _mean(self._gpu_samples),
            "peak_rss_mb": _peak_rss_mb(),
        }
        if self.log:
            logger.info(self.format())

    def format(self) -> str:
        """One-line summary of :attr:`report`."""
        r = self.report
        show = lambda value, unit, digits=1: "n/a" if value is None else f"{value:.{digits}f}{unit}"
        gpu = "gpu none" if r["gpu_backend"] is None else (
            f"gpu[{r['gpu_backend']}] mem {show(r['gpu_memory_mb'], ' MB', 0)} "
            f"util {show(r['gpu_utilization_percent'], '%', 0)}"
        )
        return (f"{r['name']}: {r['seconds']:.2f}s | cpu {show(r['cpu_percent'], '%', 0)} of one core "
                f"({r['cpu_seconds']:.2f}s), system {show(r['system_cpu_percent'], '%', 0)} | {gpu} "
                f"| peak rss {show(r['peak_rss_mb'], ' MB', 0)}")
