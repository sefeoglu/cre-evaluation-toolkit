"""Memory sample selection (framework-free: NumPy and scikit-learn only)."""

from __future__ import annotations

import random
import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def kmeans_select(embeddings: Any, k: int, random_state: int = 0) -> list[int]:
    """Pick up to ``k`` representative rows of ``embeddings``.

    Runs k-means with ``min(k, n)`` clusters and returns, for each cluster, the
    index of the sample closest to its centroid. Indices are unique and sorted
    by cluster.
    """
    from sklearn.cluster import KMeans
    from sklearn.exceptions import ConvergenceWarning

    points = np.asarray(embeddings, dtype=float)
    if points.ndim != 2:
        raise ValueError("embeddings must be a 2-D array (samples x features)")
    n = len(points)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(range(n))
    with warnings.catch_warnings():
        # Fewer distinct points than k is handled below by skipping already-chosen samples.
        warnings.simplefilter("ignore", ConvergenceWarning)
        distances = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_transform(points)
    chosen: list[int] = []
    for cluster in range(k):
        for index in np.argsort(distances[:, cluster]):
            if int(index) not in chosen:  # duplicate points can share a nearest sample
                chosen.append(int(index))
                break
    return chosen


def select_memory(
    examples: Sequence[Mapping[str, Any]],
    per_label: int,
    *,
    embeddings: Any = None,
    label_key: str = "relation",
    labels: Sequence[str] | None = None,
    strategy: str = "kmeans",
    seed: int = 0,
) -> list[dict]:
    """Select up to ``per_label`` examples for each label.

    ``strategy="kmeans"`` needs one embedding row per example and picks
    cluster representatives within each label; ``strategy="random"`` samples
    uniformly. ``labels`` restricts selection to those labels (default: every
    label present). Labels with no examples are skipped.
    """
    if strategy not in ("kmeans", "random"):
        raise ValueError("strategy must be 'kmeans' or 'random'")
    if strategy == "kmeans":
        if embeddings is None:
            raise ValueError("strategy='kmeans' needs embeddings")
        embeddings = np.asarray(embeddings, dtype=float)
        if len(embeddings) != len(examples):
            raise ValueError("Provide one embedding per example")

    groups: dict[Any, list[int]] = defaultdict(list)
    for index, example in enumerate(examples):
        groups[example[label_key]].append(index)
    wanted = list(groups) if labels is None else [label for label in labels if label in groups]

    rng = random.Random(seed)
    selected: list[dict] = []
    for label in wanted:
        indices = groups[label]
        if strategy == "kmeans":
            picks = [indices[i] for i in kmeans_select(embeddings[indices], per_label, random_state=seed)]
        else:
            picks = rng.sample(indices, min(per_label, len(indices)))
        selected.extend(dict(examples[i]) for i in picks)
    return selected


class EpisodicMemory:
    """Stores selected examples from each learned task.

    ``samples()`` returns the memory accumulated so far, which is what gets
    replayed while learning the next task.
    """

    def __init__(self) -> None:
        self._tasks: dict[Any, list[dict]] = {}

    def add(self, task_id: Any, examples: Sequence[Mapping[str, Any]]) -> None:
        """Store (or replace) the memory for ``task_id``."""
        self._tasks[task_id] = [dict(example) for example in examples]

    def samples(self, tasks: Sequence[Any] | None = None) -> list[dict]:
        """All stored examples, or only those for ``tasks``."""
        keys = self._tasks if tasks is None else tasks
        return [dict(example) for key in keys for example in self._tasks.get(key, [])]

    @property
    def tasks(self) -> list[Any]:
        return list(self._tasks)

    def __len__(self) -> int:
        return sum(len(examples) for examples in self._tasks.values())

    def to_dict(self) -> dict:
        return {str(task): examples for task, examples in self._tasks.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Sequence[Mapping[str, Any]]]) -> "EpisodicMemory":
        memory = cls()
        for task, examples in data.items():
            memory.add(task, examples)
        return memory

    def save_json(self, path: Any) -> Any:
        from .data import write_json

        return write_json(self.to_dict(), path)

    @classmethod
    def load_json(cls, path: Any) -> "EpisodicMemory":
        from .data import read_json

        return cls.from_dict(read_json(path))


def mix_with_memory(
    current: Sequence[Mapping[str, Any]],
    memory: Sequence[Mapping[str, Any]],
    *,
    shuffle: bool = True,
    seed: int = 0,
) -> list[dict]:
    """Combine current-task examples with replayed memory examples."""
    combined = [dict(example) for example in current] + [dict(example) for example in memory]
    if shuffle:
        random.Random(seed).shuffle(combined)
    return combined


__all__ = ["kmeans_select", "select_memory", "EpisodicMemory", "mix_with_memory"]
