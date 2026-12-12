"""Framework-agnostic helper for building an accuracy matrix during training."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from math import isfinite
from pathlib import Path

from ..metrics.continual_learning import ContinualLearningMetrics


class ContinualEvaluator:
    """Collect per-task scores at each learning checkpoint.

    Typical use inside a training loop::

        evaluator = ContinualEvaluator(number_of_tasks=3)
        for task_id, train_data in enumerate(tasks):
            train(model, train_data)
            evaluator.evaluate(task_id, lambda t: accuracy(model, test_sets[t]))
        print(evaluator.summary())

    Row ``i`` of the resulting matrix holds scores measured after learning task
    ``i``; column ``j`` is evaluation task ``j``. Cells that were not measured
    stay ``None``.
    """

    def __init__(
        self,
        number_of_tasks: int,
        baseline_accuracies: Iterable[float] | None = None,
        task_names: Sequence[str] | None = None,
    ) -> None:
        if number_of_tasks < 1:
            raise ValueError("number_of_tasks must be at least 1")
        if task_names is not None and len(task_names) != number_of_tasks:
            raise ValueError("Provide one task name per task")
        self.number_of_tasks = number_of_tasks
        self.baseline_accuracies = None if baseline_accuracies is None else list(baseline_accuracies)
        self.task_names = list(task_names) if task_names is not None else None
        self._matrix: list[list[float | None]] = [
            [None] * number_of_tasks for _ in range(number_of_tasks)
        ]

    def _check_index(self, value: int, name: str) -> None:
        if not 0 <= value < self.number_of_tasks:
            raise IndexError(f"{name} must be between 0 and {self.number_of_tasks - 1}")

    def record(self, checkpoint: int, task: int, score: float) -> None:
        """Store the score for evaluation ``task`` after learning ``checkpoint``."""
        self._check_index(checkpoint, "checkpoint")
        self._check_index(task, "task")
        score = float(score)
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Scores must be finite fractions between 0 and 1")
        self._matrix[checkpoint][task] = score

    def record_checkpoint(self, checkpoint: int, scores: Sequence[float | None]) -> None:
        """Store a full row of scores; ``None`` entries are skipped."""
        if len(scores) != self.number_of_tasks:
            raise ValueError("Provide one score per task")
        for task, score in enumerate(scores):
            if score is not None:
                self.record(checkpoint, task, score)

    def evaluate(
        self,
        checkpoint: int,
        evaluate_fn: Callable[[int], float],
        tasks: Iterable[int] | None = None,
    ) -> list[float]:
        """Call ``evaluate_fn(task)`` for each task and record the results.

        By default every task is evaluated, which also captures the
        pre-learning scores needed for forward transfer.
        """
        task_ids = range(self.number_of_tasks) if tasks is None else list(tasks)
        scores = []
        for task in task_ids:
            score = float(evaluate_fn(task))
            self.record(checkpoint, task, score)
            scores.append(score)
        return scores

    @property
    def matrix(self) -> list[list[float | None]]:
        """A copy of the accuracy matrix collected so far."""
        return [list(row) for row in self._matrix]

    def completed_checkpoints(self) -> int:
        """Number of leading checkpoints with every seen task recorded."""
        count = 0
        for checkpoint, row in enumerate(self._matrix):
            if any(score is None for score in row[: checkpoint + 1]):
                break
            count += 1
        return count

    def metrics(self) -> ContinualLearningMetrics:
        """Return a :class:`ContinualLearningMetrics` for the full matrix."""
        return ContinualLearningMetrics(self._matrix, baseline_accuracies=self.baseline_accuracies)

    def summary(self) -> dict[str, float | list[float] | None]:
        """Shortcut for ``self.metrics().summary()``."""
        return self.metrics().summary()

    def to_dict(self) -> dict:
        """Serialize the collected scores to a JSON-compatible mapping."""
        return {
            "number_of_tasks": self.number_of_tasks,
            "task_names": self.task_names,
            "baseline_accuracies": self.baseline_accuracies,
            "accuracies": self.matrix,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ContinualEvaluator":
        """Rebuild an evaluator from :meth:`to_dict` output."""
        evaluator = cls(
            data["number_of_tasks"],
            baseline_accuracies=data.get("baseline_accuracies"),
            task_names=data.get("task_names"),
        )
        for checkpoint, row in enumerate(data["accuracies"]):
            evaluator.record_checkpoint(checkpoint, row)
        return evaluator

    def save_json(self, path: str | Path) -> Path:
        """Write :meth:`to_dict` output to ``path``."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2))
        return destination

    @classmethod
    def load_json(cls, path: str | Path) -> "ContinualEvaluator":
        """Load an evaluator saved with :meth:`save_json`."""
        return cls.from_dict(json.loads(Path(path).read_text()))
