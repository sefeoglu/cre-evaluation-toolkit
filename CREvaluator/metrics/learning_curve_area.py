from collections.abc import Iterable

from ._metric_utils import mean, score_matrix


def _curves(curves: Iterable[Iterable[float]]) -> list[list[float]]:
	matrix = score_matrix(curves)
	if any(value is None or not 0 <= value <= 1 for row in matrix for value in row):
		raise ValueError("Curve accuracies must be between 0 and 1 and must not be None")
	return matrix


def learning_curve(curves: Iterable[Iterable[float]]) -> list[float]:
	"""Return ``Z_b``, the mean accuracy after the ``b``-th mini-batch of each task.

	``curves[i][b]`` is ``a_{i,b,i}``: the accuracy on task ``i`` measured after
	``b`` mini-batches of training on task ``i`` (``b = 0`` is before any
	training on it). Every task needs the same number of measurements. ``Z_b``
	is the mean of ``a_{i,b,i}`` over the ``T`` tasks (Chaudhry et al., 2019).
	"""
	matrix = _curves(curves)
	return [sum(task[b] for task in matrix) / len(matrix) for b in range(len(matrix[0]))]


def learning_curve_area(curves: Iterable[Iterable[float]], beta: int | None = None) -> float:
	"""Return the Learning Curve Area ``LCA_beta`` in [0, 1] (Chaudhry et al., 2019).

	``LCA_beta = 1 / (beta + 1) * sum_{b=0..beta} Z_b``, the discrete form of
	``1 / (beta + 1)`` times the area under the ``Z_b`` curve (see
	:func:`learning_curve` for the input layout). ``beta`` defaults to the last
	mini-batch; a smaller ``beta`` measures how fast the learner learns in its
	first mini-batches. A higher value means faster learning.
	"""
	z = learning_curve(curves)
	beta = len(z) - 1 if beta is None else beta
	if not 0 <= beta < len(z):
		raise ValueError(f"beta must be between 0 and {len(z) - 1}")
	return mean(z[: beta + 1], "learning curve")
