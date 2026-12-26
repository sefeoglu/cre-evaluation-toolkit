import unittest

from CREvaluator.metrics.learning_curve_area import learning_curve, learning_curve_area


class LearningCurveAreaTests(unittest.TestCase):
    curves = [[0.1, 0.5, 0.8], [0.3, 0.7, 1.0]]  # curves[i][b]

    def test_z_is_mean_over_tasks_per_minibatch(self):
        z = learning_curve(self.curves)
        for got, want in zip(z, [0.2, 0.6, 0.9]):
            self.assertAlmostEqual(got, want)

    def test_lca_is_mean_of_z(self):
        self.assertAlmostEqual(learning_curve_area(self.curves), (0.2 + 0.6 + 0.9) / 3)

    def test_beta_limits_the_window(self):
        self.assertAlmostEqual(learning_curve_area(self.curves, beta=0), 0.2)
        self.assertAlmostEqual(learning_curve_area(self.curves, beta=1), 0.4)

    def test_perfect_and_zero_learners(self):
        self.assertEqual(learning_curve_area([[1.0, 1.0], [1.0, 1.0]]), 1.0)
        self.assertEqual(learning_curve_area([[0.0, 0.0]]), 0.0)

    def test_faster_learner_has_larger_lca(self):
        fast, slow = [[0.2, 0.9, 0.9]], [[0.2, 0.3, 0.9]]
        self.assertGreater(learning_curve_area(fast), learning_curve_area(slow))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            learning_curve_area([[0.1, 0.5], [0.2]])       # unequal lengths
        with self.assertRaises(ValueError):
            learning_curve_area([[0.1, 1.5]])              # not a fraction
        with self.assertRaises(ValueError):
            learning_curve_area([[0.1, None]])
        with self.assertRaises(ValueError):
            learning_curve_area(self.curves, beta=3)
        with self.assertRaises(ValueError):
            learning_curve_area([])


if __name__ == "__main__":
    unittest.main()
