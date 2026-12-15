import unittest


class VisualizationTests(unittest.TestCase):
    def test_visualization_exports_and_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from CREvaluator.metrics import ContinualLearningMetrics
        from CREvaluator.viz import (
            plot_accuracy_matrix,
            plot_average_accuracy_curve,
            plot_summary,
        )

        accuracies = [[0.8, 0.4], [0.6, 0.7]]
        metrics = ContinualLearningMetrics(accuracies)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        self.assertIs(plot_accuracy_matrix(accuracies, ax=axes[0]), axes[0])
        self.assertIs(plot_average_accuracy_curve(metrics, ax=axes[1]), axes[1])
        self.assertIs(plot_summary(metrics.summary(), ax=axes[2]), axes[2])
        plt.close(fig)

    def test_accuracy_matrix_rejects_non_square_rows(self):
        import matplotlib
        matplotlib.use("Agg")

        from CREvaluator.viz import plot_accuracy_matrix

        with self.assertRaisesRegex(ValueError, "square"):
            plot_accuracy_matrix([[0.8, 0.7], [0.6]])


    def test_new_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from CREvaluator.semantic_reliability import hallucination_report
        from CREvaluator.viz import plot_prediction_categories, plot_ranking_metrics, plot_reliability_diagram

        report = {"tail": {"filtered_mrr": 0.5, "filtered_hits@1": 0.4, "filtered_hits@3": 0.6, "filtered_hits@10": 0.9},
                  "head": {"filtered_mrr": 0.3, "filtered_hits@1": 0.2, "filtered_hits@3": 0.4, "filtered_hits@10": 0.7}}
        categories = hallucination_report(["a", "b"], ["a", "c"], schema=["a", "c"])
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        self.assertIs(plot_ranking_metrics(report, ax=axes[0]), axes[0])
        self.assertGreater(axes[0].get_ylim()[1], 1.0)  # headroom: bars at 1.0 must not sit under the legend
        self.assertIs(plot_reliability_diagram([0.9, 0.2, 0.6], [1, 0, 1], ax=axes[1]), axes[1])
        self.assertIs(plot_prediction_categories(categories, ax=axes[2]), axes[2])
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
