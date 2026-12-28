# Проверки лабораторной №3: контракты train-функций, подготовка данных,
# воспроизводимость сохранённых метрик и корректность графиков.
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    classification_metrics, compare_classical_models,
    train_linear_regression, train_logistic_classifier,
)
from run_experiments import build_inputs, run


class ManualGradientChecks(unittest.TestCase):
    """Первые шаги спуска, просчитанные вручную."""

    def test_linear_single_step(self):
        # w = 0 - 0.1 * (2/2)*(1*(-3)+2*(-5)) = 1.3; b = 0 - 0.1*2*(-4) = 0.8
        data = RegressionInput([[1], [2]], [3, 5], [[3]], [7], learning_rate=0.1, epochs=1)
        result = train_linear_regression(data)
        np.testing.assert_allclose(result.weights, [1.3])
        self.assertAlmostEqual(result.bias, 0.8)
        np.testing.assert_allclose(result.predictions, [4.7])
        np.testing.assert_allclose(result.loss_history, [(0.9 ** 2 + 1.6 ** 2) / 2])

    def test_linear_converges_to_true_coefficients(self):
        x = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        y = x @ [2.0, -3.0] + 4.0
        result = train_linear_regression(RegressionInput(x, y, x, y))
        np.testing.assert_allclose(result.weights, [2, -3], atol=1e-8)
        self.assertAlmostEqual(result.bias, 4)
        self.assertEqual(len(result.loss_history), 800)
        self.assertLess(result.loss_history[-1], 1e-12)

    def test_constant_target_zero_slope(self):
        result = train_linear_regression(RegressionInput([[0], [0]], [[7], [7]], [[0]], [7]))
        np.testing.assert_allclose(result.weights, [0])
        np.testing.assert_allclose(result.predictions, [7], atol=1e-8)

    def test_logistic_single_step(self):
        # r = [0.5, -0.5]; w = 0 - 0.2 * ((-0.5 - 0.5)/2) = 0.1; градиент bias = 0
        data = ClassificationInput([[-1], [1]], [0, 1], [[-1], [0], [1]], [0, 0, 1],
                                   learning_rate=0.2, epochs=1)
        result = train_logistic_classifier(data)
        np.testing.assert_allclose(result.weights, [0.1])
        self.assertAlmostEqual(result.bias, 0)
        np.testing.assert_allclose(result.probabilities,
                                   [1 / (1 + np.exp(0.1)), 0.5, 1 / (1 + np.exp(-0.1))])
        np.testing.assert_array_equal(result.predictions, [0, 1, 1])
        self.assertAlmostEqual(result.loss_history[0], float(np.log1p(np.exp(-0.1))))

    def test_logistic_separable_and_huge_logits(self):
        data = ClassificationInput([[-2], [-1], [1], [2]], [0, 0, 1, 1], [[-1e6], [1e6]], [0, 1])
        result = train_logistic_classifier(data)
        self.assertEqual(len(result.loss_history), data.epochs)
        self.assertTrue(np.isfinite(result.loss_history).all())
        self.assertLess(result.loss_history[-1], result.loss_history[0])
        np.testing.assert_allclose(result.probabilities, [0, 1])
        np.testing.assert_array_equal(result.predictions, [0, 1])

    def test_constant_class_probability_close_to_one(self):
        result = train_logistic_classifier(ClassificationInput([[0], [0]], [1, 1], [[0]], [1]))
        self.assertGreater(result.probabilities[0], 0.98)


class ContractChecks(unittest.TestCase):
    def test_history_length_matches_epochs(self):
        for cls, train_fn in ((RegressionInput, train_linear_regression),
                              (ClassificationInput, train_logistic_classifier)):
            with self.subTest(model=cls.__name__):
                result = train_fn(cls([[-1], [1]], [0, 1], [[0]], [0], epochs=37))
                self.assertEqual(len(result.loss_history), 37)

    def test_binary_predictions_are_integer_labels(self):
        result = train_logistic_classifier(
            ClassificationInput([[-1], [1]], [0, 1], [[-2], [-0.5], [0.5], [2]], [0, 0, 1, 1]))
        self.assertEqual(result.predictions.dtype.kind, "i")
        self.assertTrue(set(np.unique(result.predictions).tolist()) <= {0, 1})

    def test_test_labels_never_reach_training(self):
        for cls, train_fn in ((RegressionInput, train_linear_regression),
                              (ClassificationInput, train_logistic_classifier)):
            with self.subTest(model=cls.__name__):
                data = cls([[-1], [1]], [0, 1], [[0]], [0])
                clean, disturbed = train_fn(data), train_fn(replace(data, test_target=[999]))
                np.testing.assert_array_equal(clean.weights, disturbed.weights)
                self.assertEqual(clean.bias, disturbed.bias)
                self.assertEqual(clean.loss_history, disturbed.loss_history)

    def test_inputs_stay_untouched(self):
        x = np.array([[-1.0], [1.0]])
        y = np.array([0.0, 1.0])
        for cls, train_fn in ((RegressionInput, train_linear_regression),
                              (ClassificationInput, train_logistic_classifier)):
            train_fn(cls(x, y, x, y))
        np.testing.assert_array_equal(x, [[-1], [1]])
        np.testing.assert_array_equal(y, [0, 1])

    def test_bad_shapes_and_hyperparameters_rejected(self):
        base = RegressionInput([[0], [1]], [0, 1], [[0]], [0])
        broken = ({"train_target": [0]}, {"test_features": [[0, 1]]}, {"epochs": 0},
                  {"learning_rate": -1}, {"train_features": [[np.nan], [1]]})
        for changes in broken:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                train_linear_regression(replace(base, **changes))

    def test_non_binary_labels_rejected(self):
        with self.assertRaises(ValueError):
            train_logistic_classifier(ClassificationInput([[0], [1]], [0, 2], [[0]], [0]))

    def test_baselines_on_tiny_sample(self):
        result = compare_classical_models(
            ClassificationInput([[-2], [-1], [1], [2]], [0, 0, 1, 1], [[-1.5], [1.5]], [0, 1]))
        for metrics in asdict(result).values():
            for value in metrics.values():
                self.assertTrue(0 <= value <= 1)
        self.assertEqual(result.decision_tree.accuracy, 1)

    def test_auc_needs_both_test_classes(self):
        with self.assertRaisesRegex(ValueError, "ROC-AUC"):
            classification_metrics([1, 1], [1, 1], [0.7, 0.8])


class DatasetChecks(unittest.TestCase):
    def test_scaler_fitted_on_train_only(self):
        regression, classification = build_inputs()
        for data in (regression, classification):
            np.testing.assert_allclose(data.train_features.mean(axis=0), 0, atol=1e-12)
            self.assertFalse(np.allclose(data.test_features.mean(axis=0), 0, atol=1e-12))
        self.assertEqual((len(regression.train_target), len(regression.test_target)), (8000, 2000))
        self.assertEqual((len(classification.train_target), len(classification.test_target)), (800, 200))
        np.testing.assert_array_equal(np.bincount(classification.test_target.astype(int)), [60, 140])

    def test_saved_metrics_match_fresh_run_and_images_render(self):
        root = Path(__file__).resolve().parent
        expected = json.loads((root / "experiment_results.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            actual = run(directory, show=False)
            self.assertAlmostEqual(actual["linear_regression"]["test_mse"],
                                   expected["linear_regression"]["test_mse"], delta=1e-6)
            for model, metrics in expected["classification"].items():
                for metric, value in metrics.items():
                    self.assertAlmostEqual(actual["classification"][model][metric], value, delta=1e-6)
            for name in ("learning_curves.png", "roc_curves.png"):
                self.assertGreater((Path(directory) / name).stat().st_size, 1000)

    def test_generated_images_open_as_matrices(self):
        import matplotlib.pyplot as plt
        root = Path(__file__).resolve().parent
        for name, caption in [("learning_curves.png", "Training losses"),
                              ("roc_curves.png", "ROC curves")]:
            image = plt.imread(root / name)
            self.assertEqual(image.ndim, 3)
            figure, axis = plt.subplots(figsize=(10, 5))
            axis.imshow(image)
            axis.set_title(caption)
            axis.axis("off")
            figure.tight_layout()
        if "agg" != plt.get_backend().lower():
            plt.show()
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
