"""Run with python test_classroom_models.py. No data or external downloads needed."""
import unittest

import numpy as np
import pandas as pd

from classroom_models import make_model, predict_fold
from numpy_mlp import NumpyMLP


class ClassroomModelChecks(unittest.TestCase):
    def test_gradient_for_all_weights_and_biases(self):
        # Nonzero biases keep these sample activations away from ReLU's kink.
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(7, 3)), rng.normal(size=7)
        model = NumpyMLP(hidden=(4, 2), weight_decay=.03)
        model.initialize(x.shape[1])
        for b in model.biases:
            b[:] = rng.normal(size=b.shape)
        _, gradients = model.loss_gradients(x, y)
        eps = 1e-6
        for parameter, gradient in zip(model.weights + model.biases, gradients, strict=True):
            for idx in np.ndindex(parameter.shape):
                original = parameter[idx]
                parameter[idx] = original + eps
                hi = model.loss_gradients(x, y)[0]
                parameter[idx] = original - eps
                lo = model.loss_gradients(x, y)[0]
                parameter[idx] = original
                self.assertAlmostEqual(gradient[idx], (hi - lo) / (2 * eps), delta=1e-6)

    def test_ten_dense_layers_and_learning(self):
        x = np.random.default_rng(8).normal(size=(128, 4))
        y = x[:, 0] + .5 * x[:, 1]
        for model_name, expected_depth in [("mlp-shallow", 2), ("mlp-10layer", 10)]:
            model = make_model(model_name, 24)
            # The smoke test has only 128 samples, so use a smaller batch than the real folds.
            model.batch_size = 16
            model.fit(x, y)
            self.assertEqual(len(model.weights), expected_depth)
            self.assertLess(np.square(model.predict(x) - y).mean(), np.var(y) * .3)

    def test_future_labels_cannot_affect_predictions(self):
        index = pd.date_range("2018-12-01", periods=40)
        rng = np.random.default_rng(17)
        previous = rng.uniform(50, 250, len(index))
        x = pd.DataFrame({"q_nanping_lag0": previous, "rain": rng.normal(size=len(index))}, index=index)
        y = pd.Series(previous + 3 * x.rain, index=index)
        fold = ("2019-01-01", "2019-01-09")
        changed = y.copy()
        changed.loc[fold[0]:] = 987654321.
        for method, value in [("ridge", 1), ("svr-rbf", 3), ("boosted-trees", 7),
                              ("mlp-shallow", 24), ("mlp-10layer", 24)]:
            first = predict_fold(x, y, method, value, *fold)
            second = predict_fold(x, changed, method, value, *fold)
            pd.testing.assert_series_equal(first, second)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        unittest.main()
