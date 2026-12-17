"""Run with python test_classroom_models.py. No data or external downloads needed."""
import unittest

import numpy as np
import pandas as pd

from 模型3.model import predict_fold
from 模型3.network import NumpyMLP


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

    def test_future_labels_cannot_affect_predictions(self):
        index = pd.date_range("2018-12-01", periods=40)
        rng = np.random.default_rng(17)
        previous = rng.uniform(50, 250, len(index))
        x = pd.DataFrame({"q_nanping_lag0": previous, "rain": rng.normal(size=len(index))}, index=index)
        y = pd.Series(previous + 3 * x.rain, index=index)
        fold = ("2019-01-01", "2019-01-09")
        changed = y.copy()
        changed.loc[fold[0]:] = 987654321.
        first = predict_fold(x, y, *fold)
        second = predict_fold(x, changed, *fold)
        pd.testing.assert_series_equal(first, second)
