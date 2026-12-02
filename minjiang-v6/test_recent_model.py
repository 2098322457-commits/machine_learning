"""Check the CycleNet gradient, lag alignment, and prediction at a live origin."""
import unittest

import numpy as np
import pandas as pd

from recent_model import CycleLinear, cycle_loss, history_for


class CycleTests(unittest.TestCase):
    def test_all_parameters_against_finite_differences(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-02-20", periods=16)
        for length, period in [(8, 3), (3, 8)]:
            model = CycleLinear(length, period)
            history = rng.normal(size=(len(dates), length))
            targets = rng.normal(size=len(dates))
            params = rng.normal(size=length + 1 + period)
            phases = model.phases(dates)
            args = (history, targets, *phases, period)
            _, analytic = cycle_loss(params, *args)
            step = 1e-5
            perturbations = np.eye(len(params)) * step
            numeric = [(cycle_loss(params + delta, *args)[0] - cycle_loss(params - delta, *args)[0]) / (2 * step)
                       for delta in perturbations]
            np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-7)

    def test_target_day_is_never_an_input(self):
        dates = pd.date_range("2020-01-01", periods=100)
        values = np.arange(len(dates))
        series = pd.Series(150. + 20 * np.sin(values / 7) + values / 3, index=dates)
        target = dates[[90]]
        model = CycleLinear(7, 7).fit(series.iloc[:70])
        # In a real forecast the target observation does not exist yet.
        expected = model.predict(series.iloc[:90], target)
        changed = series.copy()
        changed.loc[target[0]:] = 1e7
        pd.testing.assert_series_equal(expected, model.predict(changed, target))
        np.testing.assert_array_equal(history_for(changed, target, 7)[0], series.iloc[83:90])
        with self.assertRaises(ValueError):
            model.predict(series.iloc[:89], target)


if __name__ == "__main__":
    unittest.main()
