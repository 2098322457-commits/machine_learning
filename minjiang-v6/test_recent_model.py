"""Check the CycleNet gradient, lag alignment, and prediction at a live origin."""
import unittest

import numpy as np
import pandas as pd

from recent_model import CycleLinear, cycle_loss, forecast_fold, history_for


class CycleTests(unittest.TestCase):
    def test_missing_and_duplicate_observation_dates(self):
        dates = pd.date_range("2020-01-01", periods=6)
        flow = pd.Series(np.arange(6.), index=dates)
        target = dates[[4]]
        with self.assertRaisesRegex(ValueError, "Missing daily observation for 2020-01-03"):
            history_for(flow.drop(dates[2]), target, 2)
        with self.assertRaisesRegex(ValueError, "Duplicate observation dates"):
            history_for(pd.concat([flow, flow.iloc[[2]]]), target, 2)

    def test_unsorted_rows_cannot_put_future_flow_in_the_history_or_fit(self):
        dates = pd.date_range("2020-01-01", periods=18)
        flow = pd.Series(np.random.default_rng(6).uniform(10, 100, len(dates)), index=dates)
        unordered = flow.sample(frac=1, random_state=5)
        # Even with a future row between the two lags, use the two calendar days.
        mixed = flow.iloc[[2, 7, 3]]
        np.testing.assert_array_equal(history_for(mixed, dates[[4]], 2)[0], flow.iloc[2:4])
        expected = forecast_fold(flow, 2, 0, dates[12], dates[15])
        result = forecast_fold(unordered, 2, 0, dates[12], dates[15])
        pd.testing.assert_series_equal(result, expected)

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
