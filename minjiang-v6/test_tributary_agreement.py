"""Checks for forecast timing and the zero-penalty reference in the coursework variant."""

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tributary_agreement import TRIBUTARIES, design, fit_predict


class TributaryChecks(unittest.TestCase):
    def setUp(self):
        steps = np.random.default_rng(21).normal(0, 4, (120, 4)).cumsum(axis=0)
        self.flow = pd.DataFrame(100 + steps, index=pd.date_range("2018-01-01", periods=len(steps)),
                                 columns=["nanping", *TRIBUTARIES])

    def test_target_day_values_are_unavailable(self):
        cut = self.flow.index[-15]
        altered = self.flow.copy()
        altered.loc[cut:] += 1000
        pd.testing.assert_frame_equal(design(self.flow).loc[:cut], design(altered).loc[:cut])
        pd.testing.assert_frame_equal(design(self.flow.loc[:cut-pd.Timedelta(days=1)]), design(altered).loc[:cut])

    def test_zero_strength_matches_sklearn(self):
        x = design(self.flow).iloc[:-1]
        train, forecast = x.iloc[:-12], x.iloc[-12:]
        y = self.flow.nanping.loc[train.index]
        keep = train.columns.drop(["previous", "disagreement"])
        reference = make_pipeline(StandardScaler(), Ridge(alpha=30., solver="cholesky"))
        reference.fit(train[keep], y-train.previous)
        expected = (forecast.previous + reference.predict(forecast[keep])).clip(lower=0)
        np.testing.assert_allclose(fit_predict(train, y, forecast, 30., 0.), expected, atol=1e-9, rtol=0)

    def test_disagreement_for_same_and_opposite_directions(self):
        flow = self.flow.copy()
        flow.loc[:, TRIBUTARIES] = 100.
        flow.loc[flow.index[-2], TRIBUTARIES] = [103., 104., 107.]
        flow.loc[flow.index[-1], TRIBUTARIES] = [113., 94., 107.]
        d = design(flow).disagreement
        self.assertEqual(d.iloc[-2], 0.)
        self.assertAlmostEqual(d.iloc[-1], 20 / 21)


if __name__ == "__main__":
    unittest.main()
