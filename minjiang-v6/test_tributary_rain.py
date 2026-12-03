"""Check rainfall availability, antecedent windows and complete station-day totals."""

import unittest

import numpy as np
import pandas as pd

from tributary_rain import DAY, STATIONS, daily_rain, rain_features


class RainChecks(unittest.TestCase):
    def setUp(self):
        hours = pd.date_range("2014-01-01", periods=12 * 24, freq="h")
        self.hourly = pd.DataFrame(np.arange(len(hours) * 4).reshape(-1, 4), index=hours,
                                   columns=STATIONS, dtype=float)
        self.first = hours[0]
        self.last = hours[-1].normalize()

    def test_feature_windows_and_cutoff(self):
        daily = daily_rain(self.hourly, self.first, self.last)
        cut = self.last - DAY
        original = rain_features(daily)
        expected_day = self.hourly.loc[cut-DAY:cut-pd.Timedelta(hours=1)].sum()
        expected_three = self.hourly.loc[cut-3*DAY:cut-pd.Timedelta(hours=1)].sum()
        prior = self.hourly.loc[cut-8*DAY:cut-DAY-pd.Timedelta(hours=1)].sum().mean()
        row = original.loc[cut]
        np.testing.assert_array_equal(row.filter(like="rain_1d_"), expected_day)
        np.testing.assert_array_equal(row.filter(like="rain_3d_"), expected_three)
        self.assertAlmostEqual(row.wetness_interaction, expected_day.mean() * np.sqrt(prior))
        altered = self.hourly.copy()
        altered.loc[cut:] += 1000
        changed = rain_features(daily_rain(altered, self.first, self.last))
        pd.testing.assert_frame_equal(original.loc[:cut], changed.loc[:cut])
        self.assertNotEqual(original.loc[cut+DAY, "rain_1d_nanping"], changed.loc[cut+DAY, "rain_1d_nanping"])
        truncated = rain_features(daily_rain(self.hourly.loc[:cut-pd.Timedelta(hours=1)], self.first, cut-DAY))
        pd.testing.assert_frame_equal(original.loc[:cut], truncated)

    def test_missing_duplicate_or_off_hour_timestamp_rejected(self):
        for hour in (self.hourly.index[0], self.hourly.index[42], self.hourly.index[-1]):
            with self.subTest(hour=hour), self.assertRaises(ValueError):
                daily_rain(self.hourly.drop(hour), self.first, self.last)
        duplicate = pd.concat([self.hourly, self.hourly.iloc[[100]]])
        off_hour = self.hourly.rename(index={self.hourly.index[25]: self.hourly.index[25] + pd.Timedelta(minutes=2)})
        for malformed in (duplicate, off_hour):
            with self.assertRaises(ValueError):
                daily_rain(malformed, self.first, self.last)

    def test_invalid_station_value_rejected(self):
        for value in (np.nan, -1., np.inf):
            altered = self.hourly.copy()
            altered.iloc[34, 1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                daily_rain(altered, self.first, self.last)


if __name__ == "__main__":
    unittest.main()
