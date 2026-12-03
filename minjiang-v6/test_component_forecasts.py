"""Check branch reuse and the public point-forecast interface without training models."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from fast_point import V4, stable_v4
from methods import predict_all


class ComponentForecastTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        (self.work / "results").mkdir()
        self.lock = self.work / "results" / "frozen.json"
        self.dates = pd.date_range("2022-01-01", periods=2, name="target_date")
        self.prior = pd.Series([10., 20.], index=self.dates)
        self.local = pd.Series([6., 22.], index=self.dates)
        self.ar = pd.Series([5., 14.], index=self.dates)
        self.prior_call = self.enterContext(patch.object(V4.prior, "predict", return_value=self.prior.to_frame("prior")))
        self.local_call = self.enterContext(patch.object(V4.candidate, "locked_predict", return_value=self.local))
        self.ar_call = self.enterContext(patch.object(V4.ar_model, "locked_predict", return_value=self.ar))
        self.enterContext(patch.object(V4, "signatures", return_value={"config": "verified"}))

    def freeze(self, weights):
        self.lock.write_text(json.dumps({"component_signatures": {"config": "verified"}, "weights": weights}),
                             encoding="utf-8")

    def test_equal_weight_demo_branches_each_run_once(self):
        self.freeze({"prior": .5, "local": .5, "ar": 0})
        output = predict_all(self.work, self.work, self.dates[0], self.dates[-1])
        expected = pd.DataFrame({"model-1": self.prior, "model-2": self.local, "ensemble": [8., 21.]})
        pd.testing.assert_frame_equal(output, expected)
        self.prior_call.assert_called_once()
        self.local_call.assert_called_once()
        self.ar_call.assert_not_called()

    def test_requested_comparison_does_not_change_frozen_weights(self):
        self.freeze({"prior": 0, "local": .25, "ar": .75})
        start, stop = self.dates
        ensemble = stable_v4(self.work, start, stop, self.lock.parent)
        pd.testing.assert_series_equal(ensemble, (.25 * self.local + .75 * self.ar).rename("prediction"))
        self.prior_call.assert_not_called()
        all_methods = predict_all(self.work, self.work, start, stop)
        pd.testing.assert_series_equal(all_methods["ensemble"], ensemble.rename("ensemble"))
        pd.testing.assert_series_equal(all_methods["model-1"], self.prior.rename("model-1"))
        self.prior_call.assert_called_once()
