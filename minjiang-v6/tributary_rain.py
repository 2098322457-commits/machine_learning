"""Fixed rainfall-input ablation for the coursework tributary-disagreement ridge.

At the start of target day T, compare the published flow-only model with the
same model using four stations' 1- and 3-day rainfall totals ending at T-1.
A third arm adds a single wetness interaction: yesterday's four-station mean
rainfall times the square root of the mean 7-day total ending at T-2.
Input availability at midnight is a retrospective assumption.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fast_point import DATA, ROOT, V4
from tributary_agreement import PERIODS, TRIBUTARIES, design, fold, load_flow


ALPHA = 30.
STRENGTH = .1
STATIONS = ["nanping", *TRIBUTARIES]
DAY = pd.Timedelta(days=1)
TRAIN_START = "2014-02-01"


def daily_rain(hourly, first, last):
    """Require one finite nonnegative measurement per station and hour."""
    last_hour = pd.Timestamp(last) + DAY - pd.Timedelta(hours=1)
    rain = hourly.loc[(hourly.index >= first) & (hourly.index < pd.Timestamp(last) + DAY), STATIONS].sort_index()
    if not rain.index.equals(pd.date_range(first, last_hour, freq="h")):
        raise ValueError("Expected exactly 24 distinct hourly rainfall records per day")
    if not np.isfinite(rain).all().all() or (rain < 0).any().any():
        raise ValueError("Rainfall must be finite and nonnegative at every station")
    return rain.resample("D").sum(min_count=24)


def rain_features(daily):
    three_days = daily.rolling(3).sum()
    prior_week = daily.rolling(7).sum().shift(1)
    features = pd.concat([daily.add_prefix("rain_1d_"), three_days.add_prefix("rain_3d_")], axis=1)
    features["wetness_interaction"] = daily.mean(axis=1) * np.sqrt(prior_week.mean(axis=1, skipna=False))
    features.index = (features.index + DAY).rename("target_date")
    return features


def score(period, method, truth, predictions):
    # V4.metrics measures peaks at or above the observed 95th percentile of
    # the scoring period. Each separate year therefore has its own threshold.
    peak = truth >= np.quantile(truth, .95)
    return dict(period=period, method=method, alpha=ALPHA, strength=STRENGTH,
                n_peak=int(peak.sum()), **V4.metrics(truth, predictions))


def run(data, output):
    end = PERIODS["test_2022_23"][1]
    flow = load_flow(data, end)
    hourly = pd.read_csv(Path(data) / "openmeteo_hourly_precipitation.csv", usecols=["time", *STATIONS],
                         dtype={station: float for station in STATIONS})
    hourly["time"] = pd.to_datetime(hourly.time, errors="raise")
    daily = daily_rain(hourly.set_index("time"), flow.index.min(), pd.Timestamp(end) - DAY)
    dates = pd.date_range(TRAIN_START, end, name="target_date")
    flow_features = design(flow).loc[dates]
    rain = rain_features(daily).loc[dates]
    if not np.isfinite(rain).all().all():
        raise ValueError("Insufficient rainfall history for the fixed training and scoring dates")
    designs = {"flow_only": flow_features,
               "flow_rain": flow_features.join(rain.drop(columns="wetness_interaction")),
               "flow_rain_wetness": flow_features.join(rain)}
    periods = {"development_2019_20": [("2019-01-01", "2019-12-31"), ("2020-01-01", "2020-12-31")],
               **{name: [bounds] for name, bounds in PERIODS.items()}}
    rows = []
    for period, splits in periods.items():
        for name, x in designs.items():
            preds = pd.concat([fold(x, flow.nanping, start, stop, ALPHA, STRENGTH) for start, stop in splits])
            truth = flow.nanping.loc[preds.index]
            rows.append(score(period, name, truth, preds))
            if period == "test_2022_23":
                for year, yearly in preds.groupby(preds.index.year):
                    rows.append(score(f"test_{year}", name, truth.loc[yearly.index], yearly))
    summary = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "tributary_rain_metrics.csv", index=False, float_format="%.8f")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(run(args.data, args.output).to_string(index=False))
