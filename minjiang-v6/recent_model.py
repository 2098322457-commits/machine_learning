"""CycleNet/Linear (Lin et al., NeurIPS 2024), a one-day river-flow experiment.

Paper: https://proceedings.neurips.cc/paper_files/paper/2024/hash/bfe7998398779dde03cad7a73b1f81b6-Abstract-Conference.html
Authors' implementation: https://github.com/ACAT-SCUT/CycleNet/blob/main/models/CycleNet.py

The learnable cycle and the linear residual forecast follow the paper's linear
variant, with instance normalization switched off. For this small daily series
we use a single channel, one-step output, training-fold standardization, and
full-batch L-BFGS with mild shrinkage on the cycle rather than minibatch Adam.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from fast_point import DATA, ROOT, V4

DAY = pd.Timedelta(days=1)
EPOCH = pd.Timestamp("2014-01-01")
LENGTHS = (7, 28)
PERIODS = (7, 365)
SHRINKAGE = .01


def load_nanping(data):
    raw = pd.read_csv(data / "glofas_daily_discharge.csv", parse_dates=["date"])
    return raw.loc[raw.station.eq("nanping")].set_index("date", verify_integrity=True).river_discharge_m3s.sort_index()


def history_for(series, dates, length):
    """Index only the L days ending the day before each target, even for live inference."""
    # 每一行对应一个目标日 T。按日历抓取 T-L 至 T-1；少一天就报错，不能用下一行补位。
    if series.index.has_duplicates:
        raise ValueError("Duplicate observation dates in forecast history")
    columns = []
    for lag in range(length, 0, -1):
        needed = dates - lag * DAY
        positions = series.index.get_indexer(needed)
        missing = positions < 0
        if missing.any():
            raise ValueError(f"Missing daily observation for {needed[missing][0].date()}")
        columns.append(positions)
    return series.to_numpy()[np.column_stack(columns)]


def cycle_loss(params, history, target, output_phase, history_phase, period):
    length = history.shape[1]
    weights, bias, cycle = params[:length], params[length], params[length + 1:]
    # 周期表和线性权重一起训练。先扣除每个历史日的周期值，预测剩余量，再加回目标日的周期值。
    residual_history = history - cycle[history_phase]
    error = residual_history @ weights + bias + cycle[output_phase] - target
    loss = np.mean(error**2) + SHRINKAGE * np.mean(cycle**2)
    derivative = (2 / len(error)) * error
    # Each example contributes to its target phase and to every phase in its context.
    # Aggregate by target phase before shifting to avoid an N x L gradient array.
    by_phase = np.bincount(output_phase, weights=derivative, minlength=period)
    cycle_grad = by_phase + (2 * SHRINKAGE / period) * cycle
    for j, weight in enumerate(weights):
        cycle_grad -= weight * np.roll(by_phase, j - length)
    gradient = np.r_[residual_history.T @ derivative, derivative.sum(), cycle_grad]
    return loss, gradient


class CycleLinear:
    """Use period=0 for the same linear backbone with the cycle removed."""

    def __init__(self, length, period):
        self.length = length
        self.period = period

    def phases(self, dates):
        output = ((dates - EPOCH).days.to_numpy() % self.period).astype(int)
        history = (output[:, None] + np.arange(-self.length, 0)) % self.period
        return output, history

    def fit(self, past):
        past = past.sort_index()
        dates = past.index[self.length:]
        if not len(dates):
            raise ValueError("Training series shorter than context length")
        # Only the series ending before the first forecast date is handed to fit.
        self.mean = past.mean()
        self.scale = max(float(past.std(ddof=0)), 1e-8)
        standardized = (past - self.mean) / self.scale
        history = history_for(standardized, dates, self.length)
        target = standardized.loc[dates].to_numpy()
        design = np.column_stack([history, np.ones(len(target))])
        initial = np.linalg.lstsq(design, target, rcond=None)[0]
        self.iterations = 0
        if self.period:
            output_phase, history_phase = self.phases(dates)
            result = minimize(cycle_loss, np.r_[initial, np.zeros(self.period)],
                              args=(history, target, output_phase, history_phase, self.period),
                              method="L-BFGS-B", jac=True, options={"maxiter": 1500, "ftol": 1e-9})
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f"CycleNet optimization failed: {result.message}")
            self.iterations = result.nit
            self.weights = result.x[:self.length]
            self.bias = result.x[self.length]
            self.cycle = result.x[self.length + 1:]
        else:
            self.weights, self.bias = initial[:-1], initial[-1]
        return self

    def predict(self, series, dates):
        history = (history_for(series, dates, self.length) - self.mean) / self.scale
        if self.period:
            output_phase, history_phase = self.phases(dates)
            projection = (history - self.cycle[history_phase]) @ self.weights + self.bias + self.cycle[output_phase]
        else:
            projection = history @ self.weights + self.bias
        # All river-flow forecasts in this experiment have the same physical lower bound.
        return pd.Series(np.maximum(0, projection * self.scale + self.mean), index=dates)


def forecast_fold(series, length, period, first, last):
    dates = pd.date_range(first, last)
    model = CycleLinear(length, period).fit(series.loc[series.index < dates[0]])
    return model.predict(series.loc[series.index < dates[-1]], dates)


def benchmark(flow):
    if not flow.index.equals(pd.date_range(flow.index.min(), flow.index.max())):
        raise ValueError("Expected a continuous daily series with unique dates")
    if not np.isfinite(flow).all() or (flow < 0).any():
        raise ValueError("Missing or invalid flow")
    trials, development = [], {}
    early = flow.loc[:"2020-12-31"]  # Selection cannot access validation or test observations.
    for length in LENGTHS:
        for period in PERIODS:
            forecasts = pd.concat([forecast_fold(early, length, period, f"{year}-01-01", f"{year}-12-31")
                                   for year in (2019, 2020)])
            score = V4.metrics(early.loc[forecasts.index], forecasts)
            trials.append(dict(length=length, cycle_days=period, **score))
            development[length, period] = forecasts
    best = min(trials, key=lambda row: row["rmse"])
    length, cycle = best["length"], best["cycle_days"]
    scores = []
    for name, period in [("CycleNet/Linear", cycle), ("Linear without cycle", 0)]:
        if period:
            dev = development[length, period]
        else:
            dev = pd.concat([forecast_fold(early, length, 0, f"{y}-01-01", f"{y}-12-31") for y in (2019, 2020)])
        val = forecast_fold(flow, length, period, "2021-01-01", "2021-12-31")
        test = forecast_fold(flow, length, period, "2022-01-01", "2023-12-31")
        for split, pred in [("development_2019_20", dev), ("validation_2021", val),
                            ("test_2022_23", test), ("test_2022", test.loc["2022"]), ("test_2023", test.loc["2023"])]:
            truth = flow.loc[pred.index]
            scores.append(dict(period=split, method=name, length=length, cycle_days=period,
                               **V4.metrics(truth, pred), high_flow_days=int(truth.ge(truth.quantile(.95)).sum())))
    return pd.DataFrame(scores), pd.DataFrame(trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["nanping", "usgs"], default="nanping",
                        help="Choose a basin. The first USGS run fetches its public daily series.")
    parser.add_argument("--data", type=Path, help="GloFAS directory or local USGS source CSV")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.dataset == "nanping":
        flow = load_nanping(args.data or DATA)
    else:
        from extra_basin import DEFAULT_CACHE, load_flow
        flow = load_flow(args.data or DEFAULT_CACHE)
    scores, trials = benchmark(flow)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output_dir / f"recent_{args.dataset}.csv", index=False, float_format="%.8f")
    trials.to_csv(args.output_dir / f"recent_{args.dataset}_selection.csv", index=False, float_format="%.8f")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
