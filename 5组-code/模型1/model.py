"""模型1：单站单步 CycleNet/Linear。"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


DAY = pd.Timedelta(days=1)

EPOCH = pd.Timestamp("2014-01-01")

SHRINKAGE = .01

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


def predict(data, start, stop):
    from 数据 import load_nanping

    return forecast_fold(load_nanping(data), length=7, period=7, first=start, last=stop)
