"""Compare a tributary-disagreement penalty with the same ridge model without it.

For standardized features X and the subset Z containing upstream changes, minimize
  ||delta_q - b - X w||² + alpha ||w||² + strength sum_i[d_i (Z_i w_up)²].
Here d is large when similarly sized tributaries rise and fall on the same day.
The last term discourages relying on a large net upstream correction in that
situation. This is a coursework model design; its usefulness is tested by ablation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fast_point import DATA, ROOT, V4


TRIBUTARIES = ["jianou", "shaowu", "sanming"]
PENALTIES = (1., 30., 150.)
STRENGTHS = (0., .01, .1, 1.)
PERIODS = {"validation_2021": ("2021-01-01", "2021-12-31"),
           "test_2022_23": ("2022-01-01", "2023-12-31")}


def load_flow(data, end):
    raw = pd.read_csv(Path(data) / "glofas_daily_discharge.csv", parse_dates=["date"])
    flow = raw.loc[raw.date <= end].pivot(index="date", columns="station", values="river_discharge_m3s")
    flow = flow[["nanping", *TRIBUTARIES]].sort_index().asfreq("D")
    if flow.empty or not np.isfinite(flow).all().all() or (flow < 0).any().any():
        raise ValueError("Expected complete nonnegative daily flow for Nanping and its three tributaries")
    return flow


def design(flow):
    """Rows first describe a completed observation day, then advance to its forecast date."""
    previous = flow.nanping
    stage = previous / (previous + 500)
    features = {"stage": stage}
    for station, level in flow.items():
        features[f"{station}_level"] = level
        features[f"{station}_stage_level"] = stage * level
        changes = level.diff()
        prefix = "up_change" if station in TRIBUTARIES else "local_change"
        for lag in range(4):
            change = changes.shift(lag)
            features[f"{prefix}_{station}_{lag}"] = change
            features[f"{prefix}_{station}_stage_{lag}"] = stage * change
        features[f"{prefix}_{station}_rise"] = changes.clip(lower=0)
    # A value near 1 means positive and negative upstream changes nearly cancel.
    # The +1 (m³/s) stabilizes very small flows. Three steady tributaries have d=0.
    changes = flow[TRIBUTARIES].diff()
    magnitude = changes.abs().sum(axis=1)
    disagreement = (magnitude - changes.sum(axis=1).abs()) / (1 + magnitude)
    frame = pd.DataFrame(features).dropna()
    frame["previous"] = previous.loc[frame.index]
    frame["disagreement"] = disagreement.loc[frame.index]
    frame.index = (frame.index + pd.Timedelta(days=1)).rename("target_date")
    return frame


def fit_predict(train, truth, forecast, alpha, strength):
    if train.index.max() >= forecast.index.min() or not train.index.equals(truth.index):
        raise ValueError("Training labels must align and end before the first prediction")
    cols = train.columns.drop(["previous", "disagreement"])
    scaler = StandardScaler().fit(train[cols])
    x = scaler.transform(train[cols])
    target = (truth - train.previous).to_numpy()
    # StandardScaler centers X. The unpenalized intercept is the mean training change.
    system = x.T @ x + alpha * np.eye(x.shape[1])
    upstream = np.flatnonzero(cols.str.startswith("up_change_"))
    z = x[:, upstream]
    # 每个训练日只对「上游变化项的合计贡献」施加额外惩罚。分歧越大，贡献越大时付出的代价越高。
    # strength=0 时这一块增量为零，便得到相同输入和岭系数下的消融基线。
    system[np.ix_(upstream, upstream)] += strength * (z.T @ (train.disagreement.to_numpy()[:, None] * z))
    w = np.linalg.solve(system, x.T @ (target - target.mean()))
    delta = target.mean() + scaler.transform(forecast[cols]) @ w
    return (forecast.previous + delta).clip(lower=0)


def fold(x, y, start, end, alpha, strength):
    dates = pd.date_range(start, end, name="target_date")
    trained = x.loc["2014-02-01":dates[0] - pd.Timedelta(days=1)]
    return fit_predict(trained, y.loc[trained.index], x.loc[dates], alpha, strength)


def run(data, output):
    # Only the earlier labels are loaded while selecting the two variants.
    history = load_flow(data, "2020-12-31")
    x, y = design(history), history.nanping
    scores = []
    for alpha in PENALTIES:
        for strength in STRENGTHS:
            preds = pd.concat([fold(x, y, f"{year}-01-01", f"{year}-12-31", alpha, strength)
                               for year in (2019, 2020)])
            scores.append(dict(alpha=alpha, strength=strength, **V4.metrics(y.loc[preds.index], preds)))
    grid = pd.DataFrame(scores)
    rows = []
    variants = {"ridge_ablation": grid[grid.strength == 0], "tributary_penalty": grid[grid.strength > 0]}
    locks = {name: options.loc[options.rmse.idxmin()] for name, options in variants.items()}
    for name, best in locks.items():
        rows.append(dict(period="development_2019_20", method=name, **best.to_dict()))
    for period, (start, end) in PERIODS.items():
        history = load_flow(data, end)
        x, y = design(history), history.nanping
        for name, best in locks.items():
            preds = fold(x, y, start, end, best.alpha, best.strength)
            rows.append(dict(period=period, method=name, alpha=best.alpha, strength=best.strength,
                             **V4.metrics(y.loc[preds.index], preds)))
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).astype({"n": int})
    grid.to_csv(output / "tributary_grid.csv", index=False, float_format="%.8f")
    summary.to_csv(output / "tributary_metrics.csv", index=False, float_format="%.8f")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(run(args.data, args.output).to_string(index=False))
