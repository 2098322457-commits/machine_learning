"""模型2：对支流涨落相互抵消的训练日增加岭回归惩罚。"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


TRIBUTARIES = ["jianou", "shaowu", "sanming"]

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


def predict(data, start, stop):
    # 预测最后一天也只需要前一天的观测。训练标签由 fold 截至首个目标日前一天。
    flow = load_flow(data, pd.Timestamp(stop) - pd.Timedelta(days=1))
    return fold(design(flow), flow.nanping, start, stop, alpha=30.0, strength=0.1)
