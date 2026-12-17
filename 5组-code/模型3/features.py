"""构造模型3所用水文特征，每行对齐到次日目标。"""
from pathlib import Path

import numpy as np
import pandas as pd


BASINS = {"jianxi":["jianyang","jianou","pucheng","wuyishan"],
          "futunxi":["shaowu","guangze","taining","jiangle"],
          "shaxi":["sanming","yongan","youxi"], "ganliu":["nanping"]}

def load_hours(data, variable, stop):
    f = pd.read_csv(data / f"openmeteo_hourly_{variable}.csv", index_col="time", parse_dates=["time"])
    if f.index.has_duplicates:
        raise ValueError(f"Duplicate timestamps in {variable}")
    return f.sort_index().loc[:stop].asfreq("h")

def make_features(q, rain, weather):
    # 每行开始于观测日，以降雨、流量及气象的历史窗口构造输入。
    totals = rain.resample("D").sum(min_count=24)
    series = {basin:totals[names].mean(axis=1) for basin,names in BASINS.items()}
    series["basin"] = totals.mean(axis=1)
    base = {}
    for basin,s in series.items():
        name = "rain_"+basin
        base[name] = s
        for lag in range(1,8):
            base[f"{name}_lag{lag}"] = s.shift(lag)
        for w in (3,7,30):
            base[f"{name}_sum{w}"] = s.rolling(w).sum()
            base[f"{name}_sum{w}_lag1"] = s.rolling(w).sum().shift(1)
    for var,s in weather.items():
        mean = s.resample("D").mean()
        base[f"met_{var}"] = mean
        base[f"met_{var}_lag1"] = mean.shift(1)
    for site in sorted(q):
        for lag in range(4):
            base[f"q_{site}_lag{lag}"] = q[site].shift(lag)
    x = pd.DataFrame(base)
    x["doy_sin"] = np.sin(2*np.pi*x.index.dayofyear/365.25)
    x["doy_cos"] = np.cos(2*np.pi*x.index.dayofyear/365.25)
    x["month"] = x.index.month
    x["is_flood_season"] = x.index.month.isin(range(4,10)).astype(int)
    return x


def load_features(data, stop):
    data = Path(data)
    issue_end = pd.Timestamp(stop) - pd.Timedelta(seconds=1)
    raw = pd.read_csv(data / "glofas_daily_discharge.csv", parse_dates=["date"])
    flow = raw.pivot(index="date", columns="station", values="river_discharge_m3s").sort_index()
    rain = load_hours(data, "precipitation", issue_end)
    weather = {var.split("_")[0]: load_hours(data, var, issue_end).mean(axis=1)
               for var in ("temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m")}
    features = make_features(flow.loc[:issue_end].asfreq("D"), rain, weather).dropna()
    features.index += pd.Timedelta(days=1)
    # 模拟预报允许最后一天尚无标签。训练段和打分段分别检查必要标签。
    labels = flow.nanping.reindex(features.index)
    return features, labels
