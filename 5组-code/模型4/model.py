"""模型4：全局岭回归加相似历史日的局部残差校正。"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


DAY = pd.Timedelta(days=1)

SITES = ["nanping","jianou","sanming","shaowu","shuikou_dam"]

BASINS = {"jianxi":["pucheng","wuyishan","jianou","jianyang"],
          "futun":["shaowu","guangze","taining","jiangle"],
          "shaxi":["sanming","yongan","youxi"],"main":["nanping"]}

def inputs(data, end):
    """All returned rows use readings through their source day, inclusive."""
    end = pd.Timestamp(end).normalize()
    flow = pd.read_csv(Path(data)/"glofas_daily_discharge.csv",parse_dates=["date"])
    flow = flow.loc[flow.date<=end].pivot(index="date",columns="station",values="river_discharge_m3s")
    flow = flow.sort_index().asfreq("D")
    raw = pd.read_csv(Path(data)/"openmeteo_hourly_precipitation.csv",parse_dates=["time"],index_col="time")
    rain = raw.loc[raw.index<end+DAY].sort_index().asfreq("h")
    q = flow.nanping
    scale = 75+.55*q+.45*q.rolling(4).mean()
    state, driver, gating = {}, {}, {}
    for site in SITES:
        s = flow[site]
        recent = s.rolling(5).mean()
        state[site+"_rise"] = np.log((s+20)/(recent+20))
        state[site+"_rate"] = np.log((s+20)/(s.shift(1)+20))
        state[site+"_mix"] = np.log((s+50)/(q+100))
        driver[site+"_level"] = s/scale
        for lag in (0,1,2,3):
            driver[f"{site}_delta{lag}"] = s.diff().shift(lag)/scale
        gating[site+"_rise"] = s/(s+recent+15)
    state["stage"] = np.log(scale)
    state["antecedent"] = np.log((q.rolling(14).mean()+100)/(q+100))
    gating["stage"] = q/(q+600)
    local_rain = {}
    for basin,sites in BASINS.items():
        h = rain[sites].mean(axis=1,skipna=False)
        daily = h.resample("D").sum(min_count=24)
        wet = daily.rolling(10).mean().shift(1)
        state[basin+"_rain"] = np.log1p(daily)
        state[basin+"_wet"] = np.log1p(wet)
        for lag in (0,1,2):
            driver[f"{basin}_rain{lag}"] = daily.shift(lag)/scale
        for start in (0,6,12,18):
            segment = h[(h.index.hour//6)*6==start].resample("D").sum(min_count=6)
            driver[f"{basin}_hours{start}"] = segment/scale
        local_rain[basin] = daily*wet/(5+wet)/scale
    state, driver = pd.DataFrame(state),pd.DataFrame(driver)
    # Cubic Bernstein bases allow the global routing slopes to vary smoothly
    # with stage and with the rising/falling phase of each river hydrograph.
    interactions = {}
    core = [c for c in driver if c.endswith(("_level","_delta0","_delta1","_rain0"))]
    for key,u in gating.items():
        for degree,b in enumerate([3*u*(1-u)**2,3*u**2*(1-u),u**3],start=1):
            for col in core:
                interactions[f"{key}_basis{degree}_{col}"] = b*driver[col]
    full = pd.concat([driver,state,pd.DataFrame(local_rain).add_prefix("runoff_"),
                      pd.DataFrame(interactions)],axis=1)
    local = driver[[c for c in driver if c.endswith(("_level","_delta0","_delta1","_rain0","_rain1"))]]
    return full, local, state, scale, q

def predict_local(tables, train, evaluate, y):
    """用全局回归拟合涨落，再用训练日的残差作局部修正。"""
    full, local, state, scale, q = tables
    state_scaler = StandardScaler().fit(state[train])
    local_scaler = StandardScaler().fit(local[train])
    x_local = local_scaler.transform(local[train])
    x_query = local_scaler.transform(local[evaluate])
    # 适度降低雨量状态在距离中的权重，保留流量与涨落形态的影响。
    state_weights = np.array([0.45 if c.endswith(("_rain", "_wet")) else 1 for c in state])
    distances = cdist(state_scaler.transform(state[evaluate]) * state_weights,
                      state_scaler.transform(state[train]) * state_weights, "sqeuclidean")
    neighbor = np.argsort(distances, axis=1)[:, :450]
    response = ((y[train] - q[train]) / scale[train]).to_numpy()
    weights = (scale[train] / scale[train].mean()).to_numpy() ** 1.5
    weights /= weights.mean()
    normal = StandardScaler().fit(full[train],sample_weight=weights)
    x_fit = normal.transform(full[train])
    x_forecast = normal.transform(full[evaluate])
    global_fit = Ridge(alpha=100.0, solver="cholesky").fit(x_fit, response, sample_weight=weights)
    center = global_fit.predict(x_forecast)
    residual = response - global_fit.predict(x_fit)
    correction = np.empty(len(center))
    for i, index in enumerate(neighbor):
        distance = distances[i, index]
        w = np.exp(-2 * distance / (distance[-1] + 1e-10))
        w /= w.sum()
        x, z = x_local[index], residual[index]
        mean_x, mean_z = w @ x, w @ z
        centered = x - mean_x
        weighted = centered.T * w
        matrix = weighted @ centered
        matrix.flat[::len(mean_x) + 1] += 0.3
        slope = solve(matrix, weighted @ (z - mean_z), assume_a="pos", check_finite=False)
        correction[i] = mean_z + (x_query[i] - mean_x) @ slope
    return (q[evaluate] + scale[evaluate] * (center + correction)).clip(lower=0)

def predict(data, start, stop, delay_days=0):
    """Fit once before start, returning predictions indexed by target dates."""
    start,stop = pd.Timestamp(start),pd.Timestamp(stop)
    if stop<start or not isinstance(delay_days,int) or delay_days<0:
        raise ValueError("Invalid target dates or source delay")
    h = 1+delay_days
    if start - h * DAY < pd.Timestamp("2020-12-31"):
        raise ValueError("The final parameters were selected through 2020-12-31")
    tables = inputs(data,stop-h*DAY)
    full,_,_,_,q = tables
    day = q.index + h*DAY
    y = q.shift(-h)
    good = full.notna().all(axis=1)
    train = good & y.notna() & (day>=pd.Timestamp("2014-02-01")) & (day<=start-h*DAY)
    ev = (day>=start)&(day<=stop)
    if not good[ev].all() or not day[ev].equals(pd.date_range(start,stop,freq="D")):
        raise ValueError("Incomplete forecasting inputs")
    pred = predict_local(tables, train, ev, y)
    pred.index += h*DAY
    return pred.rename_axis("target_date").rename("prediction")
