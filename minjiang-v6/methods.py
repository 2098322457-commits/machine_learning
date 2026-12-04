"""Compare or run the two fitted regressors and their frozen equal-weight ensemble."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fast_point import DATA, V4, V4_DIR, component_forecasts, stable_v4


METHODS = {"model-1": "prior", "model-2": "local", "ensemble": "prediction"}
DEVELOPMENT = ("2019-01-01", "2020-12-31")
VALIDATION = ("2021-01-01", "2021-12-31")
TEST = ("2022-01-01", "2023-12-31")


def predict(method, data, work, start, stop):
    """Run one frozen method, returning predictions indexed by target date."""
    if method == "model-1":
        # 岭回归使用已知的上下游流量与降雨；误差校正只看过去已揭晓的预报误差。
        result = V4.prior.predict(data, work / "prior_results", start, stop)["prior"]
    elif method == "model-2":
        # candidate.predict_options 先用全局岭回归估计标准化涨落，再找训练期内状态最接近的
        # 450 天，对这些天的残差做按距离加权的局部回归。两个拟合环节都只使用起报前的标签。
        result = V4.candidate.locked_predict(data, work / "candidate_results", start, stop)
    elif method == "ensemble":
        # 复用第四版锁定的组合权重：前两种方法各占一半，自回归候选权重为零。
        result = stable_v4(data, start, stop, work / "results")
    else:
        raise ValueError(f"Unknown forecasting method: {method}")
    expected = pd.date_range(start, stop, name="target_date")
    if not result.index.equals(expected) or not np.isfinite(result).all():
        raise ValueError(f"{method} did not return a finite forecast for every target date")
    return result.rename_axis("target_date").rename(method)


def predict_all(data, work, start, stop):
    """Compute both coursework regressors and the frozen ensemble in one pass."""
    columns = list(METHODS.values())
    forecasts = component_forecasts(data, start, stop, work / "results", include=("prior", "local"))
    return forecasts[columns].set_axis(list(METHODS), axis="columns")


def benchmark(data, work, methods):
    """Recompute the common-date scores without selecting new parameters."""
    raw = pd.read_csv(data / "glofas_daily_discharge.csv",
                      usecols=["date", "station", "river_discharge_m3s"], parse_dates=["date"])
    flow = raw.loc[raw.station.eq("nanping")].set_index("date", verify_integrity=True).river_discharge_m3s
    if not flow.index.is_monotonic_increasing:
        raise ValueError("Nanping labels must be in chronological order")

    # The development predictions are from expanding-window fits. A fit on all of
    # 2019–2020 would use the target days themselves and give an optimistic score.
    development = pd.read_csv(work / "results" / "validation_oof.csv",
                              index_col="target_date", parse_dates=True).loc[DEVELOPMENT[0]:DEVELOPMENT[1]]
    if not development.index.equals(pd.date_range(*DEVELOPMENT)):
        raise ValueError("Development metrics require all 731 target dates")
    np.testing.assert_allclose(development.target, flow.loc[development.index], rtol=0, atol=1e-8)
    dev = development[[METHODS[m] for m in methods]].rename(columns={METHODS[m]: m for m in methods})
    validation, test = (
        predict_all(data, work, *period)[list(methods)] if set(methods) == set(METHODS)
        else pd.concat([predict(method, data, work, *period) for method in methods], axis=1)
        for period in (VALIDATION, TEST)
    )
    groups = [
        ("development_2019_20", dev), ("validation_2021", validation), ("test_2022_23", test),
        ("test_2022", test.loc["2022"]), ("test_2023", test.loc["2023"]),
    ]
    rows = []
    for period, frame in groups:
        if set(METHODS).issubset(frame.columns):
            np.testing.assert_allclose(frame["ensemble"], (frame["model-1"] + frame["model-2"]) / 2,
                                       rtol=0, atol=1e-7)
        actual = flow.loc[frame.index]
        high_days = int(actual.ge(actual.quantile(.95)).sum())
        for method in methods:
            # The percentile is recomputed within each reported period, on the same truth for all methods.
            score = V4.metrics(actual, frame[method])
            rows.append(dict(period=period, method=method, **score, high_flow_days=high_days))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("benchmark", "predict"))
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--work", type=Path, default=V4_DIR, help="Root of the frozen V4 artifacts")
    parser.add_argument("--date", help="Single prediction target date")
    parser.add_argument("--output", type=Path, help="Optional benchmark summary CSV destination")
    args = parser.parse_args()
    if args.action == "predict":
        if args.method == "all" or not args.date or args.output:
            parser.error("predict requires a single --method, a --date, and no --output")
        day = pd.to_datetime(args.date, format="%Y-%m-%d", errors="coerce")
        if pd.isna(day) or day < pd.Timestamp("2021-01-01"):
            parser.error("--date must be YYYY-MM-DD on or after 2021-01-01")
        # Preserve the anchored refit date even when the user requests only the final day.
        begin = VALIDATION[0] if day.year == 2021 else TEST[0]
        result = predict(args.method, args.data, args.work, begin, day)
        print(result.tail(1).to_csv(), end="")
        return
    if args.date:
        parser.error("--date is only used for predict")
    methods = tuple(METHODS) if args.method == "all" else (args.method,)
    scored = benchmark(args.data, args.work, methods)
    if args.output:
        scored.to_csv(args.output, index=False, float_format="%.8f")
    print(scored.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
