"""Independent next-day mean-flow experiment at USGS 01463500, Trenton, NJ.

Data: https://waterdata.usgs.gov/monitoring-location/USGS-01463500/
Use an approved retrospective series; estimates marked ESTIMATED are retained.
All models are retrained in this basin. This does not evaluate zero-shot transfer.
Run: python minjiang-v6/extra_basin.py  (first run requires network access).
Run again with --suite classroom to reuse the Nanping-selected classroom settings.
"""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import warnings
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SITE = "USGS-01463500"
REFERENCE_SHA256 = "e542aaf12b20479512d51096c99a5c1531c8ec29d6f1066ba23c3f04a9fa81e0"
START, END = "2010-01-01", "2023-12-31"
SOURCE = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"
PARAMS = dict(f="csv", monitoring_location_id=SITE, parameter_code="00060",
              statistic_id="00003", time=f"{START}/{END}", limit=10000)
# User cache lives outside the Git checkout. No station observations are published.
DEFAULT_CACHE = Path.home() / ".cache/minjiang-course/usgs-01463500-2010-2023.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results/extra_basin.csv"
CLASSROOM_SETTINGS = {"ridge": 10, "svr-rbf": 3, "boosted-trees": 7,
                      "mlp-shallow": 24, "mlp-10layer": 24}
TRAIN_TO_PERIOD = [
    ("2019-01-01", "2019-12-31"), ("2020-01-01", "2020-12-31"),
    ("2021-01-01", "2021-12-31"), ("2022-01-01", "2023-12-31"),
]


def parse_source(content):
    raw = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    required = dict(monitoring_location_id=SITE, parameter_code="00060", statistic_id="00003",
                    unit_of_measure="ft^3/s", approval_status="Approved")
    for column, expected in required.items():
        if not raw[column].eq(expected).all():
            raise ValueError(f"Unexpected {column} in USGS response")
    raw.index = pd.to_datetime(raw.time, format="%Y-%m-%d")
    raw = raw.sort_index()
    calendar = pd.date_range(START, END)
    if raw.time_series_id.nunique() != 1 or not raw.index.equals(calendar):
        raise ValueError("Expected one daily-mean series with exactly one row per calendar day")
    flow = pd.to_numeric(raw.value, errors="raise") * (0.3048 ** 3)
    if not np.isfinite(flow).all() or (flow < 0).any():
        raise ValueError("Non-finite or negative discharge")
    # The API can reorder rows and update service metadata. Fingerprint the sorted
    # dates, original values and qualifier flags that determine this experiment.
    canonical = raw[["time", "value", "qualifier"]].to_csv(index=False, lineterminator="\n")
    flow.attrs.update(fingerprint=hashlib.sha256(canonical.encode()).hexdigest(),
                      estimated_days=int(raw.qualifier.str.contains("ESTIMATED", regex=False).sum()))
    if flow.attrs["fingerprint"] != REFERENCE_SHA256:
        warnings.warn("USGS observations differ from the archived experiment. "
                      "Compare dataset_sha256 before comparing scores.", stacklevel=2)
    return flow.rename("flow_m3s")


def load_flow(cache=DEFAULT_CACHE):
    cache = Path(cache)
    if cache.is_file():
        return parse_source(cache.read_bytes())
    request = Request(f"{SOURCE}?{urlencode(PARAMS)}", headers={"User-Agent": "Minjiang-course/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                content = response.read()
            break
        except (TimeoutError, URLError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    flow = parse_source(content)
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Publish the validated file atomically; an interrupted download cannot
    # masquerade as a complete offline cache on the next run.
    with NamedTemporaryFile(dir=cache.parent, delete=False) as temp:
        temp.write(content)
        path = Path(temp.name)
    try:
        path.replace(cache)
    finally:
        path.unlink(missing_ok=True)
    return flow


def features(flow):
    # Rows are indexed by the day being predicted. Shift before every aggregate.
    x = pd.DataFrame({f"lag_{k}": flow.shift(k) for k in (1, 2, 3, 4, 5, 6, 7, 14, 28)})
    past = x["lag_1"]
    for window in (3, 7, 14, 28):
        x[f"mean_{window}"] = past.rolling(window).mean()
    phase = 2 * np.pi * (flow.index.dayofyear - 1) / 365.25
    x["season_sin"], x["season_cos"] = np.sin(phase), np.cos(phase)
    return x.dropna()


def benchmark(flow, suite="baselines"):
    x = features(flow)
    residual = flow.loc[x.index] - x.lag_1
    output = []
    for start, end in TRAIN_TO_PERIOD:
        train = x.index < start
        test = x.loc[start:end]
        frame = pd.DataFrame({"actual": flow.loc[test.index], "persistence": test.lag_1})
        if suite == "classroom":
            from classroom_models import predict_fold

            # The Nanping development experiment fixed these hyperparameters.
            # Only fitted weights and the training-set scalers change with basin.
            for name, value in CLASSROOM_SETTINGS.items():
                frame[name] = predict_fold(x, flow.loc[x.index], name, value, start, end,
                                           previous_column="lag_1")
            output.append(frame)
            continue
        # Pre-specified settings; estimate all coefficients and scaling on the past.
        # Freeze the final fit on 2021-12-31 for the whole 2022-2023 test block.
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "boosted_trees": HistGradientBoostingRegressor(
                learning_rate=.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=1.0, early_stopping=False, random_state=2026),
        }
        for name, model in models.items():
            model.fit(x.loc[train], residual.loc[train])
            frame[name] = np.maximum(0, test.lag_1 + model.predict(test))
        output.append(frame)

    rows = []
    for period, frame in zip(("development_2019_20", "validation_2021", "test_2022_23"),
                             (pd.concat(output[:2]), output[2], output[3]), strict=True):
        high = frame.actual >= frame.actual.quantile(.95)
        for method in frame.columns.drop("actual"):
            err = frame[method] - frame.actual
            rows.append(dict(site=SITE, period=period, method=method, n=len(err),
                             rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(err.abs().mean()),
                             peak_n=int(high.sum()), peak_rmse=float(np.sqrt(np.mean(err[high] ** 2))),
                             dataset_sha256=flow.attrs["fingerprint"]))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("baselines", "classroom"), default="baselines")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help="Local USGS CSV cache; downloaded and validated when absent")
    parser.add_argument("--output", type=Path,
                        help="Aggregate metrics in m3/s; no observation rows")
    args = parser.parse_args()
    flow = load_flow(args.cache)
    with threadpool_limits(limits=1 if args.suite == "classroom" else 2):
        results = benchmark(flow, args.suite)
    out = args.output or (DEFAULT_OUTPUT if args.suite == "baselines"
                          else DEFAULT_OUTPUT.with_name("extra_classroom.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False, float_format="%.8f")
    print(f"{SITE} {START}..{END}: {len(flow)} approved daily means; "
          f"{flow.attrs['estimated_days']} flagged ESTIMATED. sha256={flow.attrs['fingerprint']}")
    print(results.drop(columns=["dataset_sha256"]).to_string(index=False))


if __name__ == "__main__":
    main()
