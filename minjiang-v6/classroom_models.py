"""Four regression families on the team's common features and V4 evaluation dates.

Run python classroom_models.py to reproduce the two aggregate result files.
mlp-shallow and mlp-10layer count as one algorithm family, evaluated at two depths.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from fast_point import DATA, V4
from numpy_mlp import NumpyMLP


ROOT = Path(__file__).resolve().parent
GRID = {
    "ridge": {"alpha": (1, 10, 100)},
    "svr-rbf": {"C": (3, 15, 50)},
    "boosted-trees": {"max_leaf_nodes": (7, 15, 31)},
    "mlp-shallow": {"width": (24, 48)},
    "mlp-10layer": {"width": (24,)},
}
DEV_FOLDS = (("2019-01-01", "2019-12-31"), ("2020-01-01", "2020-12-31"))
VAL_FOLD = ("2021-01-01", "2021-12-31")
TEST_FOLD = ("2022-01-01", "2023-12-31")


def load_group(data, stop):
    # Each row already carries its target-day index, with weather and flow through T-1.
    families, y = V4.prior.routing.build_tables(Path(data), stop)
    x = families["group"]
    if not x.index.equals(y.index) or x.index.has_duplicates or not x.index.is_monotonic_increasing:
        raise ValueError("Target dates and feature dates must match in increasing order")
    return x, y


def make_model(method, value):
    if method == "ridge":
        return Ridge(alpha=value, solver="cholesky")
    if method == "svr-rbf":
        return SVR(C=value, kernel="rbf", epsilon=.12)
    if method == "boosted-trees":
        return HistGradientBoostingRegressor(max_leaf_nodes=value, learning_rate=.06, max_iter=150,
                                             early_stopping=False, random_state=2026)
    if method == "mlp-shallow":
        return NumpyMLP(hidden=(value,))
    if method == "mlp-10layer":
        # Nine dense hidden layers and one dense output. Activations are not counted.
        return NumpyMLP(hidden=(value,) * 9)
    raise ValueError(f"Unknown method: {method}")


def predict_fold(x, y, method, value, start, stop, *, previous_column="q_nanping_lag0"):
    dates = pd.date_range(start, stop)
    train = x.index < pd.Timestamp(start)
    previous = x[previous_column]
    scale = np.sqrt(100 + previous)
    # All four models regress the same flow increment relative to yesterday. The
    # per-row scale is known before issue; both StandardScalers fit on training rows.
    x_scaler = StandardScaler().fit(x.loc[train])
    train_inputs = x_scaler.transform(x.loc[train])
    test_inputs = x_scaler.transform(x.loc[dates])
    delta = ((y[train] - previous[train]) / scale[train]).to_numpy()[:, None]
    y_scaler = StandardScaler().fit(delta)
    model = make_model(method, value).fit(train_inputs, y_scaler.transform(delta)[:, 0])
    increments = y_scaler.inverse_transform(model.predict(test_inputs)[:, None])[:, 0]
    result = np.maximum(0, previous.loc[dates].to_numpy() + increments * scale.loc[dates].to_numpy())
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite prediction from {method} in fold starting {start}")
    return pd.Series(result, index=dates, name=method)


def score(y, prediction):
    actual = y.loc[prediction.index]
    return dict(**V4.metrics(actual, prediction), high_flow_days=int(actual.ge(actual.quantile(.95)).sum()))


def select(x, y, methods):
    choices, rows = {}, []
    for method in methods:
        (name, grid), = GRID[method].items()
        candidates = []
        for value in grid:
            oof = pd.concat([predict_fold(x, y, method, value, *fold) for fold in DEV_FOLDS])
            metrics = score(y, oof)
            rows.append(dict(method=method, setting=f"{name}={value}", **metrics))
            candidates.append((metrics["rmse"], value, oof))
        # Only pooled development RMSE determines the setting, with the smaller
        # value winning an exact tie. The later two periods are still inaccessible.
        _, value, oof = min(candidates, key=lambda item: item[:2])
        choices[method] = (value, oof)
    return choices, pd.DataFrame(rows)


def benchmark(data, methods):
    with TemporaryDirectory() as scratch:
        cutoff = DEV_FOLDS[-1][1]
        V4.prior.limited_copy(data, Path(scratch), cutoff)
        dev_x, dev_y = load_group(scratch, cutoff)
        choices, selection = select(dev_x, dev_y, methods)

    x, y = load_group(data, TEST_FOLD[1])
    # A full-dataset read must reproduce the same past features/labels exactly.
    pd.testing.assert_frame_equal(dev_x, x.loc[dev_x.index], check_freq=False)
    pd.testing.assert_series_equal(dev_y, y.loc[dev_y.index], check_freq=False)
    rows = []
    for method, (value, development) in choices.items():
        name = next(iter(GRID[method]))
        validation = predict_fold(x, y, method, value, *VAL_FOLD)
        test = predict_fold(x, y, method, value, *TEST_FOLD)
        for period, pred in (("development_2019_20", development), ("validation_2021", validation),
                             ("test_2022_23", test), ("test_2022", test.loc["2022"]),
                             ("test_2023", test.loc["2023"])):
            rows.append(dict(period=period, method=method, setting=f"{name}={value}", **score(y, pred)))
    return pd.DataFrame(rows), selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--method", choices=(*GRID, "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    methods = tuple(GRID) if args.method == "all" else (args.method,)
    with threadpool_limits(limits=1):
        result, selection = benchmark(args.data, methods)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.method == "all" else "_" + args.method
    for filename, frame in (("classroom_models", result), ("classroom_selection", selection)):
        frame.to_csv(args.output_dir / f"{filename}{suffix}.csv", index=False, float_format="%.8f")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
