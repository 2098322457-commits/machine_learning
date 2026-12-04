"""Reproduce the four presentation models, two 50/50 blends and the V6 demo."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from classroom_models import load_group, predict_fold
from fast_point import DATA, ROOT, V4, V4_DIR
from methods import TEST, VALIDATION, predict_all
from recent_model import forecast_fold
from tributary_agreement import design, fold, load_flow


def compare_period(data, start, stop):
    dates = pd.date_range(start, stop, name="target_date")
    flow = load_flow(data, stop)
    truth = flow.nanping.loc[dates]
    features, labels = load_group(data, stop)
    np.testing.assert_allclose(labels.loc[dates], truth, rtol=0, atol=1e-8)

    # 固定各自开发期选出的参数。此处只按目标期重新拟合训练权重，验证和历史测试都不再选参。
    cycle = forecast_fold(flow.nanping, length=7, period=7, first=start, last=stop)
    tributary = fold(design(flow), flow.nanping, start, stop, alpha=30., strength=.1)
    network = predict_fold(features, labels, "mlp-shallow", 24, start, stop)
    original = predict_all(data, V4_DIR, start, stop)
    local = original["model-2"]

    # 先对齐目标日期、逐日取两路预测的等权平均，再对整段预测评分；
    # 两个 RMSE 的算术平均不能代表融合后的误差。
    forecasts = {
        "CycleNet/Linear": cycle,
        "tributary_penalty": tributary,
        "mlp-shallow": network,
        "local": local,
        "cycle_tributary_50_50": (cycle + tributary) / 2,
        "tributary_local_50_50": (tributary + local) / 2,
        "V6": original["ensemble"],
    }
    scores = []
    for method, prediction in forecasts.items():
        if not prediction.index.equals(dates):
            raise ValueError(f"{method} has missing, repeated or out-of-order forecast dates")
        scores.append({"method": method, **V4.metrics(truth, prediction)})
    return pd.DataFrame(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "coursework_comparison.csv")
    args = parser.parse_args()

    tables = []
    for period, (start, stop) in (("validation_2021", VALIDATION), ("test_2022_23", TEST)):
        table = compare_period(args.data, start, stop)
        table.insert(0, "period", period)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.8f")
    print(result.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
