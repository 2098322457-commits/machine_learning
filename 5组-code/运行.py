"""运行单个次日预报，或在统一时间段比较四个模型。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from 数据 import DEFAULT_DATA, load_nanping
from 模型1 import model as cycle
from 模型2 import model as tributary
from 模型3 import model as mlp
from 模型4 import model as local


MODELS = {"1": cycle.predict, "2": tributary.predict, "3": mlp.predict, "4": local.predict}
PERIODS = {
    "validation_2021": ("2021-01-01", "2021-12-31"),
    "test_2022_23": ("2022-01-01", "2023-12-31"),
}


def score(labels, prediction):
    if not labels.index.equals(prediction.index):
        raise ValueError("预测日期与标签日期不一致")
    error = prediction.to_numpy() - labels.to_numpy()
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("标签或预报包含缺失值")
    # 真实流量的第95百分位只用于事后评分。
    high = labels >= np.quantile(labels, 0.95)
    return dict(n=len(error), rmse=np.sqrt(np.mean(error**2)), mae=np.abs(error).mean(),
                peak_rmse=np.sqrt(np.mean(error[high]**2)))


def benchmark(data, output, models):
    labels = load_nanping(data)
    rows = []
    for period, (start, stop) in PERIODS.items():
        dates = pd.date_range(start, stop)
        actual = labels.loc[dates]
        for number in models:
            forecast = MODELS[number](data, start, stop)
            rows.append(dict(period=period, model=f"模型{number}", **score(actual, forecast)))
    scores = pd.DataFrame(rows)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(output, index=False, float_format="%.8f")
    print(scores.to_string(index=False))


def demonstrate(data, number, day, reveal):
    period = "validation_2021" if day.year == 2021 else "test_2022_23"
    first = PERIODS[period][0]
    # 保持原时间切分的拟合点，用截至目标日前一天的数据计算所请求的那天。
    forecast = MODELS[number](data, first, day).loc[day]
    print(f"模型{number}　南平目标日 {day.date()}　输入截至 {(day - pd.Timedelta(days=1)).date()}")
    print(f"点预测 {forecast:.2f} m³/s")
    if reveal:
        label = load_nanping(data).get(day)
        if label is None:
            print("该目标日暂无历史标签。")
        else:
            print(f"事后揭晓的 GloFAS 标签 {label:.2f} m³/s　绝对误差 {abs(forecast-label):.2f} m³/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sub = parser.add_subparsers(dest="action", required=True)
    compare = sub.add_parser("compare", help="复算 2021 验证和 2022–2023 历史测试")
    compare.add_argument("--model", choices=MODELS, help="仅评分指定模型")
    compare.add_argument("--output", type=Path)
    predict = sub.add_parser("predict", help="预报一个历史示例日")
    predict.add_argument("--model", choices=MODELS, required=True)
    predict.add_argument("--date", type=lambda value: pd.to_datetime(value, format="%Y-%m-%d"), required=True)
    predict.add_argument("--reveal", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "compare":
            benchmark(args.data, args.output, [args.model] if args.model else MODELS)
        else:
            if not pd.Timestamp("2021-01-01") <= args.date <= pd.Timestamp("2024-01-01"):
                parser.error("--date 需在 2021-01-01 至 2024-01-01 之间")
            demonstrate(args.data, args.model, args.date, args.reveal)


if __name__ == "__main__":
    main()
