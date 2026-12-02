"""在终端演示南平次日日均流量预测，以及事后揭晓历史真值。"""

import argparse
from datetime import date

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fast_point import DATA, ROOT, V4_DIR
from interval_experiment import approved_method, bounds
from methods import TEST, predict
from uncertainty import WINDOW


def previous_forecasts(day):
    # 当前预测需要前365个误差，以及生成最早一个尺度所需的前一日流量。
    dates = pd.date_range(day - pd.Timedelta(days=WINDOW + 1), periods=WINDOW + 1,
                          name="target_date")
    parts = []
    for filename, start, stop in [("validation_oof.csv", "2019-01-01", "2020-12-31"),
                                  ("outer_2021.csv", "2021-01-01", "2021-12-31"),
                                  ("test_2022_23.csv", *TEST)]:
        needed = dates[(dates >= start) & (dates <= stop)]
        if len(needed):
            frame = pd.read_csv(V4_DIR / "results" / filename, index_col="target_date", parse_dates=True,
                                usecols=["target_date", "prediction", "target"])
            parts.append(frame.loc[needed])
    history = pd.concat(parts)
    if not history.index.equals(dates) or not np.isfinite(history).all().all():
        raise ValueError("预测日前的校准历史不完整")
    return history


def demonstrate(day, reveal=False):
    if not pd.Timestamp(TEST[0]) <= day <= pd.Timestamp(TEST[1]) + pd.Timedelta(days=1):
        raise ValueError("演示目标日期范围为 2022-01-01 至 2024-01-01")
    calibration = approved_method(ROOT / "interval_experiment")
    history = previous_forecasts(day)
    print(f"南平次日日均流量　目标日 {day.date()}　输入截至 {history.index[-1].date()}", flush=True)
    values = {method: float(predict(method, DATA, V4_DIR, TEST[0], day).iloc[-1])
              for method in ("model-1", "model-2", "ensemble")}
    point = values["ensemble"]
    np.testing.assert_allclose(point, .5 * (values["model-1"] + values["model-2"]), atol=1e-7, rtol=0)
    # 即使在历史日期演示，也先遮住当天标签；只有 --reveal 才在预测之后读取真值。
    history.loc[day, ["prediction", "target"]] = [point, np.nan]
    lower, upper = bounds(history, calibration).loc[day, ["lower", "upper"]]
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError("区间校准缺少必需历史")
    print(f"流量与降雨特征岭回归　{values['model-1']:.2f} m³/s")
    print(f"相似历史日局部回归　　{values['model-2']:.2f} m³/s")
    print(f"固定等权集成　　　　　{point:.2f} m³/s")
    print(f"经验 90% 预测区间　　 [{lower:.2f}, {upper:.2f}] m³/s")
    if reveal:
        data = pd.read_csv(DATA / "glofas_daily_discharge.csv", parse_dates=["date"])
        rows = data.loc[data.station.eq("nanping") & data.date.eq(day), "river_discharge_m3s"]
        if rows.empty:
            print("这一天没有南平标签。")
        else:
            observed = rows.item()
            print(f"事后揭晓的 GloFAS 标签　{observed:.2f} m³/s　绝对误差 {abs(point-observed):.2f} m³/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD，默认 2024-01-01")
    mode.add_argument("--interactive", action="store_true", help="在终端输入希望演示的日期")
    parser.add_argument("--reveal", action="store_true", help="预测完成后显示当时的历史标签（若有）")
    args = parser.parse_args()
    try:
        selected = date.fromisoformat(input("输入目标日期 YYYY-MM-DD：").strip()) if args.interactive else args.date
        with threadpool_limits(limits=2):
            demonstrate(pd.Timestamp(selected or date(2024, 1, 1)), args.reveal)
    except FileNotFoundError as exc:
        parser.exit(1, f"缺少 {exc.filename}，请先运行 reproduce.py 和 interval_experiment.py。\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
