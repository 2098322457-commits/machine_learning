"""用特拉华河特伦顿站资料训练和评估模型1与模型3。"""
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
from threadpoolctl import threadpool_limits

from 运行 import PERIODS, score
from 模型1.model import forecast_fold
from 模型3.model import predict_fold


SITE = "USGS-01463500"

REFERENCE_SHA256 = "e542aaf12b20479512d51096c99a5c1531c8ec29d6f1066ba23c3f04a9fa81e0"

START, END = "2010-01-01", "2023-12-31"


SOURCE = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"

PARAMS = dict(f="csv", monitoring_location_id=SITE, parameter_code="00060",
              statistic_id="00003", time=f"{START}/{END}", limit=10000)

DEFAULT_CACHE = Path.home() / ".cache/minjiang-course/usgs-01463500-2010-2023.csv"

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "指标" / "特拉华河.csv")
    args = parser.parse_args()
    flow = load_flow(args.cache)
    x = features(flow)
    rows = []
    with threadpool_limits(limits=1):
        for period, (start, stop) in PERIODS.items():
            dates = pd.date_range(start, stop)
            cycle = forecast_fold(flow, 7, 7, start, stop)
            network = predict_fold(x, flow.loc[x.index], start, stop, previous_column="lag_1")
            for name, result in (("模型1", cycle), ("模型3", network)):
                rows.append(dict(period=period, model=name, **score(flow.loc[dates], result)))
    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, float_format="%.8f")
    print(f"{len(flow)} 天，{flow.attrs['estimated_days']} 天含估算标记。")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
