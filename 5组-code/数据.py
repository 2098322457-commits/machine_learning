"""下载或验证四个模型实际使用的公开数据表。"""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd


SNAPSHOT = "498ef586aee5baf18befe75013f7f6ec0815c72f"
DEFAULT_DATA = Path(__file__).parent / "data"
FILES = {
    "glofas_daily_discharge.csv": "b4f9851fdf989080629a32920d541d21dafcd7ff",
    "openmeteo_hourly_precipitation.csv": "e6ad0138586ae90823a9500ab22dae78bf1706f8",
    "openmeteo_hourly_relative_humidity_2m.csv": "479bd4751ac4823578845db1821cbdb0b62b63e0",
    "openmeteo_hourly_surface_pressure.csv": "9968b04e7ee02cd204777aed46be6bd6e8587647",
    "openmeteo_hourly_temperature_2m.csv": "96bb21098d18b4776afa4479cb035f1f9dc528fb",
    "openmeteo_hourly_wind_speed_10m.csv": "9ebe880d3665ec5f894a382cd7b191f021cd079a",
}


def load_nanping(data):
    raw = pd.read_csv(data / "glofas_daily_discharge.csv", parse_dates=["date"])
    return raw.loc[raw.station.eq("nanping")].set_index(
        "date", verify_integrity=True
    ).river_discharge_m3s.sort_index()


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        staged = Path(staging)
        for name, expected in FILES.items():
            path = directory / name
            if not path.exists():
                url = f"https://raw.githubusercontent.com/2098322457-commits/machine_learning/{SNAPSHOT}/data/{name}"
                with urlopen(url, timeout=90) as response:
                    contents = response.read()
                (staged / name).write_bytes(contents)
            else:
                contents = path.read_bytes()
            header = f"blob {len(contents)}\0".encode("ascii")
            if hashlib.sha1(header + contents).hexdigest() != expected:
                raise ValueError(f"{path} 与固定数据快照不一致")
        for path in staged.iterdir():
            path.replace(directory / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    prepare(parser.parse_args().data)
    print(f"已核验 {len(FILES)} 张表。")
