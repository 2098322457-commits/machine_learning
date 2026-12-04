"""Verify the final Nanping coursework model and produce its next-day forecast."""
import argparse
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V3 = ROOT / "minjiang-v3"
V4 = ROOT / "minjiang-v4"
DATA = ROOT / "minjiang-original" / "data"
DATA_COMMIT = "498ef586aee5baf18befe75013f7f6ec0815c72f"


def run(script, *arguments):
    print(f"Running {script.parent.name}/{script.name} {' '.join(arguments)}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", str(script), *arguments], cwd=script.parent, check=True)


def prepare_data(download=False):
    if not DATA.exists():
        manifest = runpy.run_path(str(V4 / "verify_data.py"))
        if manifest["COMMIT"] != DATA_COMMIT:
            raise ValueError("Dataset manifest and reproduction script use different commits")
        DATA.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=DATA.parent) as temp:
            staged = Path(temp) / "data"
            staged.mkdir()
            # 作业压缩包没有 Git 历史。显式下载时也使用同一提交和同一份八表散列清单。
            for name in manifest["GIT_BLOBS"]:
                dest = staged / name
                if download:
                    url = f"https://raw.githubusercontent.com/2098322457-commits/machine_learning/{DATA_COMMIT}/data/{name}"
                    with urlopen(url, timeout=90) as source, dest.open("wb") as out:
                        shutil.copyfileobj(source, out)
                else:
                    with dest.open("wb") as out:
                        subprocess.run(["git", "cat-file", "blob", f"{DATA_COMMIT}:data/{name}"],
                                       cwd=ROOT, stdout=out, check=True)
            run(V4 / "verify_data.py", "--data", str(staged))
            staged.rename(DATA)
        return
    run(V4 / "verify_data.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Rebuild daily models and selection artifacts before verifying")
    parser.add_argument("--download-data", action="store_true", help="Fetch missing team CSVs from the pinned GitHub commit")
    parser.add_argument("--data-only", action="store_true", help="Prepare and verify the eight CSVs, then exit")
    args = parser.parse_args()
    prepare_data(args.download_data)
    if args.data_only:
        return
    if args.retrain or not (V3 / "final_metrics.csv").exists():
        run(V3 / "reproduce.py")
    if args.retrain or not (HERE / "results" / "selection.json").exists():
        run(V4 / "run.py", "all")
        run(HERE / "transfer.py", "validate")
        run(HERE / "weather.py")
        run(HERE / "trees.py")
        run(HERE / "compare.py", "all")
    run(V4 / "audit_split.py")
    run(V4 / "intervals.py")
    run(V4 / "availability.py")
    run(V4 / "peak_audit.py")
    run(HERE / "uncertainty.py")
    run(HERE / "audit.py")
    run(HERE / "interval_experiment.py")
    run(HERE / "interval_experiment.py", "--historical-test")
    run(HERE / "interval_pair_check.py")
    run(HERE / "interval_experiment.py", "--next")


if __name__ == "__main__":
    main()
