"""
Fetch the training data: Kaggle "Flight Price Prediction" (Clean_Dataset.csv).

    pip install kaggle          # and put your API token in ~/.kaggle/kaggle.json
    python scripts/get_data.py

Or download Clean_Dataset.csv by hand from
https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction and run
    python scripts/get_data.py --file path/to/Clean_Dataset.csv

The file is validated (schema, ranges) and copied to the path the pipeline
reads, Notebook_Experiments/Data/data.csv (or $FLIGHT_DATA_PATH).
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.FlightPricePrediction.config import DATA_PATH  # noqa: E402
from src.FlightPricePrediction.schema import validate  # noqa: E402
from src.FlightPricePrediction.utils.utils import file_sha256  # noqa: E402

DATASET = "shubhambathwal/flight-price-prediction"
FILENAME = "Clean_Dataset.csv"
EXPECTED_ROWS = 300_153


def download(target_dir: Path) -> Path:
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-f", FILENAME, "-p", str(target_dir)],
        check=True,
    )

    archive = target_dir / f"{FILENAME}.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(target_dir)

    return target_dir / FILENAME


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", help="use an already-downloaded Clean_Dataset.csv")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(args.file) if args.file else download(Path(tmp))

        data = validate(pd.read_csv(source))
        if len(data) != EXPECTED_ROWS:
            print(f"warning: expected {EXPECTED_ROWS:,} rows, found {len(data):,}")

        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, DATA_PATH)

    print(f"{len(data):,} rows validated -> {DATA_PATH}")
    print(f"sha256 {file_sha256(DATA_PATH)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
