"""Download and prepare the UCI Bank Marketing dataset into data/banking.csv."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

UCI_BANK_ADDITIONAL_ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
)
INNER_CSV_MEMBER = "bank-additional/bank-additional-full.csv"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "banking.csv"


def download_and_prepare(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    url: str = UCI_BANK_ADDITIONAL_ZIP_URL,
) -> Path:
    """Download UCI bank-additional.zip and write comma-separated data with binary target."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset from {url} ...")
    with urlopen(url, timeout=60) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(INNER_CSV_MEMBER) as csv_file:
            df = pd.read_csv(csv_file, sep=";")

    if "y" not in df.columns:
        raise ValueError("Expected target column 'y' in bank-additional-full.csv")

    df["y"] = df["y"].map({"yes": 1, "no": 0})
    if df["y"].isna().any():
        raise ValueError("Unexpected values in target column 'y'")
    df["y"] = df["y"].astype(int)

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} rows and {df.shape[1]} columns to {output_path}")
    return output_path


if __name__ == "__main__":
    download_and_prepare()
