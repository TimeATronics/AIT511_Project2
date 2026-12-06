"""Download and prepare the WDBC dataset.

Usage
-----
    python scripts/prepare_data.py            # download if missing
    python scripts/prepare_data.py --force    # re-download and rebuild

Primary source
--------------
UCI Machine Learning Repository, dataset 17:
https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip

Fallback
--------
If the UCI download fails, the identical 569 x 30 table available through
``sklearn.datasets.load_breast_cancer`` is used. The fallback is documented in
the console output so the report can state exactly which copy was analysed.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

# Allow `python scripts/prepare_data.py` from the project root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DATASET_INFO,
    FEATURE_NAMES,
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    RAW_DIR,
    RAW_NAMES_FILE,
    TARGET,
)
from src.data import build_processed  # noqa: E402

UCI_ZIP = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"


def download_uci() -> None:
    """Download and extract the UCI archive into ``data/raw``."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {UCI_ZIP} ...")
    request = urllib.request.Request(
        UCI_ZIP, headers={"User-Agent": "Mozilla/5.0 (AIT511 course project)"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = {Path(name).name: name for name in archive.namelist()}
        for wanted, destination in [
            ("wdbc.data", RAW_DATA_FILE),
            ("wdbc.names", RAW_NAMES_FILE),
        ]:
            if wanted not in names:
                raise RuntimeError(f"{wanted} not found inside the UCI archive.")
            destination.write_bytes(archive.read(names[wanted]))
    print(f"Saved {RAW_DATA_FILE.name} and {RAW_NAMES_FILE.name} to {RAW_DIR}")


def build_from_sklearn() -> pd.DataFrame:
    """Reconstruct the processed table from scikit-learn's bundled copy."""
    from sklearn.datasets import load_breast_cancer

    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.frame.copy()

    # sklearn orders features as mean, error, worst with names such as
    # "mean radius" / "radius error" / "worst radius"; map to our convention.
    def to_project_name(column: str) -> str:
        parts = column.split()
        if parts[0] in {"mean", "worst"}:
            return f"{parts[1]}_{parts[0]}"
        if len(parts) > 1 and parts[1] == "error":
            return f"{parts[0]}_se"
        return column.lower().replace(" ", "_")

    frame = frame.rename(columns={column: to_project_name(column) for column in frame.columns})

    # sklearn: target 0 = malignant, 1 = benign. Ours: 1 = malignant.
    frame[TARGET] = 1 - frame["target"].astype(int)
    frame = frame.drop(columns=["target"])
    frame.insert(0, "id", range(1, len(frame) + 1))
    frame = frame[["id", TARGET, *FEATURE_NAMES]]

    PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED_DATA_FILE, index=False)
    print("UCI download unavailable; used sklearn.datasets.load_breast_cancer.")
    print("This is the same WDBC table, only the column names/order were mapped.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download and rebuild.")
    args = parser.parse_args()

    if args.force or not RAW_DATA_FILE.exists():
        try:
            download_uci()
        except Exception as error:  # network blocked, mirror unavailable, ...
            print(f"Download failed ({error}). Trying the scikit-learn copy.")
            frame = build_from_sklearn()
            report(frame)
            return

    frame = build_processed(RAW_DATA_FILE, PROCESSED_DATA_FILE)
    report(frame)


def report(frame: pd.DataFrame) -> None:
    """Print the verification summary required by the project statement."""
    counts = frame[TARGET].value_counts().sort_index()
    print("\nDataset prepared")
    print("-" * 50)
    print(f"Source        : {DATASET_INFO['source']}")
    print(f"URL           : {DATASET_INFO['url']}")
    print(f"File          : {PROCESSED_DATA_FILE}")
    print(f"Shape         : {frame.shape[0]} rows x {len(FEATURE_NAMES)} features")
    print(f"Missing values: {int(frame.isna().sum().sum())}")
    print(f"Benign  (0)   : {int(counts.get(0, 0))}")
    print(f"Malignant (1) : {int(counts.get(1, 0))}")
    print(f"Positive rate : {counts.get(1, 0) / len(frame):.3f}")
    print("-" * 50)


if __name__ == "__main__":
    main()
