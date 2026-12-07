"""Download the real arXiv Paper Abstracts dataset from Kaggle via kagglehub."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

KAGGLE_SLUG = "spsayakpaul/arxiv-paper-abstracts"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "arxiv"


def fetch_arxiv(force: bool = False) -> Path:
    """Download spsayakpaul/arxiv-paper-abstracts and copy CSVs to data/raw/arxiv/."""
    if RAW_DIR.exists() and any(RAW_DIR.glob("*.csv")) and not force:
        print(f"Dataset already present at {RAW_DIR}")
        return RAW_DIR

    print(f"Downloading {KAGGLE_SLUG} via kagglehub...")
    cached_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    print(f"KaggleHub cache: {cached_path}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for item in cached_path.iterdir():
        if item.is_file():
            shutil.copy2(item, RAW_DIR / item.name)
    print(f"Dataset ready at {RAW_DIR}")
    return RAW_DIR


if __name__ == "__main__":
    fetch_arxiv()
