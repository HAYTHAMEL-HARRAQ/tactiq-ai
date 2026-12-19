"""Persistence helpers for raw and processed FBref exports."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def slugify(value: str) -> str:
    """Return a filesystem-safe identifier."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip()).strip("-").lower()
    return slug or "unknown"


def save_dataset(
    df: pd.DataFrame,
    *,
    root: Path,
    entity: str,
    league: str,
    season: str,
    stat_type: str,
) -> tuple[Path, Path]:
    """Write a table as CSV and Parquet and return both paths."""
    folder = root / slugify(entity) / slugify(league) / slugify(season)
    folder.mkdir(parents=True, exist_ok=True)
    stem = slugify(stat_type)
    csv_path = folder / f"{stem}.csv"
    parquet_path = folder / f"{stem}.parquet"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    df.to_parquet(parquet_path, index=False, compression="snappy")
    return csv_path, parquet_path
