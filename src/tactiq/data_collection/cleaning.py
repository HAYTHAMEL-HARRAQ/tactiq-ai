"""Small, conservative transformations for FBref tables."""

from __future__ import annotations

import re

import pandas as pd


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten a pandas MultiIndex column header without changing cell values."""
    result = df.copy()

    if isinstance(result.columns, pd.MultiIndex):
        flattened = []
        for column in result.columns:
            parts = [
                str(part).strip()
                for part in column
                if str(part).strip()
                and not str(part).strip().lower().startswith("unnamed")
            ]
            flattened.append("_".join(parts) or "column")
        result.columns = flattened

    return result


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert column labels to snake_case and make duplicate names unique."""
    result = df.copy()
    names: list[str] = []
    counts: dict[str, int] = {}

    for column in result.columns:
        name = re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
        name = name or "column"
        counts[name] = counts.get(name, 0) + 1
        names.append(name if counts[name] == 1 else f"{name}_{counts[name]}")

    result.columns = names
    return result


def flatten_index(df: pd.DataFrame) -> pd.DataFrame:
    """Move named or non-default index levels into ordinary columns."""
    result = df.copy()
    if isinstance(result.index, pd.MultiIndex) or result.index.name is not None:
        result = result.reset_index()
    return flatten_columns(result)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers and whitespace while preserving statistical values."""
    result = normalize_columns(flatten_index(df))
    result = result.dropna(how="all")

    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    return result.drop_duplicates().reset_index(drop=True)
