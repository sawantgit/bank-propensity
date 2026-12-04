"""Data loading, validation, and segment summary utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import ProjectConfig


def resolve_data_path(
    data_path: str | Path | None = None,
    candidates: Iterable[Path] = ProjectConfig().default_data_candidates,
) -> Path:
    """Resolve the dataset CSV path from an explicit path or known project defaults."""
    if data_path is not None:
        resolved = Path(data_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset file not found: {resolved}")
        return resolved

    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find banking.csv (checked: {searched}). "
        "Run 'python scripts/download_data.py' to download the dataset."
    )


def load_dataset(
    data_path: str | Path | None = None,
    config: ProjectConfig = ProjectConfig(),
) -> pd.DataFrame:
    """Load the banking dataset and validate required target and leakage columns."""
    path = resolve_data_path(data_path, config.default_data_candidates)
    df = pd.read_csv(path)

    required = {config.target_column, *config.leakage_columns}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if df[config.target_column].dtype == object:
        mapped = df[config.target_column].map({"yes": 1, "no": 0})
        if mapped.isna().any():
            raise ValueError(
                f"Target column '{config.target_column}' contains unmapped string values."
            )
        df[config.target_column] = mapped.astype(int)

    return df


def split_features_target(
    df: pd.DataFrame,
    config: ProjectConfig = ProjectConfig(),
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors from target while dropping leakage columns (e.g., duration)."""
    drop_cols = [config.target_column, *config.leakage_columns]
    existing_drop_cols = [col for col in drop_cols if col in df.columns]
    X = df.drop(columns=existing_drop_cols)
    y = df[config.target_column]
    return X, y


def segment_conversion_summary(
    df: pd.DataFrame,
    columns: Iterable[str] = ProjectConfig().segment_columns,
    target_column: str = ProjectConfig().target_column,
    top_n: int = 4,
) -> dict[str, pd.DataFrame]:
    """Compute conversion rate (%) and contact count by business segment."""
    summaries: dict[str, pd.DataFrame] = {}
    for col in columns:
        if col not in df.columns:
            continue
        table = (
            df.groupby(col)[target_column]
            .agg(["mean", "size"])
            .sort_values("mean", ascending=False)
        )
        table["mean"] = (table["mean"] * 100).round(1)
        summaries[col] = table.head(top_n)
    return summaries
