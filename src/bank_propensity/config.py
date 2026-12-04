"""Configuration defaults for the bank propensity modeling pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Default configuration for data loading, modeling, and evaluation."""

    target_column: str = "y"
    leakage_columns: tuple[str, ...] = ("duration",)
    segment_columns: tuple[str, ...] = ("job", "contact", "poutcome", "month")
    test_size: float = 0.25
    cv_folds: int = 5
    random_state: int = 42
    n_deciles: int = 10
    top_drivers_n: int = 5
    default_data_candidates: tuple[Path, ...] = (
        Path("data/banking.csv"),
        Path("banking.csv"),
    )
    default_output_dir: Path = Path("outputs")
