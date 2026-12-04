"""Unit tests for the bank_propensity modeling package."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bank_propensity.config import ProjectConfig
from bank_propensity.data import segment_conversion_summary, split_features_target
from bank_propensity.evaluation import compute_decile_lift
from bank_propensity.modeling import evaluate_models, extract_logistic_drivers


def _make_synthetic_banking_df(n_rows: int = 400) -> pd.DataFrame:
    """Build a small synthetic dataset matching banking.csv schema."""
    rng = np.random.default_rng(42)
    jobs = rng.choice(["admin.", "technician", "student", "retired"], size=n_rows)
    contacts = rng.choice(["cellular", "telephone"], size=n_rows)
    poutcomes = rng.choice(["nonexistent", "failure", "success"], size=n_rows, p=[0.7, 0.2, 0.1])
    months = rng.choice(["may", "jul", "aug", "mar"], size=n_rows)
    euribor = rng.uniform(0.6, 5.0, size=n_rows)
    age = rng.integers(20, 75, size=n_rows)
    duration = rng.integers(20, 600, size=n_rows)

    logits = (
        -1.0
        + 1.6 * (poutcomes == "success").astype(float)
        + 0.7 * (contacts == "cellular").astype(float)
        - 0.4 * (euribor - 2.5)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs)

    return pd.DataFrame(
        {
            "age": age,
            "job": jobs,
            "contact": contacts,
            "month": months,
            "duration": duration,
            "poutcome": poutcomes,
            "euribor3m": euribor,
            "y": y,
        }
    )


def test_split_features_target_drops_target_and_duration() -> None:
    df = _make_synthetic_banking_df(40)
    X, y = split_features_target(df)
    assert "y" not in X.columns
    assert "duration" not in X.columns
    assert len(X) == len(y) == 40


def test_segment_conversion_summary_returns_sorted_rates() -> None:
    df = _make_synthetic_banking_df(120)
    summaries = segment_conversion_summary(df, columns=("job", "contact"), top_n=3)
    assert set(summaries.keys()) == {"job", "contact"}
    for table in summaries.values():
        assert list(table.columns) == ["mean", "size"]
        assert table["mean"].is_monotonic_decreasing


def test_compute_decile_lift_orders_highest_scores_first() -> None:
    y_true = pd.Series([1] * 20 + [0] * 80)
    y_score = pd.Series(np.linspace(0.99, 0.01, 100))
    lift_df = compute_decile_lift(y_true, y_score, n_deciles=10)

    assert len(lift_df) == 10
    assert lift_df.loc[1, "sum"] == 10
    assert lift_df.loc[2, "sum"] == 10
    assert lift_df["cum_capture_%"].iloc[1] == pytest.approx(100.0)
    assert lift_df["cum_capture_%"].iloc[-1] == pytest.approx(100.0)
    assert lift_df.loc[1, "lift"] == pytest.approx(5.0)


def test_evaluate_models_and_extract_drivers() -> None:
    df = _make_synthetic_banking_df(320)
    X, y = split_features_target(df)
    split_idx = 240
    config = ProjectConfig(cv_folds=3)

    results = evaluate_models(
        X.iloc[:split_idx],
        X.iloc[split_idx:],
        y.iloc[:split_idx],
        y.iloc[split_idx:],
        config=config,
    )

    assert set(results.keys()) == {"Logistic Regression", "Decision Tree (depth 5)"}
    for res in results.values():
        assert 0.0 <= res.cv_roc_auc <= 1.0
        assert 0.0 <= res.holdout_roc_auc <= 1.0
        assert 0.0 <= res.holdout_pr_auc <= 1.0

    pos, neg = extract_logistic_drivers(results["Logistic Regression"].pipeline, top_n=3)
    assert len(pos) == 3
    assert len(neg) == 3
