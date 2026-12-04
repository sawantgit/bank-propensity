"""Decile lift computation, chart generation, and metrics serialization."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .modeling import ModelResult


def compute_decile_lift(
    y_true: pd.Series,
    y_score: pd.Series,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Compute per-decile conversion, lift, and cumulative subscriber capture."""
    df = pd.DataFrame({"y": y_true.to_numpy(), "p": y_score.to_numpy()})
    df["decile"] = pd.qcut(
        df["p"].rank(method="first", ascending=False),
        n_deciles,
        labels=range(1, n_deciles + 1),
    )
    grouped = df.groupby("decile", observed=True)["y"].agg(["sum", "mean", "size"])
    baseline_rate = df["y"].mean()
    grouped["lift"] = grouped["mean"] / baseline_rate if baseline_rate > 0 else 0.0
    total_positives = df["y"].sum()
    grouped["cum_capture_%"] = (
        (grouped["sum"].cumsum() / total_positives * 100).round(1)
        if total_positives > 0
        else 0.0
    )
    return grouped


def save_lift_chart(
    decile_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> Path:
    """Save a two-panel decile lift and cumulative gains chart as PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    deciles = decile_df.index.astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(deciles, decile_df["lift"], color="#1f77b4", edgecolor="#0f4c81")
    axes[0].axhline(1.0, color="#666666", linestyle="--", linewidth=1, label="Baseline (1.0x)")
    axes[0].set_title(f"Decile Lift ({model_name})")
    axes[0].set_xlabel("Propensity Decile (1 = Highest)")
    axes[0].set_ylabel("Lift vs. Average")
    axes[0].set_xticks(deciles)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    baseline_capture = [d * 10 for d in range(1, len(deciles) + 1)]
    axes[1].plot(
        deciles,
        decile_df["cum_capture_%"],
        marker="o",
        color="#2ca02c",
        linewidth=2,
        label="Model Capture %",
    )
    axes[1].plot(
        deciles,
        baseline_capture,
        linestyle="--",
        color="#666666",
        linewidth=1,
        label="Random Targeting",
    )
    axes[1].set_title("Cumulative Subscriber Capture (%)")
    axes[1].set_xlabel("Top Deciles Targeted")
    axes[1].set_ylabel("Cumulative Capture (%)")
    axes[1].set_xticks(deciles)
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_outputs(
    output_dir: Path,
    total_rows: int,
    subscription_rate: float,
    results: dict[str, ModelResult],
    best_model_name: str,
    decile_df: pd.DataFrame,
    top_positive: pd.Series,
    top_negative: pd.Series,
    save_plots: bool = True,
) -> dict[str, Path]:
    """Persist metrics JSON, decile lift CSV, and optional PNG lift chart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    decile_csv = output_dir / "decile_lift.csv"
    decile_df.round(4).to_csv(decile_csv)
    written["decile_csv"] = decile_csv

    metrics_payload = {
        "rows": int(total_rows),
        "overall_subscription_rate_pct": round(float(subscription_rate) * 100, 2),
        "best_model": best_model_name,
        "top_20pct_capture_pct": float(decile_df["cum_capture_%"].iloc[1]),
        "top_decile_lift": round(float(decile_df["lift"].iloc[0]), 3),
        "models": {
            name: {
                "cv_roc_auc": round(res.cv_roc_auc, 4),
                "holdout_roc_auc": round(res.holdout_roc_auc, 4),
                "holdout_pr_auc": round(res.holdout_pr_auc, 4),
            }
            for name, res in results.items()
        },
        "top_positive_drivers": {
            str(k): round(float(v), 4) for k, v in top_positive.items()
        },
        "top_negative_drivers": {
            str(k): round(float(v), 4) for k, v in top_negative.items()
        },
    }

    metrics_json = output_dir / "metrics.json"
    metrics_json.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    written["metrics_json"] = metrics_json

    if save_plots:
        chart_path = save_lift_chart(
            decile_df=decile_df,
            model_name=best_model_name,
            output_path=output_dir / "decile_lift.png",
        )
        written["lift_chart"] = chart_path

    return written
