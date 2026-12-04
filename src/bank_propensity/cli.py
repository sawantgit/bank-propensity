"""Command-line runner for the term-deposit propensity modeling pipeline."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Sequence

from sklearn.model_selection import train_test_split

from .config import ProjectConfig
from .data import load_dataset, segment_conversion_summary, split_features_target
from .evaluation import compute_decile_lift, save_outputs
from .modeling import evaluate_models, extract_logistic_drivers


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the propensity pipeline."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate term-deposit propensity models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to banking.csv (defaults to data/banking.csv or ./banking.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ProjectConfig().default_output_dir,
        help="Directory to write metrics.json, decile_lift.csv, and charts.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG visualization charts.",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Serialize the best fitted pipeline to outputs/best_model.pkl.",
    )
    return parser.parse_args(argv)


def run_pipeline(
    data_path: str | Path | None = None,
    output_dir: Path = ProjectConfig().default_output_dir,
    save_plots: bool = True,
    save_model: bool = False,
    config: ProjectConfig = ProjectConfig(),
) -> dict[str, object]:
    """Execute full segment analysis, modeling, decile lift, and reporting."""
    df = load_dataset(data_path=data_path, config=config)
    overall_rate = float(df[config.target_column].mean())
    print(f"Rows: {len(df)} | Overall subscription rate: {overall_rate * 100:.1f}%")

    for col, table in segment_conversion_summary(df, config.segment_columns).items():
        print(f"\nConversion % by {col}")
        print(table.to_string())

    X, y = split_features_target(df, config=config)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )

    results = evaluate_models(X_train, X_test, y_train, y_test, config=config)
    for name, res in results.items():
        print(
            f"\n{name}: {config.cv_folds}-fold CV AUC {res.cv_roc_auc:.3f} | "
            f"hold-out AUC {res.holdout_roc_auc:.3f} | PR AUC {res.holdout_pr_auc:.3f}"
        )

    best_name = max(results, key=lambda name: results[name].holdout_roc_auc)
    best_result = results[best_name]
    decile_df = compute_decile_lift(
        y_true=y_test,
        y_score=best_result.holdout_probabilities,
        n_deciles=config.n_deciles,
    )

    print(f"\nBest model: {best_name}")
    print(decile_df.round(3).to_string())
    print(
        f"\nTop 20% of customers capture "
        f"{decile_df['cum_capture_%'].iloc[1]:.1f}% of subscribers"
    )

    top_pos, top_neg = extract_logistic_drivers(
        results["Logistic Regression"].pipeline,
        top_n=config.top_drivers_n,
    )
    print("\nTop positive drivers:\n", top_pos.round(2).to_string())
    print("\nTop negative drivers:\n", top_neg.round(2).to_string())

    written = save_outputs(
        output_dir=output_dir,
        total_rows=len(df),
        subscription_rate=overall_rate,
        results=results,
        best_model_name=best_name,
        decile_df=decile_df,
        top_positive=top_pos,
        top_negative=top_neg,
        save_plots=save_plots,
    )

    if save_model:
        model_path = Path(output_dir) / "best_model.pkl"
        with model_path.open("wb") as handle:
            pickle.dump(best_result.pipeline, handle)
        written["best_model"] = model_path

    return {
        "best_model": best_name,
        "results": results,
        "decile_df": decile_df,
        "written": written,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        save_plots=not args.no_plots,
        save_model=args.save_model,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
