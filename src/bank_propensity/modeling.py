"""Model preprocessing, cross-validation, training, and driver extraction."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import ProjectConfig


@dataclass(frozen=True)
class ModelResult:
    """Trained pipeline and validation metrics for a candidate model."""

    name: str
    pipeline: Pipeline
    cv_roc_auc: float
    holdout_roc_auc: float
    holdout_pr_auc: float
    holdout_probabilities: pd.Series


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing pipeline for categorical and numeric predictors."""
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = [col for col in X.columns if col not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("c", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("n", StandardScaler(), num_cols),
        ]
    )


def build_candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Return candidate propensity models configured with balanced class weights."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        ),
        "Decision Tree (depth 5)": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=100,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: ProjectConfig = ProjectConfig(),
) -> dict[str, ModelResult]:
    """Cross-validate and fit candidate pipelines, returning hold-out scores."""
    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    results: dict[str, ModelResult] = {}

    for name, estimator in build_candidate_models(config.random_state).items():
        pipe = Pipeline([("p", preprocessor), ("m", estimator)])
        cv_auc = float(
            cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        )
        pipe.fit(X_train, y_train)
        probs = pd.Series(pipe.predict_proba(X_test)[:, 1], index=y_test.index)
        results[name] = ModelResult(
            name=name,
            pipeline=pipe,
            cv_roc_auc=cv_auc,
            holdout_roc_auc=float(roc_auc_score(y_test, probs)),
            holdout_pr_auc=float(average_precision_score(y_test, probs)),
            holdout_probabilities=probs,
        )

    return results


def extract_logistic_drivers(
    logistic_pipeline: Pipeline,
    top_n: int = 5,
) -> tuple[pd.Series, pd.Series]:
    """Extract top positive and top negative standardized coefficients."""
    feature_names = logistic_pipeline.named_steps["p"].get_feature_names_out()
    coefficients = pd.Series(
        logistic_pipeline.named_steps["m"].coef_[0],
        index=feature_names,
    ).sort_values()
    return coefficients.tail(top_n), coefficients.head(top_n)
