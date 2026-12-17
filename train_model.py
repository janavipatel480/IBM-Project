"""Train, evaluate, compare, and save Student Performance Prediction models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.preprocessing import (
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    load_and_clean_dataset,
    prepare_features_and_target,
)


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Create candidate regression pipelines with leakage-safe preprocessing."""
    linear_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )

    rf_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "Linear Regression": linear_pipeline,
        "Random Forest Regressor": rf_pipeline,
    }


def evaluate_regression_model(
    model: Pipeline,
    X_test: Any,
    y_test: Any,
) -> dict[str, float]:
    """Evaluate a fitted pipeline on the held-out test split."""
    predictions = np.clip(model.predict(X_test), 0.0, 100.0)
    mae = float(mean_absolute_error(y_test, predictions))
    mse = float(mean_squared_error(y_test, predictions))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, predictions))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def extract_feature_importance(model_name: str, pipeline: Pipeline) -> dict[str, float]:
    """Extract interpretable feature weights or importances from a fitted pipeline."""
    regressor = pipeline.named_steps["regressor"]
    if hasattr(regressor, "feature_importances_"):
        raw_values = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        raw_values = np.abs(regressor.coef_)
    else:
        return {}

    total = float(np.sum(raw_values)) or 1.0
    normalized = {
        col: round(float(val) / total, 4)
        for col, val in zip(FEATURE_COLUMNS, raw_values)
    }
    return dict(sorted(normalized.items(), key=lambda item: item[1], reverse=True))


def train_and_select_model(
    csv_path: str | Path | None = None,
    model_output_path: Path = MODEL_PATH,
    metrics_output_path: Path = METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run data cleaning, train candidate models, compare on test set, and save the winner."""
    df, cleaning_report = load_and_clean_dataset(csv_path)
    X, y = prepare_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    candidates = build_candidate_pipelines(random_state=random_state)
    fitted_models: dict[str, Pipeline] = {}
    metrics_by_model: dict[str, dict[str, Any]] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        test_metrics = evaluate_regression_model(pipeline, X_test, y_test)
        test_metrics["feature_importance"] = extract_feature_importance(name, pipeline)
        fitted_models[name] = pipeline
        metrics_by_model[name] = test_metrics

    # Select the better model based on lowest test RMSE (tie-breaker: highest R2).
    best_model_name = min(
        metrics_by_model,
        key=lambda name: (
            metrics_by_model[name]["RMSE"],
            -metrics_by_model[name]["R2"],
        ),
    )
    best_pipeline = fitted_models[best_model_name]

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_output_path)

    report: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            **cleaning_report,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": test_size,
            "random_state": random_state,
            "target_column": TARGET_COLUMN,
            "target_min": round(float(y.min()), 2),
            "target_max": round(float(y.max()), 2),
            "target_mean": round(float(y.mean()), 2),
        },
        "features_used": FEATURE_COLUMNS,
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "selection_criterion": "Lowest Test RMSE (tie-breaker: highest Test R2)",
        "selected_model": best_model_name,
        "model_path": str(model_output_path),
        "models": metrics_by_model,
    }

    with metrics_output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    """CLI entry point for training and evaluating models."""
    parser = argparse.ArgumentParser(
        description="Train and compare Student Performance Prediction models."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to student performance CSV dataset.",
    )
    args = parser.parse_args()

    report = train_and_select_model(csv_path=args.data)
    summary = report["dataset_summary"]

    print("\n=== Student Performance Prediction: Training Report ===")
    print(f"Dataset       : {summary['dataset_path']}")
    print(f"Rows (Clean)  : {summary['cleaned_rows']} (Train: {summary['train_rows']}, Test: {summary['test_rows']})")
    print(f"Features Used : {', '.join(report['features_used'])}")
    print(f"Excluded      : {', '.join(report['excluded_leakage_columns'])} (prevent data leakage)")
    print("\nTest Set Evaluation:")
    print(f"{'Model':<26} {'MAE':>8} {'MSE':>10} {'RMSE':>8} {'R2':>8}")
    print("-" * 64)
    for name, m in report["models"].items():
        print(f"{name:<26} {m['MAE']:>8.4f} {m['MSE']:>10.4f} {m['RMSE']:>8.4f} {m['R2']:>8.4f}")
    print("-" * 64)
    print(f"Selected Model: {report['selected_model']}")
    print(f"Saved Model   : {report['model_path']}")
    print(f"Saved Metrics : {METRICS_PATH}\n")


if __name__ == "__main__":
    main()
