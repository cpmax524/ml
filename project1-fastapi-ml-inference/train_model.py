"""
Model training script for Project 1 (Option B: House Price Prediction).
Generates a realistic synthetic housing dataset with features:
    square_footage, bedrooms, bathrooms, age
Splits into train/test sets, trains regression pipelines, evaluates with
MAE/RMSE/R2, and serializes the best pipeline to model.pkl using joblib.
Includes an automatic NumPy OLS fallback if scikit-learn DLLs are blocked
by Windows Application Control.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from regression_model import NumpyLinearRegressionPipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

FEATURE_NAMES = [
    "square_footage",
    "bedrooms",
    "bathrooms",
    "age",
]


def generate_synthetic_housing_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible synthetic housing dataset matching Option B features."""
    rng = np.random.default_rng(seed)

    square_footage = rng.integers(750, 4500, size=n_samples).astype(float)
    bedrooms = np.clip(
        np.round(square_footage / 750 + rng.normal(0.3, 0.7, size=n_samples)),
        1,
        6,
    ).astype(int)
    bathrooms = np.clip(
        np.round((bedrooms * 0.7 + rng.normal(0.2, 0.5, size=n_samples)) * 2) / 2,
        1.0,
        5.0,
    )
    age = rng.integers(0, 61, size=n_samples).astype(int)

    noise = rng.normal(0, 18000, size=n_samples)
    price = (
        45000.0
        + 185.0 * square_footage
        + 16000.0 * bedrooms
        + 14000.0 * bathrooms
        - 1600.0 * age
        + noise
    )
    price = np.maximum(price, 50000.0).round(2)

    return pd.DataFrame(
        {
            "square_footage": square_footage,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age": age,
            "price": price,
        }
    )


def _split_train_test(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    test_count = int(round(len(X) * test_size))
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
        y.iloc[test_idx].reset_index(drop=True),
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2_score": round(r2, 4),
    }


def _build_candidates():
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return {
            "LinearRegression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", LinearRegression()),
                ]
            ),
            "RandomForestRegressor": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
                ]
            ),
        }, "scikit-learn"
    except (ImportError, OSError) as exc:
        print(
            f"[INFO] scikit-learn unavailable ({exc}). "
            "Using pure-NumPy LinearRegression OLS fallback."
        )
        return {
            "LinearRegression (NumPy OLS)": NumpyLinearRegressionPipeline(),
        }, "numpy-fallback"


def train_and_save_model() -> None:
    """Train house price regression models, evaluate them, and save the best pipeline."""
    df = generate_synthetic_housing_data(n_samples=1000, seed=42)
    X = df[FEATURE_NAMES]
    y = df["price"]

    X_train, X_test, y_train, y_test = _split_train_test(X, y, test_size=0.2, seed=42)
    candidates, backend = _build_candidates()

    best_name = None
    best_pipeline = None
    best_rmse = float("inf")
    best_metrics = {}
    evaluation_summary = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = _compute_metrics(y_test.to_numpy(dtype=float), np.asarray(y_pred, dtype=float))
        evaluation_summary[name] = metrics

        print(f"=== {name} ===")
        print(f"MAE:      ${metrics['mae']:,.2f}")
        print(f"RMSE:     ${metrics['rmse']:,.2f}")
        print(f"R2 Score: {metrics['r2_score']:.4f}\n")

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_name = name
            best_pipeline = pipeline
            best_metrics = metrics

    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "model_type": best_name,
        "training_backend": backend,
        "pipeline_steps": [step_name for step_name, _ in best_pipeline.steps],
        "problem_type": "regression",
        "dataset": "Synthetic Housing Dataset (1,000 samples)",
        "features": FEATURE_NAMES,
        "target": "price",
        "currency": "USD",
        "total_samples": int(len(df)),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_mae": best_metrics["mae"],
        "test_rmse": best_metrics["rmse"],
        "test_r2": best_metrics["r2_score"],
        "candidate_metrics": evaluation_summary,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved best model ({best_name}) to: {MODEL_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")

    # Sanity check on serialized reload
    loaded = joblib.load(MODEL_PATH)
    sample = pd.DataFrame(
        [{"square_footage": 2000.0, "bedrooms": 3, "bathrooms": 2.0, "age": 10}]
    )
    predicted_price = float(loaded.predict(sample)[0])
    print(
        f"Sanity check prediction for [2000 sq ft, 3 bed, 2 bath, 10 yrs]: "
        f"${predicted_price:,.2f}"
    )


if __name__ == "__main__":
    train_and_save_model()
