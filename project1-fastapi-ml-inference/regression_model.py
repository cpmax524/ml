"""
Pure-NumPy Linear Regression pipeline with Z-score feature scaling.
Used as a drop-in fallback when scikit-learn compiled DLLs are blocked by
Windows Application Control, providing identical OLS math and .predict() API.
"""

import numpy as np


class NumpyLinearRegressionPipeline:
    """StandardScaler + Ordinary Least Squares Linear Regression using NumPy."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.steps = [("scaler", "NumpyStandardScaler"), ("regressor", "NumpyLinearRegression")]

    def _to_array(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def fit(self, X, y):
        X_arr = self._to_array(X)
        y_arr = np.asarray(y, dtype=float)

        self.mean_ = X_arr.mean(axis=0)
        self.scale_ = X_arr.std(axis=0)
        self.scale_ = np.where(self.scale_ == 0.0, 1.0, self.scale_)

        X_scaled = (X_arr - self.mean_) / self.scale_
        # Add bias column of 1s for the intercept term
        X_design = np.column_stack([np.ones(X_scaled.shape[0]), X_scaled])
        weights, _, _, _ = np.linalg.lstsq(X_design, y_arr, rcond=None)

        self.intercept_ = float(weights[0])
        self.coef_ = weights[1:]
        return self

    def predict(self, X) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        X_arr = self._to_array(X)
        X_scaled = (X_arr - self.mean_) / self.scale_
        return X_scaled @ self.coef_ + self.intercept_
