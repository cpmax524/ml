"""
FastAPI ML Model Inference Application for Project 1 (Option B: House Price Prediction).
Serves a serialized scikit-learn regression pipeline (model.pkl) with Pydantic validation,
startup model loading, logging, reliability/interval estimates, batch inference, and HTML UI.
"""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import joblib
import pandas as pd
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import regression_model  # noqa: F401, E402  (needed for joblib deserialization on fallback)

# Configure structured application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("house-price-ml-api")

MODEL_PATH = BASE_DIR / "model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

DEFAULT_FEATURES = [
    "square_footage",
    "bedrooms",
    "bathrooms",
    "age",
]

# Holds loaded model and metadata populated on startup
model_store: Dict[str, object] = {
    "model": None,
    "metadata": None,
}


def load_artifacts() -> None:
    """Load the serialized ML pipeline and metadata into memory."""
    if not MODEL_PATH.exists():
        logger.error("Model file not found at %s. Run train_model.py first.", MODEL_PATH)
        model_store["model"] = None
    else:
        model_store["model"] = joblib.load(MODEL_PATH)
        logger.info("Successfully loaded ML model from %s", MODEL_PATH)

    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            model_store["metadata"] = json.load(f)
        logger.info("Loaded model metadata from %s", METADATA_PATH)
    else:
        model_store["metadata"] = {
            "model_type": type(model_store["model"]).__name__ if model_store["model"] else "Unknown",
            "problem_type": "regression",
            "features": DEFAULT_FEATURES,
            "target": "price",
            "currency": "USD",
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts when the API starts and clean up on shutdown."""
    load_artifacts()
    yield
    model_store["model"] = None
    logger.info("Shutting down House Price ML API.")


app = FastAPI(
    title="House Price Prediction API",
    description="FastAPI service for ML model inference predicting house prices from property features.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionInput(BaseModel):
    """Input schema for a single house price prediction request."""

    square_footage: float = Field(
        ...,
        gt=200,
        le=20000,
        description="Total living area in square feet (must be > 200 and <= 20000)",
        json_schema_extra={"example": 2000.0},
    )
    bedrooms: int = Field(
        ...,
        ge=1,
        le=20,
        description="Number of bedrooms (1 to 20)",
        json_schema_extra={"example": 3},
    )
    bathrooms: float = Field(
        ...,
        ge=1.0,
        le=20.0,
        description="Number of bathrooms (1.0 to 20.0, half-baths allowed e.g. 2.5)",
        json_schema_extra={"example": 2.0},
    )
    age: int = Field(
        ...,
        ge=0,
        le=200,
        description="Age of the house in years (0 to 200)",
        json_schema_extra={"example": 10},
    )


class PredictionOutput(BaseModel):
    """Output schema containing predicted price, model confidence (R2), and 95% interval."""

    prediction: float
    currency: str = "USD"
    confidence: Optional[float] = None
    price_range: Optional[Dict[str, float]] = None


class BatchPredictionInput(BaseModel):
    """Input schema for batch house price predictions."""

    instances: List[PredictionInput] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of house feature objects (1 to 100 items per request)",
    )


class BatchPredictionOutput(BaseModel):
    """Output schema for batch house price predictions."""

    count: int
    predictions: List[PredictionOutput]


def _get_loaded_model():
    """Return the loaded model or raise 503 if unavailable."""
    model = model_store.get("model")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Run train_model.py to generate model.pkl.",
        )
    return model


def _build_prediction_output(predicted_value: float) -> PredictionOutput:
    """Format a regression prediction with R2 confidence and ~95% prediction range."""
    metadata = model_store.get("metadata") or {}
    r2 = metadata.get("test_r2")
    rmse = metadata.get("test_rmse")
    currency = metadata.get("currency", "USD")

    price = round(max(float(predicted_value), 0.0), 2)
    price_range = None
    if isinstance(rmse, (int, float)):
        margin = 1.96 * float(rmse)
        price_range = {
            "low": round(max(price - margin, 0.0), 2),
            "high": round(price + margin, 2),
        }

    return PredictionOutput(
        prediction=price,
        currency=currency,
        confidence=round(float(r2), 4) if isinstance(r2, (int, float)) else None,
        price_range=price_range,
    )


@app.get("/")
def health_check():
    """Health check endpoint confirming API status and model readiness."""
    model_loaded = model_store.get("model") is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "message": "ML Model API is running",
        "model_loaded": model_loaded,
        "docs_url": "/docs",
        "ui_url": "/ui",
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    """Predict the house price for a single property."""
    try:
        model = _get_loaded_model()
        features_df = pd.DataFrame([input_data.model_dump()])
        raw_prediction = float(model.predict(features_df)[0])
        result = _build_prediction_output(raw_prediction)

        logger.info(
            "Predicted price=$%.2f for input=%s",
            result.prediction,
            input_data.model_dump(),
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict-batch", response_model=BatchPredictionOutput)
def predict_batch(batch_input: BatchPredictionInput):
    """Predict house prices for a batch of properties."""
    try:
        model = _get_loaded_model()
        features_df = pd.DataFrame([item.model_dump() for item in batch_input.instances])
        raw_predictions = model.predict(features_df)

        results = [_build_prediction_output(float(val)) for val in raw_predictions]
        logger.info("Batch prediction completed for %d houses", len(results))
        return BatchPredictionOutput(count=len(results), predictions=results)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Batch prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/model-info")
def model_info():
    """Return metadata about the loaded machine learning model."""
    _get_loaded_model()
    metadata = model_store.get("metadata") or {}
    return {
        "model_type": metadata.get("model_type", "Unknown"),
        "problem_type": metadata.get("problem_type", "regression"),
        "dataset": metadata.get("dataset", "Synthetic Housing Dataset"),
        "features": metadata.get("features", DEFAULT_FEATURES),
        "target": metadata.get("target", "price"),
        "currency": metadata.get("currency", "USD"),
        "pipeline_steps": metadata.get("pipeline_steps", []),
        "training_samples": metadata.get("training_samples"),
        "test_samples": metadata.get("test_samples"),
        "test_mae": metadata.get("test_mae"),
        "test_rmse": metadata.get("test_rmse"),
        "test_r2": metadata.get("test_r2"),
    }


@app.get("/ui", response_class=HTMLResponse)
def web_ui():
    """Simple interactive HTML form for testing the /predict endpoint."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>House Price Prediction UI</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 520px; margin: 40px auto; padding: 0 16px; background: #f8fafc; color: #1e293b; }
    .card { background: #fff; padding: 24px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
    h1 { font-size: 1.4rem; margin-top: 0; }
    label { display: block; margin-top: 12px; font-weight: bold; font-size: 0.9rem; }
    input { width: 100%; padding: 8px; margin-top: 4px; box-sizing: border-box; border: 1px solid #cbd5e1; border-radius: 6px; }
    button { margin-top: 18px; width: 100%; padding: 10px; background: #2563eb; color: #fff; border: none; border-radius: 6px; font-size: 1rem; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    .result { margin-top: 18px; padding: 14px; border-radius: 6px; background: #eff6ff; border: 1px solid #bfdbfe; display: none; }
    .error { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
  </style>
</head>
<body>
  <div class="card">
    <h1>House Price Predictor</h1>
    <p>Enter property details to estimate the house price using the FastAPI ML model.</p>
    <form id="predictForm">
      <label for="square_footage">Square Footage (sq ft)</label>
      <input type="number" step="10" id="square_footage" value="2000" required />
      <label for="bedrooms">Bedrooms</label>
      <input type="number" step="1" id="bedrooms" value="3" required />
      <label for="bathrooms">Bathrooms</label>
      <input type="number" step="0.5" id="bathrooms" value="2" required />
      <label for="age">House Age (years)</label>
      <input type="number" step="1" id="age" value="10" required />
      <button type="submit">Predict House Price</button>
    </form>
    <div id="result" class="result"></div>
  </div>
  <script>
    document.getElementById("predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const resultBox = document.getElementById("result");
      const payload = {
        square_footage: parseFloat(document.getElementById("square_footage").value),
        bedrooms: parseInt(document.getElementById("bedrooms").value, 10),
        bathrooms: parseFloat(document.getElementById("bathrooms").value),
        age: parseInt(document.getElementById("age").value, 10)
      };
      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        resultBox.style.display = "block";
        if (!res.ok) {
          resultBox.className = "result error";
          resultBox.innerHTML = "<strong>Error:</strong> " + JSON.stringify(data.detail);
          return;
        }
        resultBox.className = "result";
        const fmt = (n) => "$" + Number(n).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        let html = "<strong>Predicted Price:</strong> " + fmt(data.prediction);
        if (data.price_range) {
          html += "<br><strong>95% Estimated Range:</strong> " + fmt(data.price_range.low) + " – " + fmt(data.price_range.high);
        }
        if (data.confidence !== null && data.confidence !== undefined) {
          html += "<br><strong>Model R² Reliability:</strong> " + data.confidence;
        }
        resultBox.innerHTML = html;
      } catch (err) {
        resultBox.style.display = "block";
        resultBox.className = "result error";
        resultBox.textContent = "Request failed: " + err.message;
      }
    });
  </script>
</body>
</html>"""
