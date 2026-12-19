# Project 1: ML Model Inference with FastAPI (Option B — House Price Prediction)

A FastAPI web service that serves a trained scikit-learn regression pipeline (`model.pkl`) to predict house prices from four property features: `square_footage`, `bedrooms`, `bathrooms`, and `age`.

## 1. Problem Description

Given four numerical house attributes:
- `square_footage` (living area in sq ft)
- `bedrooms` (count)
- `bathrooms` (count, including half-baths such as `2.5`)
- `age` (building age in years)

the API predicts the estimated house price in USD along with an approximate 95% prediction range (`price_range`) and model $R^2$ reliability score (`confidence`).

- **Problem Type:** Regression (continuous target `price`)
- **Dataset:** Reproducible synthetic housing dataset (1,000 samples) generated in `train_model.py` matching Option B's 4 input features (`square_footage`, `bedrooms`, `bathrooms`, `age`).

## 2. Model Choice Justification

In `train_model.py`, two regression pipelines are supported on an 80/20 train/test split (`seed=42`):
1. `Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())])` (via `scikit-learn`)
2. `Pipeline([("scaler", StandardScaler()), ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))])` (via `scikit-learn`)

If `scikit-learn` compiled binaries are unavailable or blocked (for example, by Windows 11 Application Control), `train_model.py` automatically falls back to `NumpyLinearRegressionPipeline` in `regression_model.py`, which performs the exact same Z-score scaling and Ordinary Least Squares (`np.linalg.lstsq`) Linear Regression using `numpy`.

Why this design:
- **Matches the problem:** Housing prices increase with size/rooms and depreciate with age—`LinearRegression` directly models additive linear relationships while `RandomForestRegressor` checks for non-linear patterns when `scikit-learn` is available; the model with the lowest test RMSE is automatically saved.
- **No data leakage:** Z-score scaling is fit **only** on the training split and bundled inside `model.pkl` so incoming API requests are transformed using the exact training mean and standard deviation.
- **Single serialized artifact:** `joblib.dump(best_pipeline, "model.pkl")` saves both the scaler and the regressor together.

## 3. Project Structure

```text
project1-fastapi-ml-inference/
├── main.py                                     # FastAPI application (endpoints, Pydantic schemas, startup loading, UI)
├── train_model.py                              # Synthetic dataset generation, split, evaluation, and model serialization
├── regression_model.py                         # Pure-NumPy OLS Linear Regression pipeline fallback (Windows 11 safe)
├── test_api.py                                 # Automated live-server endpoint verification tests (zero extra deps)
├── requirements.txt                            # Minimal Python dependencies
├── model.pkl                                   # Generated after running train_model.py
├── model_metadata.json                         # Generated metadata (MAE, RMSE, R2, features)
├── Project1_FastAPI_ML_Inference_Viva_Guide.md # Detailed project & lecturer viva preparation document
└── README.md                                   # Documentation and usage examples
```

## 4. How to Run (Windows 11 / VirtualBox VM)

### Step 1: Create & Activate Virtual Environment
On **Windows 11** (PowerShell):
```powershell
cd project1-fastapi-ml-inference
python -m venv venv
.\venv\Scripts\Activate.ps1
```
On **Ubuntu/Debian Linux**:
```bash
cd project1-fastapi-ml-inference
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies
```powershell
pip install -r requirements.txt
```
> **Windows 11 Note:** On Windows 11 systems where Application Control blocks `scikit-learn`'s compiled `murmurhash` binary, `train_model.py` automatically falls back to `NumpyLinearRegressionPipeline` (`regression_model.py`), so everything runs cleanly using `fastapi`, `uvicorn`, `pandas`, `numpy`, and `joblib`.

### Step 3: Train & Save the Model (`model.pkl`)
```powershell
python train_model.py
```
This generates the 1,000-sample synthetic dataset, trains and evaluates the regression model, and creates `model.pkl` and `model_metadata.json`.

Verified Windows 11 evaluation results (`LinearRegression (NumPy OLS)`):
- **MAE:** `$13,672.90`
- **RMSE:** `$16,844.64`
- **$R^2$ Score:** `0.9948`

### Step 4: Start the FastAPI Server
```bash
uvicorn main:app --reload
```
If running inside a **VirtualBox VM** (Windows 11 or Linux) and accessing from your **host browser** (with VirtualBox NAT Port Forwarding `Host 8000 -> Guest 8000` or Bridged Adapter), bind to `0.0.0.0`:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 5: Open Interactive Docs & Test UI
- **Swagger UI (`/docs`):** `http://localhost:8000/docs`
- **ReDoc (`/redoc`):** `http://localhost:8000/redoc`
- **Simple HTML Test Form (`/ui`):** `http://localhost:8000/ui`

### Step 6: Run Automated Tests (Optional)
```bash
python test_api.py
```

## 5. API Endpoints & Usage Examples

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health check confirming API and model readiness |
| `POST` | `/predict` | Predict house price for a single property |
| `POST` | `/predict-batch` | Predict house prices for multiple properties (1–100 items) |
| `GET` | `/model-info` | Return model type, features, and test metrics (MAE, RMSE, $R^2$) |
| `GET` | `/ui` | Interactive HTML form for manual browser testing |

### Example 1: Mid-Size Family Home (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "square_footage": 2000,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 10
  }'
```
Verified JSON response:
```json
{
  "prediction": 475299.26,
  "currency": "USD",
  "confidence": 0.9948,
  "price_range": {
    "low": 442283.77,
    "high": 508314.75
  }
}
```

### Example 2: Larger Newer Home (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "square_footage": 3500,
    "bedrooms": 5,
    "bathrooms": 3.5,
    "age": 2
  }'
```
Verified JSON response:
```json
{
  "prediction": 818612.4,
  "currency": "USD",
  "confidence": 0.9948,
  "price_range": {
    "low": 785596.91,
    "high": 851627.89
  }
}
```

### Windows PowerShell Example (`Invoke-RestMethod`)
In Windows 11 PowerShell, use `Invoke-RestMethod` (or `curl.exe`):
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body '{"square_footage": 2000, "bedrooms": 3, "bathrooms": 2, "age": 10}'
```

### Example 3: Batch Prediction (`POST /predict-batch`)
```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [
      {"square_footage": 2000, "bedrooms": 3, "bathrooms": 2, "age": 10},
      {"square_footage": 3500, "bedrooms": 5, "bathrooms": 3.5, "age": 2}
    ]
  }'
```

## 6. Assumptions & Limitations

- **Synthetic Data Scope:** The model is trained on synthetic housing data generated from a simplified linear pricing model with Gaussian noise, so predictions reflect the synthetic formula rather than a specific city's real-estate market.
- **4-Feature Simplicity:** Important real-world factors such as neighborhood/location, lot size, school district, and renovation condition are not included.
- **Valid Input Bounds:** Pydantic enforces `square_footage` in `(200, 20000]`, `bedrooms` in `[1, 20]`, `bathrooms` in `[1.0, 20.0]`, and `age` in `[0, 200]`.
- **Environment Match:** Always run `python train_model.py` inside the same Python environment (Windows 11 or VirtualBox VM) where `uvicorn main:app` runs so `model.pkl` matches your installed package versions.
- **Local Development Scope:** No authentication, HTTPS, or rate limiting is enabled; a reverse proxy and API auth would be required for production deployment.
