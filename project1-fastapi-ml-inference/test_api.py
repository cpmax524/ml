"""
End-to-end verification tests for the House Price Prediction FastAPI application.
Starts a temporary uvicorn server on localhost:8011 and probes every endpoint
using Python's built-in urllib (bypassing system proxies, zero extra deps).
Run with: python test_api.py
"""

import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

BASE_URL = "http://127.0.0.1:8011"
OPENER = build_opener(ProxyHandler({}))
APP_DIR = Path(__file__).resolve().parent


def request_json(method: str, path: str, payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=5) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if path != "/ui" else body
    except HTTPError as err:
        body = err.read().decode("utf-8")
        return err.code, json.loads(body)


def wait_for_server(proc: subprocess.Popen, timeout_seconds: float = 15.0) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"uvicorn exited early ({proc.returncode}): {stderr_out}")
        try:
            status, _ = request_json("GET", "/")
            if status == 200:
                return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("FastAPI server did not become ready in time.")


def run_tests() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8011"],
        cwd=str(APP_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_server(proc)

        # 1. Health check
        status, health_data = request_json("GET", "/")
        assert status == 200 and health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True
        print("[PASS] GET / ->", health_data)

        # 2. Model metadata
        status, info_data = request_json("GET", "/model-info")
        assert status == 200 and info_data["problem_type"] == "regression"
        assert info_data["features"] == ["square_footage", "bedrooms", "bathrooms", "age"]
        print("[PASS] GET /model-info ->", info_data)

        # 3. Single prediction - Example 1
        sample_1 = {"square_footage": 2000.0, "bedrooms": 3, "bathrooms": 2.0, "age": 10}
        status, data_1 = request_json("POST", "/predict", sample_1)
        assert status == 200 and data_1["prediction"] > 0
        print("[PASS] POST /predict (Sample 1) ->", data_1)

        # 4. Single prediction - Example 2
        sample_2 = {"square_footage": 3500.0, "bedrooms": 5, "bathrooms": 3.5, "age": 2}
        status, data_2 = request_json("POST", "/predict", sample_2)
        assert status == 200 and data_2["prediction"] > data_1["prediction"]
        print("[PASS] POST /predict (Sample 2) ->", data_2)

        # 5. Batch prediction
        status, batch_data = request_json(
            "POST", "/predict-batch", {"instances": [sample_1, sample_2]}
        )
        assert status == 200 and batch_data["count"] == 2
        print("[PASS] POST /predict-batch ->", batch_data)

        # 6. Validation error handling (invalid input)
        status, err_data = request_json(
            "POST",
            "/predict",
            {"square_footage": 50.0, "bedrooms": 3, "bathrooms": 2.0, "age": -5},
        )
        assert status == 422, err_data
        print("[PASS] POST /predict (invalid input) -> HTTP 422")

        # 7. HTML UI endpoint
        status, ui_html = request_json("GET", "/ui")
        assert status == 200 and "House Price Predictor" in ui_html
        print("[PASS] GET /ui -> HTML form served")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    run_tests()
