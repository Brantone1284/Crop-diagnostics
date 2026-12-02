import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

from main import FeatureEngineer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "crop_yield_model.joblib"
METRICS_PATH = BASE_DIR / "outputs" / "metrics.json"
DIAGNOSTICS_PATH = BASE_DIR / "outputs" / "diagnostics.png"

FEATURES = (
    "rainfall_mm",
    "soil_quality_index",
    "farm_size_hectares",
    "sunlight_hours",
    "fertilizer_kg",
)

# Models trained by main.py serialize this transformer as __main__.FeatureEngineer.
setattr(sys.modules["__main__"], "FeatureEngineer", FeatureEngineer)

app = Flask(__name__)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
if not METRICS_PATH.is_file():
    raise FileNotFoundError(f"Model metrics not found: {METRICS_PATH}")

model = joblib.load(MODEL_PATH)
with METRICS_PATH.open(encoding="utf-8") as metrics_file:
    metrics = json.load(metrics_file)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/metrics")
def get_metrics():
    return jsonify(metrics)


@app.get("/api/diagnostics")
def get_diagnostics():
    if not DIAGNOSTICS_PATH.is_file():
        return jsonify({"error": "The diagnostics chart is not available."}), 404
    return send_file(DIAGNOSTICS_PATH, mimetype="image/png")


@app.post("/api/predict")
def predict():
    if not request.is_json:
        return jsonify({"error": "Send prediction inputs as JSON."}), 415

    payload = request.get_json()
    if not isinstance(payload, dict):
        return jsonify({"error": "Prediction inputs must be a JSON object."}), 400

    values = {}
    for feature in FEATURES:
        raw_value = payload.get(feature)
        if isinstance(raw_value, bool) or raw_value is None:
            return jsonify({"error": f"Enter a numeric value for {feature}."}), 400
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return jsonify({"error": f"Enter a numeric value for {feature}."}), 400
        if not math.isfinite(value):
            return jsonify({"error": f"{feature} must be a finite number."}), 400
        values[feature] = value

    if values["rainfall_mm"] < 0:
        return jsonify({"error": "Rainfall cannot be negative."}), 400
    if not 1 <= values["soil_quality_index"] <= 10:
        return jsonify({"error": "Soil quality must be between 1 and 10."}), 400
    if values["farm_size_hectares"] <= 0:
        return jsonify({"error": "Farm size must be greater than zero."}), 400
    if not 0 <= values["sunlight_hours"] <= 24:
        return jsonify({"error": "Sunlight hours must be between 0 and 24."}), 400
    if values["fertilizer_kg"] < 0:
        return jsonify({"error": "Fertilizer cannot be negative."}), 400

    prediction = float(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
    return jsonify(
        {
            "prediction": prediction,
            "model": metrics.get("selected_model", "Trained crop-yield model"),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
