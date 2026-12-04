import json
import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Absolute paths built from __file__ so artifacts load regardless of CWD
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_PATH = os.path.join(BASE_DIR, "models", "pipeline.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")

pipeline = joblib.load(PIPELINE_PATH)
with open(METRICS_PATH, "r", encoding="utf-8") as f:
    metrics_data = json.load(f)

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

NUMERIC_BOUNDS = {
    "age": (1.0, 120.0),
    "trestbps": (80.0, 250.0),
    "chol": (100.0, 600.0),
    "thalach": (60.0, 220.0),
    "oldpeak": (0.0, 7.0),
}

CATEGORICAL_ALLOWED = {
    "sex": {0, 1},
    "cp": {0, 1, 2, 3},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {0, 1, 2},
    "ca": {0, 1, 2, 3},
    "thal": {1, 2, 3},
}


def get_template_metrics() -> dict:
    """Build display metrics dictionary from models/metrics.json."""
    chosen_model = metrics_data["chosen_model"]
    cv_stats = metrics_data["cv_results"][chosen_model]
    holdout = metrics_data["holdout_metrics"]
    return {
        "model_name": chosen_model,
        "cv_accuracy": f"{cv_stats['accuracy_mean'] * 100:.1f}% ± {cv_stats['accuracy_std'] * 100:.1f}%",
        "cv_roc_auc": f"{cv_stats['roc_auc_mean']:.4f} ± {cv_stats['roc_auc_std']:.4f}",
        "holdout_size": int(metrics_data["holdout_size"]),
        "holdout_recall": f"{holdout['recall'] * 100:.1f}%",
    }


def validate_and_parse_inputs(data: dict) -> tuple[dict | None, str | None]:
    """Validate all 13 clinical inputs against bounds and allowed categories."""
    parsed = {}
    for feature in FEATURE_NAMES:
        raw_val = data.get(feature)
        if raw_val is None or isinstance(raw_val, bool) or str(raw_val).strip() == "":
            return None, f"Missing value for field: {feature}"

        try:
            num_val = float(raw_val)
        except (ValueError, TypeError):
            return None, f"Invalid numeric input for '{feature}': {raw_val!r}"

        if not math.isfinite(num_val):
            return None, f"Non-finite value not allowed for '{feature}': {raw_val!r}"

        if feature in NUMERIC_BOUNDS:
            low, high = NUMERIC_BOUNDS[feature]
            if num_val < low or num_val > high:
                return None, f"Value for '{feature}' must be between {low:g} and {high:g} (got {num_val:g})"
            parsed[feature] = num_val
        else:
            allowed = CATEGORICAL_ALLOWED[feature]
            if not num_val.is_integer() or int(num_val) not in allowed:
                return None, (
                    f"Invalid category for '{feature}': {raw_val!r}. "
                    f"Allowed values: {sorted(allowed)}"
                )
            parsed[feature] = int(num_val)

    return parsed, None


@app.route("/")
def home():
    return render_template("index.html", metrics=get_template_metrics())


@app.route("/predict", methods=["POST"])
def predict():
    if request.is_json:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON payload"}), 400
    else:
        data = request.form

    parsed, error = validate_and_parse_inputs(data)
    if error:
        return jsonify({"error": error}), 400

    input_data = pd.DataFrame([[parsed[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)

    # Full pipeline handles imputation, scaling, and classification
    probability = float(pipeline.predict_proba(input_data)[0][1])
    risk_level = "High" if probability >= 0.5 else "Low"
    prediction = 1 if probability >= 0.5 else 0
    risk_percentage = round(probability * 100, 1)

    # General clinical reference range flags (not model feature attributions)
    reference_flags = []
    if parsed["trestbps"] > 140:
        reference_flags.append(f"Elevated Resting BP ({int(parsed['trestbps'])} mmHg > 140)")
    if parsed["chol"] > 240:
        reference_flags.append(f"Elevated Cholesterol ({int(parsed['chol'])} mg/dL > 240)")
    if parsed["thalach"] < 120:
        reference_flags.append(f"Low Max Heart Rate ({int(parsed['thalach'])} BPM < 120)")
    if parsed["oldpeak"] >= 1.5:
        reference_flags.append(f"Elevated ST Depression ({parsed['oldpeak']} >= 1.5)")
    if parsed["cp"] in (0, 1):
        reference_flags.append("Angina-type chest pain reported")

    response_payload = {
        "result": str(prediction),
        "probability": risk_percentage,
        "risk_level": risk_level,
        "reference_flags": reference_flags,
    }

    if request.is_json:
        return jsonify(response_payload)

    return render_template(
        "index.html",
        metrics=get_template_metrics(),
        result=str(prediction),
        probability=risk_percentage,
    )


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG") == "1"
    app.run(port=3000, debug=debug_mode)
