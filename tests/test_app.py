import json
import os
import sys

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.app import app  # noqa: E402

# Real rows from data/raw/heart.csv recoded to match the web form encoding
LOW_RISK_PRESET = {
    "age": 41,
    "sex": 0,
    "cp": 1,
    "trestbps": 130,
    "chol": 204,
    "fbs": 0,
    "restecg": 2,
    "thalach": 172,
    "exang": 0,
    "oldpeak": 1.4,
    "slope": 0,
    "ca": 0,
    "thal": 1,
}

HIGH_RISK_PRESET = {
    "age": 67,
    "sex": 1,
    "cp": 3,
    "trestbps": 160,
    "chol": 286,
    "fbs": 0,
    "restecg": 2,
    "thalach": 108,
    "exang": 1,
    "oldpeak": 1.5,
    "slope": 1,
    "ca": 3,
    "thal": 1,
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_presets_return_200_and_expected_levels(client):
    low_resp = client.post("/predict", json=LOW_RISK_PRESET)
    assert low_resp.status_code == 200
    low_data = low_resp.get_json()
    assert low_data["risk_level"] == "Low"
    assert low_data["result"] == "0"
    assert 0 <= low_data["probability"] <= 100
    assert low_data["probability"] < 10.0
    assert "reference_flags" in low_data
    assert "risk_factors" not in low_data
    assert "Angina-type chest pain reported" in low_data["reference_flags"]

    high_resp = client.post("/predict", json=HIGH_RISK_PRESET)
    assert high_resp.status_code == 200
    high_data = high_resp.get_json()
    assert high_data["risk_level"] == "High"
    assert high_data["result"] == "1"
    assert 0 <= high_data["probability"] <= 100
    assert high_data["probability"] > 90.0
    assert "reference_flags" in high_data
    assert "risk_factors" not in high_data
    assert "Angina-type chest pain reported" not in high_data["reference_flags"]


def test_missing_field_returns_400(client):
    payload = dict(LOW_RISK_PRESET)
    del payload["chol"]
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "chol" in resp.get_json()["error"]


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("age", 0),
        ("age", 121),
        ("trestbps", 79),
        ("trestbps", 251),
        ("chol", 99),
        ("chol", 601),
        ("thalach", 59),
        ("thalach", 221),
        ("oldpeak", -0.1),
        ("oldpeak", 7.1),
        ("age", "NaN"),
        ("oldpeak", "inf"),
        ("chol", "-inf"),
    ],
)
def test_out_of_range_or_non_finite_returns_400(client, field, bad_value):
    payload = dict(LOW_RISK_PRESET)
    payload[field] = bad_value
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "field,bad_category",
    [
        ("cp", 4),
        ("sex", 2),
        ("fbs", 2),
        ("restecg", 3),
        ("exang", -1),
        ("slope", 3),
        ("ca", 4),
        ("thal", 7),
        ("cp", 1.5),
    ],
)
def test_invalid_category_returns_400(client, field, bad_category):
    payload = dict(LOW_RISK_PRESET)
    payload[field] = bad_category
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400


def test_non_numeric_input_returns_400(client):
    payload = dict(LOW_RISK_PRESET)
    payload["age"] = "fifty"
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "age" in resp.get_json()["error"]


def test_home_renders_metrics_from_json(client):
    with open(os.path.join(ROOT_DIR, "models", "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    assert metrics["chosen_model"] in html
    assert f"n={metrics['holdout_size']}" in html
    assert "90.16%" not in html
    assert "0.9481" not in html
    assert "Random Forest" not in html
    assert "Educational project trained on 303 patients (UCI Cleveland)." in html
