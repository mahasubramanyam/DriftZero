"""API smoke tests — run against the app with a starter model if present."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from api.main import app  # noqa: E402

client = TestClient(app)

PAYLOAD = {
    "age": 35, "gender": "Female", "tenure_months": 12, "monthly_spend": 95.0,
    "total_spend": 1140.0, "support_tickets": 4, "contract_type": "Month-to-month",
    "payment_method": "Credit card", "internet_service": "Fiber optic",
    "num_products": 2, "late_payments": 2, "distance_km": 30.0,
    "satisfaction_score": 2, "monthly_income": 4500.0, "family_members": 2,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_shape():
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert isinstance(body["key_factors"], list) and body["key_factors"]


def test_predict_rejects_out_of_range():
    bad = {**PAYLOAD, "age": 5, "satisfaction_score": 99}
    assert client.post("/predict", json=bad).status_code == 422
