"""DriftZero inference API.

- /predict : validated prediction + async logging of every request to
  data/production_logs.csv (the file the drift monitor reads).
- /health  : liveness + whether a trained model is loaded.
Falls back to a transparent heuristic scorer when no model artifact exists,
so the service (and tests) work before training / in restricted envs.
"""
import asyncio
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import add_engineered  # noqa: E402

MODEL_PATH = ROOT / "models" / "churn_model.joblib"
LOG_PATH = ROOT / "data" / "production_logs.csv"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

_bundle = None
if MODEL_PATH.exists():
    try:
        _bundle = joblib.load(MODEL_PATH)
    except Exception:
        _bundle = None

app = FastAPI(title="DriftZero Churn API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Customer(BaseModel):
    age: int = Field(ge=18, le=90)
    gender: Literal["Female", "Male", "Other"]
    tenure_months: int = Field(ge=0, le=120)
    monthly_spend: float = Field(ge=10, le=500)
    total_spend: float = Field(ge=0, le=60000)
    support_tickets: int = Field(ge=0, le=30)
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    payment_method: Literal["Bank transfer", "Credit card", "Electronic check", "Mailed check"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    num_products: int = Field(ge=1, le=10)
    late_payments: int = Field(ge=0, le=24)
    distance_km: float = Field(ge=0, le=500)
    satisfaction_score: int = Field(ge=1, le=5)
    monthly_income: float = Field(ge=500, le=30000)
    family_members: int = Field(ge=1, le=10)


def _heuristic(c: Customer) -> tuple[float, list[dict]]:
    """Transparent fallback scorer (mirrors the data-generating drivers)."""
    z = -1.55
    factors = []
    def add(name, pts, impact):
        nonlocal z
        z += pts
        factors.append({"factor": name, "impact": impact})
    if c.contract_type == "Month-to-month":
        add("Month-to-month contract", 1.15, "high")
    if c.contract_type == "Two year":
        add("Two-year contract (loyalty)", -0.85, "medium")
    z += 0.011 * c.monthly_spend
    if c.monthly_spend > 120:
        factors.append({"factor": "High monthly spend", "impact": "high"})
    add(f"{c.support_tickets} support tickets", 0.16 * c.support_tickets,
        "high" if c.support_tickets >= 5 else "medium")
    z += 0.22 * c.late_payments
    if c.late_payments >= 3:
        factors.append({"factor": "Frequent late payments", "impact": "high"})
    z += -0.028 * c.tenure_months
    if c.tenure_months < 6:
        factors.append({"factor": "New customer (<6 months)", "impact": "medium"})
    z += -0.55 * (c.satisfaction_score - 3)
    if c.satisfaction_score <= 2:
        factors.append({"factor": "Low satisfaction", "impact": "high"})
    z += -0.10 * c.num_products
    if c.num_products >= 4:
        factors.append({"factor": "Many products (embedded)", "impact": "medium"})
    p = 1 / (1 + pow(2.718281828, -z))
    factors = [f for f in factors if f["impact"] in {"high", "medium"}][:5] or \
              [{"factor": "No major risk drivers detected", "impact": "low"}]
    return float(p), factors


def _model_predict(c: Customer) -> float:
    df = pd.DataFrame([c.model_dump()])
    df = add_engineered(df)
    df = pd.get_dummies(df, columns=["gender", "contract_type", "payment_method", "internet_service"])
    cols = _bundle["feature_cols"]
    for col in cols:
        if col not in df.columns:
            df[col] = 0
    return float(_bundle["model"].predict_proba(df[cols])[:, 1][0])


def _risk(p: float) -> str:
    return "High" if p >= 0.65 else "Medium" if p >= 0.35 else "Low"


def _log(c: Customer, p: float) -> None:
    row = {**c.model_dump(), "churn_probability": p,
           "timestamp": datetime.now(timezone.utc).isoformat()}
    write_header = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None,
            "model": "xgboost" if _bundle else "heuristic-fallback"}


@app.post("/predict")
async def predict(c: Customer):
    if _bundle is not None:
        p = _model_predict(c)
        _, factors = _heuristic(c)  # explainability stays transparent
        source = "xgboost"
    else:
        p, factors = _heuristic(c)
        source = "heuristic-fallback"
    asyncio.create_task(asyncio.to_thread(_log, c, p))
    return {"churn_probability": round(p, 4), "risk_level": _risk(p),
            "key_factors": factors, "model_source": source}
