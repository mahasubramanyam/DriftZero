"""Generates a realistic synthetic Telecom/SaaS churn dataset (raw_churn.csv).

The labeling function is a transparent logistic model over known churn drivers
(month-to-month contracts, high monthly spend, support tickets, late payments,
low satisfaction, short tenure), so trained-model behaviour is interpretable.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "raw_churn.csv"


def generate(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(42, 14, n), 18, 90).round().astype(int)
    gender = rng.choice(["Female", "Male", "Other"], n, p=[0.48, 0.49, 0.03])
    tenure = np.clip(rng.exponential(26, n), 0, 120).round().astype(int)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.55, 0.10])
    payment = rng.choice(
        ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
        n, p=[0.30, 0.28, 0.27, 0.15],
    )
    base_spend = np.where(internet == "Fiber optic", 85, np.where(internet == "DSL", 55, 20))
    monthly_spend = np.clip(rng.normal(base_spend, 22), 10, 500).round(2)
    total_spend = (monthly_spend * tenure * rng.uniform(0.85, 1.15, n)).round(2)
    support_tickets = np.clip(rng.poisson(2.2 + (monthly_spend > 100) * 1.2, n), 0, 30)
    num_products = rng.integers(1, 7, n)
    late_payments = np.clip(rng.poisson(1.1, n), 0, 24)
    distance_km = np.clip(rng.exponential(45, n), 0, 500).round(1)
    satisfaction = np.clip(np.round(rng.normal(3.4, 0.9, n) - support_tickets * 0.08
                                     + late_payments * -0.05), 1, 5).astype(int)
    monthly_income = np.clip(rng.normal(5200, 2100, n), 500, 30000).round(2)
    family_members = rng.integers(1, 7, n)

    z = (
        1.15 * (contract == "Month-to-month")
        - 0.85 * (contract == "Two year")
        + 0.011 * monthly_spend
        + 0.16 * support_tickets
        + 0.22 * late_payments
        - 0.028 * tenure
        - 0.55 * (satisfaction - 3)
        + 0.02 * (age - 42) * 0.3
        - 0.10 * num_products
        - 1.55
    )
    p = 1 / (1 + np.exp(-z))
    churn = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "age": age, "gender": gender, "tenure_months": tenure,
        "monthly_spend": monthly_spend, "total_spend": total_spend,
        "support_tickets": support_tickets, "contract_type": contract,
        "payment_method": payment, "internet_service": internet,
        "num_products": num_products, "late_payments": late_payments,
        "distance_km": distance_km, "satisfaction_score": satisfaction,
        "monthly_income": monthly_income, "family_members": family_members,
        "churn": churn,
    })


if __name__ == "__main__":
    df = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows -> {OUT}  churn_rate={df.churn.mean():.3f}")
