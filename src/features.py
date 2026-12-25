"""Shared feature definitions for DriftZero (single source of truth)."""
import numpy as np
import pandas as pd

TARGET = "churn"
FEATURES = [
    "age", "gender", "tenure_months", "monthly_spend", "total_spend",
    "support_tickets", "contract_type", "payment_method", "internet_service",
    "num_products", "late_payments", "distance_km", "satisfaction_score",
    "monthly_income", "family_members",
]
NUMERIC = [
    "age", "tenure_months", "monthly_spend", "total_spend", "support_tickets",
    "num_products", "late_payments", "distance_km", "satisfaction_score",
    "monthly_income", "family_members",
]
CATEGORICAL = ["gender", "contract_type", "payment_method", "internet_service"]

# Valid ranges enforced by tests AND the API (Pydantic mirrors these).
RANGES = {
    "age": (18, 90), "tenure_months": (0, 120), "monthly_spend": (10, 500),
    "total_spend": (0, 60000), "support_tickets": (0, 30), "num_products": (1, 10),
    "late_payments": (0, 24), "distance_km": (0, 500), "satisfaction_score": (1, 5),
    "monthly_income": (500, 30000), "family_members": (1, 10),
}
CATEGORIES = {
    "gender": {"Female", "Male", "Other"},
    "contract_type": {"Month-to-month", "One year", "Two year"},
    "payment_method": {"Bank transfer", "Credit card", "Electronic check", "Mailed check"},
    "internet_service": {"DSL", "Fiber optic", "No"},
}


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["spend_per_month_avg"] = df["total_spend"] / (df["tenure_months"] + 1)
    df["tickets_per_year"] = df["support_tickets"] * 12 / (df["tenure_months"] + 1)
    df["is_month_to_month"] = (df["contract_type"] == "Month-to-month").astype(int)
    return df


ENGINEERED = ["spend_per_month_avg", "tickets_per_year", "is_month_to_month"]


def preprocess_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals, add engineered features. Deterministic cols."""
    out = add_engineered(df)
    out = pd.get_dummies(out, columns=CATEGORICAL, dummy_na=False)
    return out
