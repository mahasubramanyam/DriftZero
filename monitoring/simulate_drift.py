"""Append synthetic drifted traffic to data/production_logs.csv.

Simulates a pricing shock + product change: much higher spend, shorter
tenure, more tickets/late payments, lower satisfaction. Run this, then
`python monitoring/detect_drift.py` to watch the self-healing trigger fire.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate_data import generate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "production_logs.csv"


def main(n: int = 600, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    drifted = generate(n, seed=seed)
    drifted["monthly_spend"] = (drifted["monthly_spend"] * 2.2 + 80).clip(10, 500).round(2)
    drifted["total_spend"] = (drifted["monthly_spend"] * drifted["tenure_months"]).round(2)
    drifted["tenure_months"] = (drifted["tenure_months"] * 0.35).clip(0, 120).astype(int)
    drifted["support_tickets"] = (drifted["support_tickets"] + rng.integers(6, 12, n)).clip(0, 30)
    drifted["late_payments"] = (drifted["late_payments"] + rng.integers(3, 7, n)).clip(0, 24)
    drifted["satisfaction_score"] = (drifted["satisfaction_score"] - 1).clip(1, 5)
    drifted["contract_type"] = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.9, 0.07, 0.03])
    rows = drifted.drop(columns=["churn"]).copy()
    rows["churn_probability"] = 0.8
    rows["timestamp"] = "simulated-drift"
    write_header = not LOG.exists()
    rows.to_csv(LOG, mode="a", header=write_header, index=False)
    print(f"Appended {n} drifted rows -> {LOG}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    main(n)
