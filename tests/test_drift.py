"""Drift math must flag injected drift and stay calm on identical distributions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "monitoring"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detect_drift import compute_drift  # noqa: E402
from generate_data import generate  # noqa: E402


def test_no_drift_on_same_distribution():
    ref = generate(1500, seed=1)
    cur = ref.sample(800, random_state=2).reset_index(drop=True)
    report = compute_drift(ref, cur)
    assert not report["drift_detected"], report["psi"]


def test_drift_detected_on_shifted_distribution():
    ref = generate(1500, seed=1)
    cur = generate(800, seed=3)
    cur["monthly_spend"] = cur["monthly_spend"] * 2.2 + 80   # price shock
    cur["tenure_months"] = (cur["tenure_months"] * 0.3).clip(0, 120)
    cur["support_tickets"] = cur["support_tickets"] + 9
    report = compute_drift(ref, cur)
    assert report["drift_detected"], report["psi"]
    assert report["psi"]["monthly_spend"] > 0.2
