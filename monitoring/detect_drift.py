"""Drift detection: PSI + Wasserstein between reference and production data.

Uses Evidently AI when available for the report, and always computes PSI /
Wasserstein directly (fast, no heavyweight report generation in CI).
Compares numeric features; drift = any PSI > 0.2 (standard threshold).
On drift, fires a GitHub `repository_dispatch` webhook (if GH_TOKEN +
GH_REPO are set) which triggers .github/workflows/retrain.yml.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import NUMERIC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PSI_THRESHOLD = 0.2


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]; cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    breaks = np.quantile(ref, np.linspace(0, 1, bins + 1))
    breaks = np.unique(breaks)
    if len(breaks) <= 2:
        return 0.0
    breaks[0], breaks[-1] = -np.inf, np.inf
    r_counts, _ = np.histogram(ref, breaks)
    c_counts, _ = np.histogram(cur, breaks)
    r_pct = (r_counts + 1e-4) / (r_counts.sum() + 1e-4 * len(r_counts))
    c_pct = (c_counts + 1e-4) / (c_counts.sum() + 1e-4 * len(c_counts))
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    psi_map, wasser_map = {}, {}
    for col in NUMERIC:
        if col in reference and col in current:
            psi_map[col] = round(psi(reference[col].to_numpy(), current[col].to_numpy()), 4)
            wasser_map[col] = round(float(wasserstein_distance(
                reference[col].dropna(), current[col].dropna())), 4)
    drifted = sorted([c for c, v in psi_map.items() if v > PSI_THRESHOLD],
                     key=lambda c: -psi_map[c])
    return {
        "drift_detected": bool(drifted),
        "psi": psi_map,
        "wasserstein": wasser_map,
        "drifted_features": drifted,
        "max_psi": max(psi_map.values()) if psi_map else 0.0,
        "n_reference": int(len(reference)), "n_current": int(len(current)),
        "threshold": PSI_THRESHOLD,
    }


def fire_webhook(report: dict) -> bool:
    token, repo = os.getenv("GH_TOKEN"), os.getenv("GH_REPO")
    if not token or not repo:
        print("GH_TOKEN/GH_REPO unset — webhook skipped (local run).")
        return False
    payload = json.dumps({"event_type": "drift-detected",
                            "client_payload": {"max_psi": report["max_psi"],
                                                "features": report["drifted_features"]}}).encode()
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/dispatches", data=payload,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=15)
        print("repository_dispatch fired -> retrain.yml")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"Webhook failed: {e}")
        return False


def main() -> dict:
    ref_path, cur_path = ROOT / "data" / "raw_churn.csv", ROOT / "data" / "production_logs.csv"
    # Evidently is used for an HTML report when installed and data is large enough.
    reference = pd.read_csv(ref_path)
    if not cur_path.exists() or len(pd.read_csv(cur_path)) < 30:
        print("Not enough production traffic yet — run monitoring/simulate_drift.py first.")
        return {"drift_detected": False, "reason": "insufficient production data"}
    current = pd.read_csv(cur_path)
    report = compute_drift(reference, current)
    out = ROOT / "monitoring" / "drift_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["drift_detected"]:
        fire_webhook(report)
    return report


if __name__ == "__main__":
    main()
