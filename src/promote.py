"""Promotion gate: promote candidate only if it beats current Production.

Compares the candidate run in MLflow against the Production-aliased model.
No Production model -> candidate is promoted automatically (first deploy).
Writes models/promotion_report.json for CI artifacts / audit.
"""
import json
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "models" / "promotion_report.json"


def main() -> bool:
    metrics_path = ROOT / "models" / "metrics.json"
    candidate = json.loads(metrics_path.read_text())
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    client = MlflowClient()

    try:
        prod = client.get_model_version_by_alias("driftzero-churn", "Production")
    except Exception:
        prod = None

    if prod is None:
        report = {"promoted": True, "reason": "no production model yet",
                  "candidate_roc_auc": candidate["roc_auc"]}
    else:
        prod_run = client.get_run(prod.run_id)
        prod_auc = float(prod_run.data.metrics.get("roc_auc", 0))
        better = candidate["roc_auc"] > prod_auc + 0.001
        report = {
            "promoted": better,
            "reason": "candidate beats production" if better else "candidate not better",
            "candidate_roc_auc": candidate["roc_auc"],
            "production_roc_auc": prod_auc,
            "production_version": prod.version,
        }
        if better:
            client.set_registered_model_alias("driftzero-churn", "Production", prod.version)
            # Alias the newest candidate version:
            versions = client.search_model_versions(f"name='driftzero-churn'")
            newest = max(versions, key=lambda v: int(v.version))
            client.set_registered_model_alias("driftzero-churn", "Production", newest.version)
            client.set_registered_model_alias("driftzero-churn", "Challenger", newest.version)
            report["promoted_version"] = newest.version

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report["promoted"]


if __name__ == "__main__":
    sys.exit(0 if main() else 0)  # gate decision is recorded, not a CI failure
