"""Train XGBoost churn model, log to MLflow, save artifact + metrics.

Promotion is handled separately by src/promote.py so the gate is explicit
and auditable in CI.
"""
import json
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import TARGET, preprocess_for_training  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw_churn.csv"
MODEL_DIR = ROOT / "models"
METRICS_PATH = MODEL_DIR / "metrics.json"
ARTIFACT = MODEL_DIR / "churn_model.joblib"

PARAMS = dict(
    n_estimators=350, max_depth=5, learning_rate=0.05, subsample=0.9,
    colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss",
    random_state=42, n_jobs=4,
)


def main(seed: int = 42) -> dict:
    df = pd.read_csv(DATA)
    X = preprocess_for_training(df).drop(columns=[c for c in [TARGET] if c in df.columns])
    X = X.drop(columns=[col for col in X.columns if X[col].dtype == object], errors="ignore")
    y = df[TARGET]
    # Align: preprocess kept target out (it only one-hots categoricals), ensure order
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = XGBClassifier(**PARAMS)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
        "precision_at_05": float(prec[0]) if len(prec) else 0.0,
        "avg_precision_curve_area": float(__import__("numpy").trapz(rec[::-1], prec[::-1])),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "churn_rate": float(y.mean()),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    feature_cols = list(X.columns)
    joblib.dump({"model": model, "feature_cols": feature_cols}, ARTIFACT)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    mlflow.set_tracking_uri(f"file:{(ROOT / 'mlruns').as_posix()}")
    mlflow.set_experiment("driftzero-churn")
    with mlflow.start_run(run_name=f"xgb-seed{seed}"):
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, artifact_path="model",
                                 registered_model_name="driftzero-churn")
    print(json.dumps(metrics, indent=2))
    print(f"Saved -> {ARTIFACT}")
    return metrics


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    main(seed)
