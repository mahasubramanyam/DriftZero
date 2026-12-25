<div align="center">

# DriftZero

### The self-healing customer churn pipeline

**Predict churn → watch every prediction for drift → retrain automatically → promote only if the new model actually wins.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com)
[![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD%2FCT-2088FF?logo=githubactions&logoColor=white)](.github/workflows)
[![Vercel Live Demo](https://img.shields.io/badge/Vercel-Live%20Demo-000000?logo=vercel&logoColor=white)](https://drift-zero.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[🔴 Live Demo](https://drift-zero.vercel.app)** · [Architecture](#-architecture) · [Quickstart](#-quickstart) · [API](#-api) · [Drift Walkthrough](#-drift-detection--self-healing-walkthrough) · [Resume Highlights](#-resume--interview-highlights)

> **Try it in 10 seconds:** open the live demo, move the sliders, watch the risk gauge react — then press **“Simulate Data Drift”** and watch the pipeline heal itself.

</div>

---

## Why DriftZero?

Most portfolio churn models stop at a notebook. DriftZero is built like a system a company would actually keep:

| Problem in the real world | How DriftZero answers it |
|---|---|
| “The model silently rotted for 3 months” | Every prediction is logged; Evidently computes **PSI + Wasserstein** against the training reference |
| “Retraining is a manual, scary event” | Drift breach fires a `repository_dispatch` webhook → GitHub Actions **CT pipeline** retrains end-to-end |
| “New model is worse but got deployed” | A **promotion gate** compares candidate vs Production in the MLflow registry — no win, no deploy |
| “Bad data reached training” | **Pytest data gates** (schema, nulls, ranges, categories) run before training in CI *and* in the retrain workflow |
| “Demo backend is asleep” | The Vercel frontend ships a transparent **client-side fallback scorer** and says so in the UI |

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Day0["Day 0 — Build"]
        D["raw_churn.csv<br/>(DVC-tracked)"] --> T["Pytest data gates<br/>schema · nulls · ranges"]
        T --> TR["XGBoost training<br/>MLflow tracking"]
    end
    subgraph Day1["Day 1 — Serve"]
        TR --> REG[("MLflow Registry<br/>Production alias")]
        REG --> API["FastAPI /predict<br/>Pydantic-validated"]
        API --> LOG[("production_logs.csv")]
        API --> UI["Vercel Demo<br/>React + Tailwind"]
    end
    subgraph Day2["Day 2 — Monitor & heal"]
        LOG --> EV["Evidently drift check<br/>PSI + Wasserstein"]
        EV -->|"PSI > 0.20"| WH{{"repository_dispatch<br/>webhook"}}
        WH --> CT["GitHub Actions CT<br/>retrain.yml"]
        CT --> T2["Pytest gate → Retrain"]
        T2 --> GATE{"Candidate beats<br/>Production?"}
        GATE -->|"yes"| REG
        GATE -->|"no"| OLD["Keep current Production"]
    end
```

**Day 0 — Build:** versioned data + validation gates before any training.
**Day 1 — Train & serve:** MLflow-tracked XGBoost behind a validated, containerised API that logs traffic.
**Day 2 — Monitor & heal:** drift detection closes the loop through CI/CD/CT — automatically, but never blindly.

---

## 🚀 Quickstart

<details>
<summary><b>Click to expand — run it locally in ~2 minutes</b></summary>

```bash
git clone https://github.com/mahasubramanyam/DriftZero.git
cd DriftZero

# 1 · Python environment + data
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/generate_data.py        # -> data/raw_churn.csv (8,000 customers)

# 2 · Data gates (must pass before training)
pytest tests/test_data.py -q

# 3 · Train + register in MLflow
python src/train.py                # -> models/churn_model.joblib + metrics.json
python src/promote.py              # promotion gate vs Production

# 4 · Serve the API
uvicorn api.main:app --reload --port 8000
curl localhost:8000/health

# — or with Docker —
docker compose up --build
```

Frontend demo (dev):

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
```

</details>

---

## 🔌 API

<details>
<summary><b>Click to expand — endpoints & curl examples</b></summary>

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness + which scorer is loaded (`xgboost` or fallback) |
| `/predict` | POST | Churn probability, risk level, key factors; request is logged for drift monitoring |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "age": 35, "gender": "Female", "tenure_months": 12, "monthly_spend": 95,
  "total_spend": 1140, "support_tickets": 4, "contract_type": "Month-to-month",
  "payment_method": "Credit card", "internet_service": "Fiber optic",
  "num_products": 2, "late_payments": 2, "distance_km": 30,
  "satisfaction_score": 2, "monthly_income": 4500, "family_members": 2
}'
# {"churn_probability": 0.71, "risk_level": "High", "key_factors": [...], "model_source": "xgboost"}
```

Responses are range-validated by Pydantic (422 on out-of-range input), and CORS is open so the Vercel demo can call a deployed backend via `VITE_API_URL`.

</details>

---

## 📉 Drift Detection & Self-Healing Walkthrough

<details>
<summary><b>Click to expand — simulate drift and watch it heal</b></summary>

```bash
# 1 · Inject a pricing shock + support surge into "production" traffic
python monitoring/simulate_drift.py

# 2 · Evidently-style PSI / Wasserstein check vs the training reference
python monitoring/detect_drift.py
# -> monitoring/drift_report.json  (drift_detected: true, max_psi >> 0.20)
# -> if GH_TOKEN/GH_REPO are set, fires repository_dispatch -> retrain.yml

# 0 · Or just press "Simulate Data Drift" in the live demo 🙂
```

Thresholds follow industry convention: **PSI < 0.10** stable, **0.10–0.20** watch, **> 0.20** drift → retrain. The CT workflow (`retrain.yml`) re-runs the pytest data gate, retrains, and the promotion gate in `src/promote.py` only moves the `Production` alias if the candidate's ROC-AUC actually improves.

On the live demo, the **Drift & Self-Healing Simulator** animates the full chain:
`Drift Detected → Webhook Fired → Pytest Gate → Retraining → New Model Promoted`.

</details>

---

## 📁 Project Structure

```
DriftZero/
├── data/                  # raw_churn.csv (DVC) + logged production traffic
├── src/
│   ├── generate_data.py   # realistic synthetic telecom churn data
│   ├── features.py        # single source of truth: features, ranges, categories
│   ├── train.py           # XGBoost + MLflow logging
│   └── promote.py         # promotion gate vs Production alias
├── api/main.py            # FastAPI /predict + /health, async request logging
├── monitoring/
│   ├── detect_drift.py    # PSI + Wasserstein + repository_dispatch webhook
│   └── simulate_drift.py  # inject synthetic drifted traffic
├── tests/                 # data gates · API smoke · drift math
├── frontend/@(Vercel)     # React + Tailwind dark-mode demo (predictor + simulator)
├── .github/workflows/     # ci.yml (pytest + Docker) · retrain.yml (CT)
├── Dockerfile             # multi-stage, non-root runtime
└── docker-compose.yml
```

---

## 🧪 Testing & Verification

```bash
pytest -q                  # data gates + API + drift tests
python src/train.py        # metrics written to models/metrics.json
docker compose up --build  # API on :8000
cd frontend && npm run build
```

GitHub Actions runs the same gates on every push (`ci.yml`), including a Docker build check. The retrain workflow is triggered by `workflow_dispatch` or the drift webhook (`repository_dispatch`).

---

## 🎓 Resume / Interview Highlights

<details>
<summary><b>Click to expand — talking points for interviews</b></summary>

- **End-to-end MLOps lifecycle (Day 0/1/2):** data versioning (DVC) → training & registry (MLflow) → containerised serving (FastAPI/Docker) → monitoring (Evidently PSI/Wasserstein) → **continuous training** via GitHub Actions.
- **Promotion gates as a safety pattern:** explain why “auto-retrain” without a gate is dangerous, and how alias-based promotion (`Production` vs challenger) makes rollbacks trivial.
- **Drift math you can defend:** PSI bins, the 0.10/0.20 thresholds, and why Wasserstein complements PSI on continuous spend features.
- **Data contracts:** the same ranges/categories live in one module (`src/features.py`) and are enforced by pytest *and* Pydantic at the API boundary.
- **Demo resilience:** client-side fallback scorer keeps the Vercel demo useful while the backend sleeps — and the UI is honest about which engine answered.

</details>

---

## 📸 Screenshots

| Live Predictor | Drift Simulator |
|---|---|
| ![Churn predictor with risk gauge](docs/screenshot-predictor.png) | ![Drift chart and self-healing pipeline](docs/screenshot-drift.png) |

*(Screenshots are placeholders — capture from the [live demo](https://drift-zero.vercel.app) and commit them to `docs/`.)*

---

## 🛣 Roadmap

- [ ] Scheduled nightly drift check (cron) instead of on-demand
- [ ] Evidently HTML report artifacts uploaded from CI
- [ ] Shadow deployment: score candidate silently before promotion
- [ ] Feature store (Feast) so training/serving skew is impossible by construction

---

<div align="center">

**Built as an MLOps portfolio project — first project in the MLOps Portfolio Blueprint.**
Data is synthetic and generated with a transparent labelling function (`src/generate_data.py`); no real customer data is used.

[🔴 Live Demo](https://drift-zero.vercel.app) · [GitHub](https://github.com/mahasubramanyam/DriftZero)

</div>
