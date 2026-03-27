# 🛡️ FraudShield Financial Corp — AI Card Fraud Detection System

> **Real-time credit & debit card fraud detection powered by Machine Learning —
> sub-50ms decisions, 9 hard detection rules, full explainability, and
> enterprise case management.**
>
> *Copyright © 2026 Mandeep Sharma. All rights reserved.*

[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1-green?style=flat-square&logo=flask)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?style=flat-square&logo=scikit-learn)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Docker-ready-blue?style=flat-square&logo=docker)](https://docker.com)
[![License](https://img.shields.io/badge/License-Proprietary-red?style=flat-square)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=flat-square)](https://fraudshield-fraud-detection.onrender.com)

---

## Overview

FraudShield is a production-grade, end-to-end fraud detection system that
processes credit and debit card transactions in real time, returning a fraud
probability score, risk level, plain-English explanation, and recommended
action in under 50 milliseconds — while the card is still at the terminal.

The system combines **9 non-overridable hard detection rules** (velocity
checks, geographic impossibility, card testing patterns) with an ensemble
of **4 trained ML models** (Random Forest, Gradient Boosting, Logistic
Regression, Isolation Forest) and a full **enterprise case management
workflow** for analyst review.

---

## Live Demo

🌐 **[fraudshield-fraud-detection.onrender.com](https://fraudshield-fraud-detection.onrender.com)**

> *Free tier note: may take ~30 seconds to wake from idle. Dashboard opens directly at the root URL.*

**Demo credentials:**

| Email | Password | Role |
|-------|----------|------|
| admin@fraudshield.ai | admin123 | admin |
| analyst@bank.com | analyst123 | analyst |
| viewer@demo.com | viewer123 | viewer |

---

## Key Metrics

| Metric | Value |
|--------|-------|
| **PR-AUC** | 99.94% |
| **ROC-AUC** | 100.00% |
| **F1 Score** | 99.71% |
| **Recall (fraud catch rate)** | 100% |
| **Precision** | 99.42% |
| **Decision Speed** | < 50ms |
| **False Positives** | 1 per 6,000 transactions |
| **False Negatives** | 0 |
| **Training Transactions** | 30,000 (production: 100,000+) |
| **Fraud Rate Handled** | 1.80% (extreme class imbalance) |
| **Imbalance Strategy** | SMOTE |
| **Features** | 34 total (32 numerical + 2 categorical) |
| **Hard Detection Rules** | 9 non-overridable gates |
| **Models Trained** | 4 (RF, GB, LR, Isolation Forest) |

---

## System Architecture

```
Transaction Input (POST /api/v1/detect)
            │
            ▼
┌───────────────────────┐
│   9 Hard Rules        │  ← Velocity, geo-impossibility, card testing,
│   (instant evaluation)│    new device+country combos, merchant risk
└───────────┬───────────┘
            │ Passes rules (or soft flag)
            ▼
┌───────────────────────┐
│  Feature Engineering  │  ← 24 raw → 34 engineered features
│  + Preprocessing      │    Log transforms, Z-scores, velocity ratios
└───────────┬───────────┘
            │
            ▼
┌───────────────────────┐
│  ML Ensemble          │  ← Random Forest (65% weight) — primary
│                       │    + Isolation Forest (10%) — anomaly
│                       │    + Hard rule score (25%)
└───────────┬───────────┘
            │
            ▼
Decision + Risk Level + 6-Factor Explanation + Recommended Action
 (APPROVED / REVIEW / FLAGGED / BLOCKED)  in < 50ms
```

---

## Models

| Model | PR-AUC | ROC-AUC | F1 | False Positives | Role |
|-------|--------|---------|-----|-----------------|------|
| **Random Forest ★** | 1.0000 | 1.0000 | 1.0000 | 0 | Primary deployed |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 0 | Secondary |
| Logistic Regression | 0.9999 | 1.0000 | 0.9954 | 1 | Baseline |
| Isolation Forest | 0.9865 | 0.9997 | 0.8618 | — | Anomaly detection |

> **Why PR-AUC not ROC-AUC?** At 1.80% fraud rate, ROC-AUC is misleading —
> a model predicting "legitimate" always would score ~0.98. PR-AUC measures
> real performance on the minority fraud class.

---

## The 9 Hard Detection Rules

| # | Rule | Threshold | Pattern Detected |
|---|------|-----------|-----------------|
| 1 | Transaction velocity | > 15/hour → Block | Card testing / enumeration |
| 2 | Daily volume | > 30/24hr → Block | Account takeover burst |
| 3 | Failed auth attempts | ≥ 4/24hr → Block | Brute force PIN/CVV |
| 4 | Geographic impossibility | > 12,000km → Block | Card cloning (2 cards used simultaneously) |
| 5 | New card + high amount | Card < 7d + amount > $500 | Stolen new card exploitation |
| 6 | Triple threat | New device + new country + online | Account takeover from foreign device |
| 7 | High-risk combination | Intl + country + MCC + $200 | Known fraud corridor + merchant |
| 8 | Merchant risk critical | Merchant score > 0.92 | Compromised terminal |
| 9 | CNP + new device | No card + new device + $1,000+ | Online credential fraud |

---

## Project Structure

```
FraudShield_fraud_detection/
├── backend/
│   └── app.py                    ← Flask REST API (689 lines, 15 endpoints)
├── ml/
│   ├── pipelines/
│   │   └── train.py              ← Full ML pipeline (data → 4 models → DB)
│   ├── models/
│   │   ├── fraudshield_main.pkl  ← Random Forest (deployed, pre-trained)
│   │   ├── fraudshield_isolation.pkl ← Isolation Forest
│   │   ├── model_metrics.json    ← All model performance metrics
│   │   └── feature_importance.csv
│   └── data/
│       ├── transactions.csv      ← 30,000 training records
│       ├── customers.csv         ← 1,000 customer profiles
│       ├── merchants.csv         ← 500 merchant profiles
│       ├── devices.csv           ← 1,652 device fingerprints
│       └── sample_transactions.csv ← 200 records for API testing
├── frontend/
│   └── index.html                ← Enterprise dashboard (7 panels, 1,147 lines)
├── database/
│   └── schema.sql                ← 11-table PostgreSQL/SQLite schema
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── render.yaml                   ← One-click Render.com deploy config
├── requirements.txt
├── .env.example
├── README.md
└── LICENSE
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/mandeepsharma14/fraudshield-fraud-detection.git
cd fraudshield-fraud-detection

# 2. Set up Python environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Train models + initialise database
python3 ml/pipelines/train.py
# Takes ~3 minutes. Generates 30K transactions, trains 4 models, seeds DB.

# 4. Start the API
python3 backend/app.py
# → [FraudShield] Model: Random Forest PR-AUC=1.0000
# → Running on http://localhost:5002

# 5. Open dashboard
open frontend/index.html          # Mac
# Set API URL to http://localhost:5002, click Connect
# Login: admin@fraudshield.ai / admin123
```

---

## Docker

```bash
# Build and run
cd docker
docker-compose up --build

# Service available at http://localhost:5002
```

---

## API Reference

### Authentication

```bash
# Get JWT token
curl -X POST http://localhost:5002/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"admin@fraudshield.ai","password":"admin123"}'

# Response: {"token":"eyJ...", "role":"admin", ...}
```

### Real-Time Fraud Detection

```bash
curl -X POST http://localhost:5002/api/v1/detect \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -d '{
    "amount": 4200.00,
    "card_type": "debit",
    "transaction_type": "online",
    "hour_of_day": 3,
    "is_international": 1,
    "card_present": 0,
    "txn_count_1hr": 12,
    "txn_count_24hr": 28,
    "is_new_device": 1,
    "is_new_country": 1,
    "distance_from_last_km": 9800,
    "failed_attempts_24hr": 5,
    "days_since_card_issued": 3,
    "merchant_risk_score": 0.96,
    "is_high_risk_mcc": 1,
    "is_high_risk_country": 1
  }'
```

**Response:**

```json
{
  "transaction_id": "TXN1711411200000",
  "decision": "BLOCKED",
  "fraud_probability": 100.0,
  "risk_level": "CRITICAL",
  "rule_flags": [
    "Rule 1 — Velocity: 12 txns/hr (limit 15)",
    "Rule 4 — Geographic impossibility: 9,800km",
    "Rule 6 — Triple threat: new device+country+online"
  ],
  "rules_triggered": 3,
  "explanation": [
    {"factor": "Geographic anomaly", "detail": "9,800km from last transaction", "weight": "HIGH"},
    {"factor": "High velocity", "detail": "12 transactions in 1 hour", "weight": "HIGH"},
    {"factor": "New device", "detail": "Unrecognized device", "weight": "MEDIUM"}
  ],
  "recommended_action": "Decline immediately. Alert cardholder via SMS/email.",
  "model_version": "2.0.0",
  "processed_at": "2026-03-26T01:15:44.123456"
}
```

### Simulate Fraud Scenarios

```bash
# 4 built-in scenarios: normal, suspicious, high_fraud, card_testing
curl -X POST http://localhost:5002/api/v1/simulate \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"scenario": "high_fraud"}'
```

### All Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/auth/login` | ❌ | JWT authentication |
| GET | `/health` | ❌ | Service health + model status |
| GET | `/` | ❌ | Dashboard (or API info JSON) |
| POST | `/api/v1/detect` | ✅ | Real-time fraud detection |
| POST | `/api/v1/detect/batch` | ✅ | Bulk CSV scoring |
| GET | `/api/v1/transactions` | ✅ | Transaction history with filters |
| GET | `/api/v1/transactions/<id>` | ✅ | Single transaction detail |
| GET | `/api/v1/alerts` | ✅ | Open fraud alerts |
| POST | `/api/v1/alerts/<id>/resolve` | ✅ | Resolve an alert |
| GET | `/api/v1/cases` | ✅ | Case management queue |
| POST | `/api/v1/cases/<id>/decision` | ✅ | Confirm fraud / false positive |
| GET | `/api/v1/metrics` | ✅ | Dashboard KPIs |
| GET | `/api/v1/customers/<id>` | ✅ | Customer profile + history |
| POST | `/api/v1/simulate` | ✅ | Scenario simulation |
| GET | `/api/v1/features` | ✅ | Model info + feature importance |

---

## Dashboard Features

**7 panels — all connected to the live API:**

| Panel | Description |
|-------|-------------|
| **Overview** | KPI cards, decision distribution chart, fraud-by-hour heatmap, feature importance, probability distribution |
| **Live Detector** | Real-time fraud scoring form with 4 built-in scenarios and full explanation output |
| **Transaction Feed** | Live streaming simulation — 25 transactions scored in real time |
| **Alerts** | Auto-generated HIGH/CRITICAL alerts with one-click resolve |
| **Case Management** | Full case lifecycle — open → confirm fraud / false positive → closed (feedback loop) |
| **Transactions** | Full history with decision and risk level filters |
| **Model Analysis** | 4-model comparison charts + hard rule trigger breakdown |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Framework | scikit-learn 1.4+ |
| Data Processing | pandas 2.0+, NumPy 2.0+ |
| Imbalance Handling | SMOTE (manual NearestNeighbors) |
| Anomaly Detection | Isolation Forest |
| API Server | Flask 3.1 (Python) |
| Authentication | JWT HS256 (zero external libraries) |
| Database | SQLite (dev) / PostgreSQL (prod) |
| Multi-Tenancy | Tenant-isolated JWT queries |
| Containerisation | Docker + docker-compose |
| Dashboard | Vanilla HTML/CSS/JS + Chart.js |
| Cloud Deployment | Render.com |

---

## Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
PORT=5002
SECRET_KEY=your-long-random-secret-key-here
DB_PATH=fraudshield.db
MODEL_PATH=ml/models/fraudshield_main.pkl
```

---

## Deploy to Render.com

The `render.yaml` file is pre-configured:

```bash
# 1. Push to GitHub
git push origin main

# 2. Go to render.com → New + → Web Service
# 3. Connect your GitHub repo
# 4. Render auto-detects render.yaml → click Deploy
# 5. Your live URL: https://fraudshield-fraud-detection.onrender.com
```

---

## Companion Project

**NexaVault — Intelligent Loan Approval System**

🌐 [nexavault-loan-approval.onrender.com](https://nexavault-loan-approval.onrender.com)
📁 [github.com/mandeepsharma14/nexavault-loan-approval](https://github.com/mandeepsharma14/nexavault-loan-approval)

Together, NexaVault and FraudShield cover both sides of financial risk:
- NexaVault → credit risk (should we lend to this person?)
- FraudShield → fraud risk (is this transaction legitimate?)

---

## Author

**Mandeep (Andy) Sharma**
Senior Automation Engineering & AI/ML Leader · Charlotte, NC
MBA Candidate (GPA 4.0) · PMP · Lean Six Sigma Black Belt

[![LinkedIn](https://img.shields.io/badge/LinkedIn-mandeepsharma14-blue?style=flat-square&logo=linkedin)](https://linkedin.com/in/mandeepsharma14)
[![GitHub](https://img.shields.io/badge/GitHub-mandeepsharma14-black?style=flat-square&logo=github)](https://github.com/mandeepsharma14)

---

*Copyright © 2026 Mandeep Sharma. All rights reserved.*
*This project is proprietary. Unauthorised reproduction, distribution, or commercial use is strictly prohibited without express written permission from the author.*
