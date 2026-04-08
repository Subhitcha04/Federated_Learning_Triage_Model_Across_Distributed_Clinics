# FedMindTriage v3

> Population-aware federated learning system for mental health crisis triage across multiple clinics — without sharing raw patient data.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          FEDERATED SYSTEM                               │
│                                                                         │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐                │
│  │   Clinic A   │   │   Clinic B   │   │   Clinic C   │                │
│  │  Bangalore   │   │  Hyderabad   │   │    Pune      │                │
│  │IT Professionals  │  Students   │   │Chronic/Elderly│                │
│  │              │   │              │   │              │                │
│  │RandomForest  │   │   XGBoost    │   │  TF Neural   │                │
│  │              │   │              │   │    Net       │                │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘                │
│         │ feature importances (no raw data)    │                       │
│         └──────────────┬────┘───────────────────┘                      │
│                        ▼                                                │
│              ┌─────────────────┐                                        │
│              │  FL Server      │ ◄── RL Agent (PPO)                    │
│              │  (Flower/gRPC)  │     tunes hyperparams per round        │
│              │  FedAvg + logs  │                                        │
│              └────────┬────────┘                                        │
│                       ▼                                                 │
│              ┌─────────────────┐                                        │
│              │  Meta-Learner   │                                        │
│              │ GradientBoosting│                                        │
│              │  stacks outputs │                                        │
│              └────────┬────────┘                                        │
└───────────────────────┼─────────────────────────────────────────────────┘
                        │
                        ▼
          ┌─────────────────────────┐
          │   Streamlit Dashboard   │
          │ • Patient Triage Form   │
          │ • Clinic Analytics      │
          │ • Population Comparison │
          │ • SHAP Explainability   │
          │ • Gemini AI Reasoning   │
          └─────────────────────────┘
```

---

## Application Flow

```
1. DATA PREP
   data/preprocess.py
   ├─ Loads OSMI CSV or generates synthetic population-biased data
   └─ Splits into clinic_a.csv, clinic_b.csv, clinic_c.csv, processed.csv

2. RL HYPERPARAMETER TUNING
   server/rl_agent.py
   ├─ PPO agent (Stable-Baselines3) explores hyperparameter space
   └─ Saves optimal per-round schedule → server/rl_schedule.json

3. FEDERATED TRAINING  (10 rounds via Flower)
   server/aggregator.py  ←→  clinics/clinic_*/fl_client.py
   ├─ Server sends RL-tuned hyperparams each round
   ├─ Clients train locally and return feature importances only
   └─ FedAvg aggregates; logs saved to server/logs/

4. META-LEARNING ENSEMBLE
   server/meta_learner.py
   ├─ Loads all 3 clinic models; stacks predictions
   ├─ GradientBoosting meta-learner trained on stacked outputs
   └─ Generates SHAP summary + confusion matrix

5. STREAMLIT DASHBOARD
   dashboard/app.py
   ├─ Triage Tab   — counsellor submits patient → prediction + Gemini AI explanation
   ├─ Analytics    — per-clinic population breakdown, PHQ-9 histogram, age distribution
   ├─ Comparison   — cross-clinic crisis rates, self-harm, sleep patterns
   └─ Auto-Retrain — new submission appended to CSV, retrain.py spawned in background
```

---

## Clinic Profiles

| Clinic | City | Population | ML Model | Emergency Rate |
|--------|------|------------|----------|---------------|
| A | Bangalore | IT Professionals (26–40) | Random Forest | ~15% |
| B | Hyderabad | Students & Young Adults (18–28) | XGBoost | ~12% |
| C | Pune | Chronic & Elderly (36–65+) | TF Neural Net | ~27% |

---

## Input Features

| Feature | Description |
|---------|-------------|
| `phq9_score` | PHQ-9 depression severity (0–27) |
| `sleep_hours` | Average nightly sleep |
| `isolation_score` | Social isolation rating (0–10) |
| `age_group` | Age bracket (Under 18 → 50+) |
| `prior_episodes` | Number of prior mental health episodes |
| `life_event` | Recent stressor (job loss, bereavement, etc.) |
| `self_harm_flag` | Self-harm indicator (boolean) |

**Output:** `Low` / `Medium` / `High` / `Emergency`

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Place OSMI dataset
cp your_osmi_data.csv data/raw/data.csv

# 3. Preprocess & generate clinic splits
python data/preprocess.py

# 4. Run full pipeline (RL tuning + FL training + meta-learner)
bash run_all.sh        # Linux/Mac
run_all.bat            # Windows

# 5. Launch dashboard
streamlit run dashboard/app.py
```

---

## Auto-Retraining Flow

```
Counsellor submits patient via UI
    │
    ├── Appends record to data/clinic_X.csv and data/processed.csv
    └── Spawns clinics/clinic_X/retrain.py (background)
            └── Local model retrained on expanded dataset
                    └── Next prediction uses updated model
```

---

## Project Structure

```
federated_triage_v3/
├── config.py                    # Clinic profiles, feature & label definitions
├── requirements.txt
├── run_all.sh / run_all.bat     # One-shot pipeline runner
│
├── data/
│   ├── preprocess.py            # Dataset generation & clinic splitting
│   └── raw/                     # Place source CSV here
│
├── clinics/
│   ├── clinic_a/
│   │   ├── fl_client.py         # Flower client — Random Forest
│   │   └── retrain.py
│   ├── clinic_b/                # Flower client — XGBoost
│   └── clinic_c/                # Flower client — TF Neural Net
│
├── server/
│   ├── aggregator.py            # Flower server (FedAvg + RL-driven config)
│   ├── rl_agent.py              # PPO hyperparameter optimiser
│   ├── meta_learner.py          # Stacking ensemble + SHAP + metrics
│   └── logs/                    # Per-round JSONL logs, plots
│
└── dashboard/
    └── app.py                   # Streamlit UI
```

---

## Key Technologies

| Component | Technology |
|-----------|-----------|
| Federated Learning | [Flower (flwr)](https://flower.dev/) 1.7 |
| RL Hyperparameter Tuning | Stable-Baselines3 (PPO) + Gymnasium |
| Clinic A | scikit-learn Random Forest |
| Clinic B | XGBoost |
| Clinic C | TensorFlow / Keras Neural Net |
| Meta-Learner | scikit-learn GradientBoosting |
| Explainability | SHAP |
| Dashboard | Streamlit + Plotly |
| AI Reasoning | Google Gemini |

---

## Privacy Guarantee

Raw patient data **never leaves the clinic**. Only model parameters (feature importances / weights) are transmitted to the central FL server for aggregation — ensuring compliance with healthcare data privacy requirements while enabling collaborative learning.