# Neuro-Symbolic Financial Statement Fraud Detection

> **Capstone Project** — Neuro-Symbolic AI for Explainable Audit-Ready Fraud Detection  
> Dataset: JAR 2020 (Compustat/AAER) · Model: LSTM Autoencoder + SWI-Prolog · 95,540 records

---

## Team

| Name | PRN |
|------|-----|
| Harshi Kala | 1032221703 |
| Dipali Agrawal | 1032221675 |
| Jeet Vhora | 1032222329 |
| Koastubh Dhayal | 1032222686 |

**University:** Dr. Vishwanath Karad MIT World Peace University  
**Guide:** Dr. Amit Sadanand Savyanavar

---

## What This Project Does

Traditional ML fraud detectors are black boxes — they flag cases but can't explain *why* in accounting terms that auditors can verify. This project fuses a **neural anomaly detector** with **symbolic Prolog reasoning** to produce fraud flags backed by readable, audit-ready explanations.

```
Raw Financial Data
      ↓
LSTM Autoencoder  →  Reconstruction Error  →  Risk Score [0,1]
      ↓
Confidence Grounding  →  HARD / SOFT / NORMAL tier
      ↓
SWI-Prolog Rules  →  fraud_risk(Sample) + reason trail
      ↓
"Beneish M-Score -1.90 exceeds threshold | Accrual pressure high | Prolog rule triggered"
```

---

## Quick Start

### Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.9+ | Tested on 3.9.6 |
| SWI-Prolog | 10.x | Must be installed separately — see below |
| pip packages | — | See `requirements.txt` |

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd Neuro-Symbolic-Financial-Statement-Fraud-Detection
pip install -r requirements.txt
```

### 2. Install SWI-Prolog

The project uses SWI-Prolog via **subprocess** (not PySwip) — you only need the CLI binary.

**macOS:**
```bash
brew install swi-prolog
swipl --version   # verify: SWI-Prolog version 10.x
```

**Ubuntu / Debian:**
```bash
sudo apt-get update && sudo apt-get install swi-prolog
swipl --version
```

**Windows:**
Download from https://www.swi-prolog.org/download/stable — check "Add to PATH" during install.

### 3. Place the Dataset

```bash
# The dataset file should already be present at:
data/raw/data_FraudDetection_JAR2020.csv

# If missing, download from:
# https://github.com/JarFraud/FraudDetection
```

### 4. Run the Pipeline

```bash
# Full end-to-end pipeline (trains model + runs Prolog + saves outputs)
python -m src.pipeline

# Outputs written to outputs/
#   pipeline_results.csv          ← per-record results
#   pipeline_summary.json         ← run summary
```

**Expected output:**
```
INFO:src.symbolic.prolog_engine:SWI-Prolog detected: SWI-Prolog version 10.0.2
INFO:src.symbolic.prolog_engine:Running Prolog on 200 high-risk samples...
INFO:main:Pipeline complete with 10710 test samples
```

### 5. Launch the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 — use the sidebar to toggle between **Aggressive** and **Conservative** modes.

---

## Download Model & Data Files

Model weights and dataset are excluded from GitHub due to size limits.
Download from Google Drive and extract into the project root:

🔗 **[Download project_assets.zip](https://drive.google.com/drive/folders/1l28jEzPELaICwkO10C6pQabZz5pCcfDO?usp=sharing)**

```bash
unzip project_assets.zip
```

This extracts `models/`, `data/raw/`, `data/processed/`, and `outputs/` directly into the project root.

---

## Project Structure

```
Neuro-Symbolic-Financial-Statement-Fraud-Detection/
│
├── app/
│   └── streamlit_app.py          ← Capstone dashboard (10 tabs)
│
├── src/
│   ├── pipeline.py               ← End-to-end orchestration
│   ├── preprocessing/
│   │   ├── data_loader.py        ← Loads + engineers Beneish/Dechow features
│   │   ├── pipeline.py           ← Preprocessing orchestrator
│   │   └── windowing.py          ← Sliding window sequences (size=3, stride=1)
│   ├── neural/
│   │   ├── autoencoder.py        ← LSTM Autoencoder architecture (PyTorch)
│   │   └── trainer.py            ← Training loop, anomaly scoring, risk normalization
│   ├── grounding/
│   │   ├── grounder.py           ← Converts risk scores → HARD/SOFT/NORMAL tiers
│   │   └── knowledge_base.py     ← RDFLib knowledge base serialization
│   ├── symbolic/
│   │   └── prolog_engine.py      ← Subprocess-based SWI-Prolog integration
│   ├── evaluation/
│   │   └── evaluator.py          ← AUC-ROC, PR curves, confusion matrices
│   └── benchmarking/
│       ├── baseline.py           ← XGBoost baseline model
│       └── explainer.py          ← SHAP analysis
│
├── rules/
│   └── fraud_rules.pl            ← Prolog domain rules (7 predicates)
│
├── data/
│   ├── raw/                      ← Place JAR2020 CSV here
│   └── processed/                ← Auto-generated .npy arrays
│
├── models/
│   ├── lstm_autoencoder.pt       ← Saved model checkpoint
│   ├── scaler.pkl                ← Fitted StandardScaler
│   └── xgboost_baseline.json     ← XGBoost model
│
├── outputs/
│   ├── pipeline_results.csv                  ← Conservative mode results
│   ├── pipeline_results_aggressive.csv       ← Aggressive mode results
│   ├── pipeline_summary.json                 ← Conservative summary
│   ├── pipeline_summary_aggressive.json      ← Aggressive summary
│   ├── evaluation_report.json                ← Full eval metrics
│   ├── xgboost_results.json                  ← Baseline comparison
│   ├── shap_summary.png                      ← SHAP global importance plot
│   └── shap_force.png                        ← SHAP single-sample plot
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_grounding.py
│   └── test_symbolic.py
│
├── app_config.py                 ← All constants, paths, hyperparameters
├── requirements.txt
└── README.md
```

---

## Two Integration Modes

| | Aggressive | Conservative |
|---|---|---|
| **Candidate selection** | `tier ∈ (soft, hard)` OR `ch_rsst > 0.10` | `tier == "hard"` only |
| **Symbolic flags** | 95 | 1 |
| **Fraud recall** | 12% (neural: 7%) | 7% (unchanged) |
| **FP change** | 489 → 572 (+83) | 489 → 489 (0) |
| **Use case** | Risk screening / early warning | Audit verification |

---

## Key Results

| Model | Recall | Precision | AUC-ROC | Explainable? |
|-------|--------|-----------|---------|--------------|
| Neural Only (LSTM) | 3.5% | 2.5% | 0.531 | No |
| XGBoost (baseline) | 19.8% | 2.6% | 0.662 | Partial (SHAP) |
| **Neuro-Sym Aggressive** | **12%** | — | 0.568 | **Yes** |
| **Neuro-Sym Conservative** | **7%** | **100%*** | 0.568 | **Yes** |

*Conservative mode adds zero false positives.

---

## Prolog Rules

```prolog
% Fixed Prolog Rules (PySwip compatible)

hard_anomaly(Sample) :-
    anomaly_tier(Sample, 'hard').

soft_anomaly(Sample) :-
    anomaly_tier(Sample, 'soft').

beneish_flag(Sample) :-
    beneish_m_score(Sample, Score),
    Score > -3.0.

accrual_pressure(Sample) :-
    feature_value(Sample, 'ch_rsst', Value),
    Value > 0.10.

soft_assets_flag(Sample) :-
    feature_value(Sample, 'soft_assets', Value),
    Value > 0.60.

fraud_risk(Sample) :-
    beneish_flag(Sample),
    accrual_pressure(Sample).

fraud_risk(Sample) :-
    beneish_flag(Sample),
    soft_assets_flag(Sample),
    hard_anomaly(Sample).

fraud_risk(Sample) :-
    anomaly_tier(Sample, 'hard').
```

---

## Running Tests

```bash
pytest tests/ -v --cov=src
```

---

## Configuration

All hyperparameters and thresholds are centralized in `app_config.py`:

```python
# Grounding thresholds
HARD_THRESHOLD = 0.60
SOFT_THRESHOLD = 0.30

# LSTM architecture
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS  = 2
NUM_EPOCHS       = 12
LEARNING_RATE    = 1e-3
BATCH_SIZE       = 32

# Window parameters
SEQUENCE_LENGTH  = 3
STRIDE           = 1
```

---

## References

- Beneish, M.D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5), 24–36.
- Dechow, P., Ge, W., Larson, C., & Sloan, R. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*, 28(1), 17–82.
- Yang, Z. et al. (2020). Financial fraud detection using JAR dataset. *Journal of Accounting Research*.
