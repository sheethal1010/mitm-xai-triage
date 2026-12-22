# Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official reproducible implementation for **"Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning."**

## Architecture Overview (Dual-Branch Pipeline)

To prevent dimensionality reduction from degrading classification accuracy or obscuring feature-level explainability, the framework decouples retrieval indexing from explainable classification:

1. **Leak-Free Preprocessing (`src/preprocess.py`)**
   - Strict numeric coercion (`pd.to_numeric`) prior to merging attack/benign CSVs to eliminate string-vs-float (`"0"` vs. `"0.0"`) encoding artifacts.
   - `OneHotEncoder` and `StandardScaler` fit strictly on the training split.
   - Exact-fingerprint **`GroupShuffleSplit`** (70/30) and **`GroupKFold`** (5-fold CV) guaranteeing zero duplicate leakage across train/test or CV folds.
2. **Branch 1 — Fast Historical Incident Retrieval (`src/retrieval.py`)**
   - `StandardScaler -> PCA(16)` (and Autoencoder baseline) indexed with Euclidean k-NN and **FAISS HNSW** for sub-linear $O(\log N)$ scaling.
   - Evaluated via **Precision@1, Precision@3, MRR**, and query latency up to 100,000 indexed alerts.
3. **Branch 2 — Explainable Classification & SOC Triage Card (`src/explain.py`)**
   - `RandomForestClassifier` trained directly on **raw named network features** with `shap.TreeExplainer` so analysts receive human-readable protocol/flow attributions rather than opaque principal components.
   - Combines RF confidence, Top-3 retrieved historical incidents, and Top-3 SHAP drivers into a structured SOC Triage Card.

## Repository Structure

```text
mitm-xai-triage/
├── README.md
├── requirements.txt
├── run_all.py                  # Single-command full reproduction
├── notebooks/
│   └── reproduce_all.ipynb     # One-click Google Colab reproduction notebook
├── src/
│   ├── data_loader.py          # Edge-IIoTset (all sensors) & CIC MitM loaders
│   ├── preprocess.py           # Leak-free numeric coercion, OHE, group-aware split
│   ├── retrieval.py            # PCA/AE embeddings, P@k, MRR, FAISS HNSW latency
│   ├── explain.py              # Raw-feature RF, TreeExplainer SHAP, Triage Cards
│   └── evaluate.py             # Baselines, Ablation, GroupKFold CI, McNemar test
└── results/                    # Generated CSV tables, JSON case study, 300-DPI PNGs
```

## Quick Start

### Option A: One-Click Google Colab (Recommended)
1. Click the **Open in Colab** badge above.
2. In Colab, open the left sidebar **Secrets (key icon)** and add `KAGGLE_USERNAME` and `KAGGLE_KEY` (never hardcode credentials in code).
3. Run all cells. All tables and 300-DPI figures are saved to `results/`.

### Option B: Local / CLI Reproduction
```bash
pip install -r requirements.txt
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
python run_all.py
```

To run a fast offline smoke test on synthetic data (verifying the full pipeline without downloading Kaggle datasets):
```bash
python run_all.py --synthetic-test
```

## Generated Artifacts (`results/`)
- `table2_datasets.csv` — Dataset statistics after leak-free cleaning and group-aware splitting.
- `table3_retrieval_classification.csv` — System A & System B Precision@1, Precision@3, MRR, Accuracy, F1, PR-AUC, and 5-fold GroupKFold 95% CIs.
- `table4_baselines_ablation.csv` — Baseline models (LR, RBF-SVM, GBDT, MLP, DT, NB), McNemar p-values, and ablation configurations (including Autoencoder+k-NN).
- `table5_shap_top10.csv` — Top-10 raw-feature SHAP importances for System A and System B.
- `triage_case_study.json` — Concrete SOC Triage Card examples for Section IV-E.
- `fig2_shap_comparison.png` — Side-by-side 300-DPI raw-feature SHAP chart.
- `fig3_latency_scaling.png` — 300-DPI query latency curve (Brute-Force k-NN vs. FAISS HNSW up to 100k alerts).
