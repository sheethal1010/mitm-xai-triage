<div align="center">

# Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*Official reproducible Sprint 1 (v3) IEEE implementation for **"Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning."***

</div>

---

## Architecture Overview (Dual-Branch Pipeline)

To prevent dimensionality reduction from degrading classification accuracy or obscuring feature-level explainability, the framework **decouples retrieval indexing from explainable classification**:

```mermaid
flowchart LR
    A["Raw Network Telemetry<br/>(Edge-IIoTset / CIC MitM)"] --> B["Leak-Free Preprocessing<br/>(Numeric Coercion + Train-Only OHE/Scaler<br/>+ True-Distance Epsilon Clustering)"]
    B --> C["Branch 1: Historical Retrieval<br/>PCA(16) + Euclidean k-NN / FAISS HNSW"]
    B --> D["Branch 2: Explainable Classification<br/>Unified Raw-Feature RF + TreeExplainer SHAP"]
    C --> E["SOC Triage Card<br/>Confidence + Top-3 Similar Cases<br/>+ Top-3 SHAP Drivers + SIEM/DAI Playbook"]
    D --> E
```

1. **Unified RF Tuning & Zero-Leakage Audit (`src/preprocess.py`, `src/evaluate.py`, `src/stateful.py`)**
   - Tunes a single `GroupKFold` Random Forest per system and reuses it identically across Table 2 (`table_leakage_audit_v3.csv`), Table 3, and Table 4 (`rf_hyperparameters.json`).
   - Computes leak-free validation-tuned thresholds (`Val_Threshold`) strictly on an internal group-matched validation fold of the training set, reporting `RF_F1_Default05`, `RF_F1_ValTuned`, `RF_PR_AUC`, `RF_ROC_AUC`, and `PR_AUC_Lift_Over_Chance`.
   - Replaces 2-decimal grid rounding with **true Euclidean distance-based connected-component clustering** (`NearestNeighbors(radius=eps)` + `connected_components`), sweeping $\epsilon \in \{0.001, 0.005, 0.01, 0.02, 0.05, 0.1\}$ (`epsilon_sweep.csv`, `fig_epsilon_sweep.png`), reconciling System B's chronological split (`time_split_diagnostics.json`), running isolated single-control ablations (`isolated_controls.csv`), an iterative System A TreeSHAP ablation curve (`system_a_ablation_curve.csv`), and a 10,000-flow planted-shortcut synthetic audit validation (`audit_validation_synthetic.json`).
2. **Stateful Layer-2 / Host-Behavior Feature Experiment (`src/stateful.py`)**
   - Logs complete raw CSV columns before stripping (`raw_columns_inventory.json`), engineers leak-free rolling-window stateful Layer-2/ARP/host features independently within train and test splits, strips all raw identifiers afterward, and evaluates stateless, stateful, combined, and arpwatch-style rule baselines on Stage 4 & Stage 5 (`stateful_arp_results.json`).
3. **Retrieval Fidelity, Selective Prediction & Cluster Bootstrap (`src/retrieval.py`, `src/evaluate.py`)**
   - Computes pooled & MitM-only `P@1`/`P@3`/`MRR`, Raw-vs-PCA Top-3 Jaccard overlap, **distance-tie-aware FAISS HNSW Recall@3** (`d <= d_exact_3rd + 1e-9`), and **Stage 4 selective prediction** comparing RF margin `|p - 0.5|`, retrieval-only, and combined abstention (`retrieval_selective_prediction.csv`, `fig_selective_prediction.png`).
   - Runs **5-seed (`42, 101, 202, 303, 404`) Stage 4 cluster-level paired bootstrap (`B = 5000`)** with Holm-Bonferroni correction and explicit Monte Carlo resolution-floor reporting (`bootstrap_v3.json`).

---

## Datasets

Both public Kaggle benchmark datasets are automatically downloaded via `kagglehub` in [`src/data_loader.py`](src/data_loader.py):

| System | Network Domain | Dataset | Kaggle Slug | Rows (Unique Groups) | Clean Features |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **System A** | IoT / IIoT (MQTT, Modbus, Sensors) | [Edge-IIoTset Cyber Security Dataset of IoT & IIoT](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | 13,229 (12,318) | 49 |
| **System B** | Enterprise LAN (TCP/IP, ARP) | [CIC MitM ARP Spoofing Attack Dataset](https://www.kaggle.com/datasets/mizanunswcyber/arp-spoofing-based-mitm-attack-dataset) | `mizanunswcyber/arp-spoofing-based-mitm-attack-dataset` | 69,248 (31,498) | 89 |

---

## Quick Start

### Option A: One-Click Google Colab (Recommended)
1. Click the **Open in Colab** badge at the top of this README.
2. In Colab, open the left sidebar **Secrets (key icon)** and add `KAGGLE_USERNAME` and `KAGGLE_KEY` (never hardcode credentials in code).
3. Click **Runtime -> Run all**. All v3 tables, JSON audits, and 300-DPI figures are exported as `mitm_results_v3.zip`.

### Option B: One-Click Kaggle Notebooks
1. Click the **Open in Kaggle** badge at the top of this README.
2. In the right sidebar **Notebook Options**, turn **Internet** **On**.
3. Click **Run All** — `kagglehub` authenticates natively inside Kaggle with no manual API key setup required.

### Option C: Local / CLI Reproduction
```bash
git clone https://github.com/sheethal1010/mitm-xai-triage.git
cd mitm-xai-triage
pip install -r requirements.txt
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
python run_all.py
```

Offline smoke test (verifying all 7 Sprint 1 tasks without downloading Kaggle datasets):
```bash
python run_all.py --synthetic-test
```

---

## Repository Structure

```text
mitm-xai-triage/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.py                  # Single-command Sprint 1 (v3) reproduction runner
├── notebooks/
│   └── reproduce_all.ipynb     # One-click Colab & Kaggle notebook (exports mitm_results_v3.zip)
├── src/
│   ├── data_loader.py          # Edge-IIoTset & CIC MitM loaders + raw column inventory
│   ├── preprocess.py           # Numeric coercion, OHE, exact & true-distance radius clustering
│   ├── stateful.py             # Rolling Layer-2/ARP stateful features + planted-shortcut synthetic audit
│   ├── retrieval.py            # MitM-only P@k/MRR, tie-aware HNSW Recall@3, selective prediction, latency
│   ├── explain.py              # Unified GroupKFold RF tuning, TreeSHAP, Stage-4 SOC Triage Cards
│   └── evaluate.py             # v3 audit, isolated controls, eps sweep, time-split, B=5000 cluster bootstrap
└── results/                    # Verified CSV tables, JSON audits, and 300-DPI PNG figures
```

## Generated Sprint 1 (v3) Artifacts (`results/`)

| File | Description |
| :--- | :--- |
| `rf_hyperparameters.json` | Exact unified `GroupKFold`-tuned RF hyperparameters & train/test class counts |
| `table_leakage_audit_v3.csv` | Stages S1–S5 with prevalence, group counts, `RF_F1_Default05`, `RF_F1_ValTuned`, `Val_Threshold`, `RF_PR_AUC`, `RF_ROC_AUC`, `PR_AUC_Lift_Over_Chance` |
| `isolated_controls.csv` | Single-control ablations (ID stripping, exact dedup, distance clustering, shortcut removal) each applied individually against Base |
| `system_a_ablation_curve.csv` | Iterative top-TreeSHAP feature ablation progression on System A past `tcp.flags`/`tcp.checksum` |
| `epsilon_sweep.csv` & `fig_epsilon_sweep.png` | True Euclidean distance clustering sweep across $\epsilon \in [0.001, 0.1]$ with `median_d` and 300-DPI plot |
| `time_split_diagnostics.json` | System B chronological 70/30 split `median_d`, `%` test flows within $d \le 0.01$, and prevalence reconciliation vs. Stage 4 |
| `audit_validation_synthetic.json` | 10,000-flow planted-shortcut vs. genuine-signal controlled validation across Stages 1–4 |
| `raw_columns_inventory.json` & `stateful_arp_results.json` | Raw CSV column inventories & leak-free rolling Layer-2/ARP stateful feature experiments (Stage 4 & Stage 5 + arpwatch rule) |
| `retrieval_selective_prediction.csv` & `fig_selective_prediction.png` | Stage 4 risk-coverage & selective F1 comparison (RF margin, retrieval-only, combined) + 300-DPI plot |
| `bootstrap_v3.json` | 5-seed Stage 4 `eps`-cluster paired bootstrap ($B=5000$) with 95% CI, Holm-Bonferroni p-values, and resolution floor |
| `table2_datasets.csv`, `table3_retrieval_classification.csv`, `table4_baselines_ablation.csv`, `table5_shap_top10.csv` | Core paper tables unified with `best_rf`, tie-aware HNSW Recall@3, and explicit class counts |
| `retrieval_diagnostics.json`, `multiseed_splits.json`, `system_hardware.json`, `latency_benchmark.csv`, `triage_case_study.json` | Retrieval fidelity, multi-seed splits, hardware + e2e timing breakdown, and Stage 4 SOC Triage Cards |
| `fig2_shap_comparison.png` & `fig3_latency_scaling.png` | 300-DPI raw-feature SHAP & 100k FAISS HNSW latency figures |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
