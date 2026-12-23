<div align="center">

# Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*Official reproducible implementation for **"Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning."***

</div>

---

## Architecture Overview (Dual-Branch Pipeline)

To prevent dimensionality reduction from degrading classification accuracy or obscuring feature-level explainability, the framework **decouples retrieval indexing from explainable classification**:

```mermaid
flowchart LR
    A["Raw Network Telemetry<br/>(Edge-IIoTset / CIC MitM)"] --> B["Leak-Free Preprocessing<br/>(Numeric Coercion + Train-Only OHE/Scaler<br/>+ Exact & Epsilon-Cluster Group Splits)"]
    B --> C["Branch 1: Historical Retrieval<br/>PCA(16) + Euclidean k-NN / FAISS HNSW"]
    B --> D["Branch 2: Explainable Classification<br/>Raw-Feature Random Forest + TreeExplainer SHAP"]
    C --> E["SOC Triage Card<br/>Confidence + Top-3 Similar Cases<br/>+ Top-3 SHAP Drivers + SIEM/DAI Playbook"]
    D --> E
```

1. **Leak-Free Preprocessing & 5-Stage Progressive Audit (`src/preprocess.py`, `src/evaluate.py`)**
   - Strict numeric coercion (`pd.to_numeric`) prior to merging attack/benign CSVs to eliminate string-vs-float (`"0"` vs. `"0.0"`) encoding artifacts.
   - `OneHotEncoder` and `StandardScaler` fit strictly on the training split.
   - Exact-fingerprint **`GroupShuffleSplit`** (Stage 3), near-duplicate **$\epsilon$-clustered group split** ($\epsilon = 0.01$, Stage 4), and **indirect-shortcut ablation** (Stage 5) audited side-by-side against naive random splits (Stages 1–2).
2. **Branch 1 — Per-Class MitM Retrieval & Index Fidelity (`src/retrieval.py`)**
   - Reports **MitM-only** `Precision@1`, `Precision@3`, and `MRR` separately from pooled metrics.
   - Measures **Raw-space vs. PCA(16) Top-3 Jaccard overlap**, **FAISS HNSW Recall@3 vs. Exact Brute-Force k-NN** on held-out test queries, and nearest train-to-test Euclidean distance distributions (`median`, `p05`).
   - Benchmarks end-to-end component latency (`batch=1` and `batch=500`: `pca_transform`, `faiss_hnsw_query`, `rf_predict`, `treeshap_explain`) alongside 100k stress-test scaling (resampled 16-D embeddings with $\sigma = 10^{-3}$ Gaussian jitter).
3. **Branch 2 — Explainable Classification, Null Baselines & Group Bootstrap (`src/explain.py`, `src/evaluate.py`)**
   - `RandomForestClassifier` trained directly on **raw named network features** with `shap.TreeExplainer`.
   - Benchmarked against **Majority Class**, **Depth-1 Decision Stump** (logging exact split feature & threshold), 6 supervised baselines, and ablations across **5 GroupShuffleSplit seeds** (`42, 101, 202, 303, 404`) plus a **time-ordered 70/30 split** on System B.
   - Statistical significance evaluated via **group-level paired bootstrap** ($B = 2000$ resamples over unique test groups) with **Holm-Bonferroni** correction.
   - Held-out **SOC Triage Card** generated strictly from the Stage 4 near-duplicate-cleaned split with SIEM/switch CAM lookup playbooks.

---

## Datasets

Both public Kaggle benchmark datasets are automatically downloaded via `kagglehub` in [`src/data_loader.py`](src/data_loader.py):

| System | Network Domain | Dataset | Kaggle Slug | Rows (Unique Groups) | Clean Features |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **System A** | IoT / IIoT (MQTT, Modbus, Sensors) | [Edge-IIoTset Cyber Security Dataset of IoT & IIoT](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | 13,229 (12,318) | 49 |
| **System B** | Enterprise LAN (TCP/IP, ARP) | [CIC MitM ARP Spoofing Attack Dataset](https://www.kaggle.com/datasets/mizanunswcyber/arp-spoofing-based-mitm-attack-dataset) | `mizanunswcyber/arp-spoofing-based-mitm-attack-dataset` | 69,248 (31,498) | 89 |

---

## Verified Results Summary

All tables and 300-DPI figures are saved in `results/`:

| System | Precision@1 | Precision@3 | MRR | RF Accuracy | RF F1 | RF PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **System A** (Edge-IIoTset) | 0.9952 | 0.9950 | 0.9952 | 0.9954 | 0.9344 | 0.9608 |
| **System B** (CIC MitM ARP Spoofing) | 0.8333 | 0.8295 | 0.8535 | 0.8502 | 0.8251 | 0.9647 |

<details>
<summary><b>View Generated 300-DPI Figures (SHAP Comparison &amp; FAISS HNSW Latency Scaling)</b></summary>

<br/>

![Raw-Feature SHAP Comparison](results/fig2_shap_comparison.png)

![Retrieval Latency Scaling: Brute-Force k-NN vs. FAISS HNSW](results/fig3_latency_scaling.png)

</details>

---

## Quick Start

### Option A: One-Click Google Colab (Recommended)
1. Click the **Open in Colab** badge at the top of this README.
2. In Colab, open the left sidebar **Secrets (key icon)** and add `KAGGLE_USERNAME` and `KAGGLE_KEY` (never hardcode credentials in code).
3. Click **Runtime -> Run all**. All tables, peer-review JSON audits, and 300-DPI figures are exported as `mitm_results_v2.zip`.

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

To run a fast offline smoke test on synthetic data (verifying all 6 peer-review audit modules without downloading Kaggle datasets):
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
├── run_all.py                  # Single-command full reproduction & peer-review audit runner
├── notebooks/
│   └── reproduce_all.ipynb     # One-click Google Colab & Kaggle notebook (exports mitm_results_v2.zip)
├── src/
│   ├── data_loader.py          # Edge-IIoTset (all sensors) & CIC MitM loaders (+ timestamps)
│   ├── preprocess.py           # Numeric coercion, OHE, exact & epsilon-clustered splits, shortcut ablation
│   ├── retrieval.py            # Pooled & MitM-only P@k/MRR, Jaccard, HNSW Recall@3, e2e latency
│   ├── explain.py              # Raw-feature RF, TreeExplainer SHAP, Stage-4 SOC Triage Cards
│   └── evaluate.py             # 5-stage leakage audit, null/ML baselines, 5-seed + temporal, group bootstrap
└── results/                    # Verified CSV tables, JSON audits & case studies, 300-DPI PNGs
```

## Generated Artifacts (`results/`)

| File | Description |
| :--- | :--- |
| `table2_datasets.csv` | Dataset statistics after leak-free cleaning, exact grouping, and Stage 4 $\epsilon$-clustering |
| `table3_retrieval_classification.csv` | Pooled + **MitM-only** P@1/P@3/MRR, Raw-vs-PCA Top-3 Jaccard, FAISS HNSW Recall@3, RF metrics & GroupKFold 95% CIs |
| `table_leakage_audit.csv` | **5-stage progressive leakage & shortcut audit** (Naive random -> Coerced random -> Exact group -> $\epsilon$-cluster -> Shortcut ablation) |
| `table4_baselines_ablation.csv` | **Null baselines** (Majority Class, Depth-1 Decision Stump with split rule), 6 supervised baselines, and ablations |
| `table5_shap_top10.csv` | Top-10 raw-feature SHAP importances for System A and System B |
| `retrieval_diagnostics.json` | Stage 3 & Stage 4 pooled/MitM retrieval, Raw-vs-PCA Jaccard, FAISS Recall@3, and train-to-test NN distances (`median`, `p05`) |
| `multiseed_splits.json` | 5-seed `GroupShuffleSplit` (`[42, 101, 202, 303, 404]`) mean/95% CI, Decision Stump rule, and System B time-ordered 70/30 split |
| `bootstrap_tests.json` | Group-level paired bootstrap F1 tests ($B=2000$ over unique test groups) with Holm-Bonferroni adjusted p-values |
| `system_hardware.json` | CPU model, cores, RAM, thread settings, and honest single-alert (`batch=1`) + batch (`batch=500`) component latency breakdown |
| `latency_benchmark.csv` | Query latency scaling (Brute-Force k-NN vs. FAISS HNSW up to 100k resampled embeddings, $\sigma = 10^{-3}$) |
| `triage_case_study.json` | Held-out SOC Triage Cards generated from Stage 4 near-duplicate-cleaned split with SIEM/switch CAM lookup playbooks |
| `fig2_shap_comparison.png` | Side-by-side 300-DPI raw-feature SHAP chart |
| `fig3_latency_scaling.png` | 300-DPI query latency curve (Brute-Force k-NN vs. FAISS HNSW up to 100k alerts) |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
