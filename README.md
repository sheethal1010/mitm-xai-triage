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
    A["Raw Network Telemetry<br/>(Edge-IIoTset / CIC MitM)"] --> B["Leak-Free Preprocessing<br/>(Numeric Coercion + Train-Only OHE/Scaler<br/>+ Exact-Fingerprint GroupShuffleSplit)"]
    B --> C["Branch 1: Historical Retrieval<br/>PCA(16) + Euclidean k-NN / FAISS HNSW"]
    B --> D["Branch 2: Explainable Classification<br/>Raw-Feature Random Forest + TreeExplainer SHAP"]
    C --> E["SOC Triage Card<br/>Confidence + Top-3 Similar Cases<br/>+ Top-3 SHAP Drivers + Playbook"]
    D --> E
```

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

---

## Datasets

Both public Kaggle benchmark datasets are automatically downloaded via `kagglehub` in [`src/data_loader.py`](src/data_loader.py):

| System | Network Domain | Dataset | Kaggle Slug | Rows (Unique Groups) | Clean Features |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **System A** | IoT / IIoT (MQTT, Modbus, Sensors) | [Edge-IIoTset Cyber Security Dataset of IoT & IIoT](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | 13,229 (12,318) | 49 |
| **System B** | Enterprise LAN (TCP/IP, ARP) | [CIC MitM ARP Spoofing Attack Dataset](https://www.kaggle.com/datasets/mizanunswcyber/arp-spoofing-based-mitm-attack-dataset) | `mizanunswcyber/arp-spoofing-based-mitm-attack-dataset` | 69,248 (31,498) | 89 |

---

## Verified Results Summary

All tables and 300-DPI figures below were generated under exact-fingerprint group-aware splitting (`results/`):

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
3. Click **Runtime -> Run all**. All tables and 300-DPI figures are saved to `results/`.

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

To run a fast offline smoke test on synthetic data (verifying the full pipeline without downloading Kaggle datasets):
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
├── run_all.py                  # Single-command full reproduction
├── notebooks/
│   └── reproduce_all.ipynb     # One-click Google Colab & Kaggle notebook
├── src/
│   ├── data_loader.py          # Edge-IIoTset (all sensors) & CIC MitM loaders
│   ├── preprocess.py           # Leak-free numeric coercion, OHE, group-aware split
│   ├── retrieval.py            # PCA/AE embeddings, P@k, MRR, FAISS HNSW latency
│   ├── explain.py              # Raw-feature RF, TreeExplainer SHAP, Triage Cards
│   └── evaluate.py             # Baselines, Ablation, GroupKFold CI, McNemar test
└── results/                    # Verified CSV tables, JSON case study, 300-DPI PNGs
```

## Generated Artifacts (`results/`)

| File | Description |
| :--- | :--- |
| [`table2_datasets.csv`](results/table2_datasets.csv) | Dataset statistics after leak-free cleaning and group-aware splitting |
| [`table3_retrieval_classification.csv`](results/table3_retrieval_classification.csv) | System A & System B Precision@1, Precision@3, MRR, Accuracy, F1, PR-AUC, and 5-fold GroupKFold 95% CIs |
| [`table4_baselines_ablation.csv`](results/table4_baselines_ablation.csv) | Baseline models (LR, RBF-SVM, GBDT, MLP, DT, NB) and ablation configurations (including Autoencoder+k-NN) |
| [`table5_shap_top10.csv`](results/table5_shap_top10.csv) | Top-10 raw-feature SHAP importances for System A and System B |
| [`latency_benchmark.csv`](results/latency_benchmark.csv) | Query latency scaling (Brute-Force k-NN vs. FAISS HNSW up to 100k alerts) |
| [`mcnemar_pvalues.json`](results/mcnemar_pvalues.json) | Exact McNemar statistical significance p-values |
| [`triage_case_study.json`](results/triage_case_study.json) | Concrete SOC Triage Card examples for Section IV-E |
| [`fig2_shap_comparison.png`](results/fig2_shap_comparison.png) | Side-by-side 300-DPI raw-feature SHAP chart |
| [`fig3_latency_scaling.png`](results/fig3_latency_scaling.png) | 300-DPI query latency curve (Brute-Force k-NN vs. FAISS HNSW up to 100k alerts) |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
