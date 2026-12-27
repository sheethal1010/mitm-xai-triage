<div align="center">

# Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*Official reproducible Sprint 2 (v4) IEEE implementation for **"Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning."***

</div>

---

## Core Thesis & Architecture Overview

Stateless flow features appear artificially strong on public ARP/DNS spoofing benchmarks, lose substantial discriminative lift under strict zero-leakage controls, and **stateful Layer-2 / host-behavior features**—evaluated alongside an **arpwatch/DAI rule baseline** and **hybrid selective prediction**—recover performance across both public benchmarks (Systems A–D) and a multi-session VMware lab dataset (System E).

```mermaid
flowchart LR
    A["5-Dataset Telemetry<br/>(Systems A-D Public + System E 4-Session Lab)"] --> B["Leak-Free Preprocessing<br/>(Numeric Coercion + Train-Only OHE/Scaler<br/>+ FAISS range_search eps=0.01 Clustering)"]
    B --> C["Branch 1: Historical Retrieval<br/>PCA(16) + FAISS HNSW + Selective Prediction"]
    B --> D["Branch 2: Stateless + Stateful Layer-2 RF<br/>O(N) Rolling MAC/IP/ARP Windows + Stratified TreeSHAP"]
    C --> E["SOC Triage Card & Claims Ledger<br/>Confidence + Top-3 Cases + SHAP Drivers + SIEM/DAI Playbook"]
    D --> E
```

---

## Datasets (Systems A–E)

| System | Network Domain | Dataset | Source / Kaggle Slug |
| :--- | :--- | :--- | :--- |
| **System A** | IoT / IIoT (MQTT, Modbus, Sensors) | [Edge-IIoTset Cyber Security Dataset of IoT & IIoT](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` |
| **System B** | Enterprise LAN (TCP/IP, ARP) | [CIC MitM ARP Spoofing Attack Dataset](https://www.kaggle.com/datasets/mizanunswcyber/arp-spoofing-based-mitm-attack-dataset) | `mizanunswcyber/arp-spoofing-based-mitm-attack-dataset` |
| **System C** | IoT Testbed (105 Real IoT Devices) | [CICIoT2023 (MITM-ArpSpoofing + DNS_Spoofing vs. Benign)](https://www.kaggle.com/datasets/agungpambudi/ciciot2023) | `madhavmalhotra/unb-cic-iot-dataset` / `agungpambudi/ciciot2023` (25k/25k cap) |
| **System D** | UNSW Cyber Range IoT Network | [ToN-IoT Network Dataset (MitM vs. Normal)](https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset) | `arnobbhowmik/ton-iot-network-dataset` (25k/25k cap) |
| **System E** | Multi-Session VMware Lab LAN | Local 4-Session Capture (`arpspoof` + `dnsspoof`, MAC rotated on S2–S4) | `data/lab_sessions/` via [`scripts/capture_lab_ssh.py`](scripts/capture_lab_ssh.py) |

---

## Quick Start

### Option A: One-Click Google Colab (Recommended)
1. Click the **Open in Colab** badge at the top of this README.
2. In Colab, open **Secrets (key icon)** and add `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Click **Runtime -> Run all**. All v4 tables, JSON audits, claims ledger, and 300-DPI figures are exported as `mitm_results_v4.zip`.

### Option B: One-Click Kaggle Notebooks
1. Click the **Open in Kaggle** badge at the top of this README.
2. Turn **Internet -> On** in Notebook Options and click **Run All**.

### Option C: Local CLI & Modular System Selection
```bash
git clone https://github.com/sheethal1010/mitm-xai-triage.git
cd mitm-xai-triage
pip install -r requirements.txt
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"

# Run all 5 systems (A-E; System E skipped gracefully if data/lab_sessions/ is empty)
python run_all.py --systems all

# Run only newly added systems C, D, and E without re-running A & B
python run_all.py --systems C,D,E

# Offline smoke test across synthetic A-E
python run_all.py --synthetic-test
```

### Option D: Capturing the 4-Session VMware Lab Dataset (System E, Host PC Only)
```bash
python scripts/capture_lab_ssh.py \
  --ubuntu-ip 192.168.56.101 --kali-ip 192.168.56.102 --meta-ip 192.168.56.103 \
  --ubuntu-user ubuntu --kali-user kali --iface eth0 --sessions 4
```
Exports `data/lab_sessions/session_{1..4}_raw.csv` (23 `tshark` fields) and `session_{1..4}_truth.json` with per-session MAC rotation on sessions 2–4 and a 5-second transition cooldown buffer enforced in [`src/lab_loader.py`](src/lab_loader.py).

---

## Repository Structure

```text
mitm-xai-triage/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.py                  # Modular v4 runner (--systems A,B,C,D,E)
├── scripts/
│   └── capture_lab_ssh.py      # Host-side VMware 4-session SSH/SCP + tshark orchestrator
├── notebooks/
│   └── reproduce_all.ipynb     # One-click Colab & Kaggle notebook (exports mitm_results_v4.zip)
├── src/
│   ├── data_loader.py          # Systems A-D Kaggle loaders + raw column inventory
│   ├── lab_loader.py           # System E loader, 5s cooldown labeling, true cross-session eval
│   ├── preprocess.py           # Numeric coercion, train-only OHE/scaler, FAISS range_search clustering
│   ├── stateful.py             # O(N) deque+Counter rolling Layer-2 features + planted-shortcut audit
│   ├── retrieval.py            # MitM-only P@k/MRR, tie-aware HNSW Recall@3, selective prediction, latency
│   ├── explain.py              # Unified GroupKFold RF, stratified TreeSHAP (n<=500), SOC Triage Cards
│   └── evaluate.py             # 5-dataset audit, Nystroem+LinearSVC, B=5000 PR-AUC & Val-F1 bootstrap
└── results/                    # Verified CSV tables, JSON audits, claims ledger, 300-DPI PNGs
```

## Generated Sprint 2 (v4) Artifacts (`results/`)

| File | Description |
| :--- | :--- |
| `table_cross_dataset_audit_v4.csv` | Unified 5-stage progressive audit (S1–S5) across Systems A–E + System E blind cross-session test |
| `stateful_cross_dataset_v4.json` | Stateless vs. Stateful vs. Combined vs. Arpwatch/DAI rule across Stage 4/5 + System E `S_i -> S_j` matrix |
| `fig_cross_dataset_audit.png` | 300-DPI 2-panel headline figure: PR-AUC Lift across S1–S5 & Stage 4 stateful Layer-2 recovery |
| `bootstrap_v4.json` | 5-seed Stage 4 `eps`-cluster paired bootstrap (`B=5000`) for **both PR-AUC and Val-Tuned F1** with Cohen's $d$ & Holm p-values |
| `raw_columns_inventory_v4.json` | Complete pre-stripping raw CSV column inventories for all evaluated datasets (Systems A–E) |
| `claims_ledger_v4.json` | Automated provenance ledger mapping every headline metric to its exact CSV/JSON file and key |
| `rf_hyperparameters.json`, `isolated_controls.csv`, `system_a_ablation_curve.csv`, `epsilon_sweep.csv`, `time_split_diagnostics.json`, `audit_validation_synthetic.json` | Sprint 1/2 reproducibility, hyperparameter, ablation, and synthetic validation artifacts |
| `table2_datasets.csv`, `table3_retrieval_classification.csv`, `table4_baselines_ablation.csv`, `table5_shap_top10.csv`, `retrieval_diagnostics.json`, `retrieval_selective_prediction.csv`, `system_hardware.json`, `latency_benchmark.csv`, `triage_case_study.json` | Core benchmark tables, selective prediction, hardware timing, and Stage 4 SOC Triage Cards |
| `fig_epsilon_sweep.png`, `fig_selective_prediction.png`, `fig2_shap_comparison.png`, `fig3_latency_scaling.png` | 300-DPI IEEE-ready figures |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
