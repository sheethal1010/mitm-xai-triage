<div align="center">

# Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning

[![Open In Colab (Fast ~15-20 min)](https://img.shields.io/badge/Colab-Fast_~15--20m-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_fast.ipynb)
[![Open In Colab (Full Deep)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*Official reproducible **v6 IEEE** implementation for **"Similarity-Based Incident Triage for Man-in-the-Middle Attacks Using Explainable Machine Learning."***

</div>

---

## Core Thesis & v5 Methodological Upgrades

Stateless flow features appear artificially strong on public ARP/DNS spoofing benchmarks, lose substantial discriminative lift under strict zero-leakage controls, and **causal streaming stateful Layer-2 / host-behavior features**—evaluated alongside a **real learned binding-table Arpwatch baseline** and **hybrid selective prediction**—recover performance across both public benchmarks (Systems A–D) and a **6-session cross-tool VMware lab dataset** (System E, including `Ettercap`, `Scapy` low-and-slow spoofing, MAC rotation, and benign GARP churn).

```mermaid
flowchart LR
    A["5-Dataset Telemetry<br/>(Systems A-D Public + System E 6-Session Lab)"] --> B["Causal Streaming State + Leak-Free Preprocessing<br/>(Backward (t-W,t] Pre-Split Windows + Fixed-N Stratified Group Splits<br/>+ FAISS range_search eps=0.01 Clustering)"]
    B --> C["Branch 1: Historical Retrieval<br/>PCA(16) + FAISS HNSW + Selective Prediction"]
    B --> D["Branch 2: Stateless + Causal Stateful RF<br/>Real Learned Binding-Table Arpwatch + Stratified TreeSHAP"]
    C --> E["SOC Triage Card & Verified Claims Ledger<br/>PR-AUC, Normalized Lift, MCC, Benign GARP FPR & SIEM/DAI Playbook"]
    D --> E
```

---

## Datasets (Systems A–E)

| System | Network Domain | Stateful Provenance | Dataset | Source / Kaggle Slug |
| :--- | :--- | :--- | :--- | :--- |
| **System A** | IoT / IIoT (MQTT, Modbus, Sensors) | `capture_level_arp_protocol` | [Edge-IIoTset Cyber Security Dataset of IoT & IIoT](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` |
| **System B** | Smart-Home IoT LAN (UNSW/CIC MitM) | `true_l2_mac_ip` | [CIC MitM ARP Spoofing Attack Dataset](https://www.kaggle.com/datasets/mizanunswcyber/arp-spoofing-based-mitm-attack-dataset) | `mizanunswcyber/arp-spoofing-based-mitm-attack-dataset` |
| **System C** | IoT Testbed (105 Real IoT Devices) | `identifier_free` | [CICIoT2023 (MITM-ArpSpoofing + DNS_Spoofing vs. Benign)](https://www.kaggle.com/datasets/agungpambudi/ciciot2023) | `madhavmalhotra/unb-cic-iot-dataset` / `agungpambudi/ciciot2023` (25k/25k cap) |
| **System D** | UNSW Cyber Range IoT Network | `host_ip_fanin_fanout` | [ToN-IoT Network Dataset (MitM vs. Normal)](https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset) | `arnobbhowmik/ton-iot-network-dataset` (25k/25k cap) |
| **System E** | Multi-Session VMware Lab LAN | `true_l2_mac_ip` | 7-Session Capture (`dsniff` S1–S4, `Ettercap` S5, `Paced3s_Scapy` S6, `Slow15s/Slow45s + ARP-Req op=1 + Benign Binding-Change Churn` S7) | [`data/lab_sessions/DATASHEET.md`](data/lab_sessions/DATASHEET.md) |

---

## Quick Start (Fast Mode vs. Full Deep Archival Mode)

We provide **two reproducible execution profiles** so reviewers and practitioners can verify all 5 systems quickly first, or run the full archival IEEE benchmark:

| Profile | Notebook / Command | Est. 2-vCPU Colab Time | Key Settings |
| :--- | :--- | :---: | :--- |
| **Fast / Mini (`--fast`)** | [`notebooks/reproduce_fast.ipynb`](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_fast.ipynb) · `python run_all.py --fast --systems all` | **~15–20 min** | `max_depth=[10,16,20]`, `HistGradientBoosting`, 3-seed sweep & bootstrap (`B=2000`), 15-step SHAP ablation (`n=100`), full 6-session lab suite |
| **Full Deep (Default)** | [`notebooks/reproduce_all.ipynb`](https://colab.research.google.com/github/sheethal1010/mitm-xai-triage/blob/main/notebooks/reproduce_all.ipynb) · `python run_all.py --systems all` | **~3–5 hrs** | `max_depth=[10,20,None]`, standard `GradientBoosting`, 5-seed sweep & bootstrap (`B=5000`), 25-step SHAP ablation (`n=300`), 100k latency sweep |

### Option A: One-Click Google Colab (Fast or Full Deep)
1. Click **Colab Fast (~15–20m)** (recommended first check) or **Open in Colab (Full Deep)** at the top of this README.
2. In Colab, open **Secrets (key icon)** and add `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Click **Runtime -> Run all**. All v5 tables, JSON audits, verified claims ledger, and 300-DPI figures are exported as `mitm_results_v5_fast.zip` or `mitm_results_v5.zip`.

### Option B: One-Click Kaggle Notebooks
1. Click the **Open in Kaggle** badge at the top of this README.
2. Turn **Internet -> On** in Notebook Options and click **Run All**.

### Option C: Local CLI & Ledger Verification
```bash
git clone https://github.com/sheethal1010/mitm-xai-triage.git
cd mitm-xai-triage
pip install -r requirements.txt
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"

# Quick ~15-20 min reproduction across all 5 systems (A-E)
python run_all.py --fast --systems all --out-dir results_fast
python scripts/verify_ledger.py --results-dir results_fast

# Full deep archival IEEE reproduction across all 5 systems (A-E)
python run_all.py --systems all
python scripts/verify_ledger.py --results-dir results

# Run only System E (6-session VMware lab, no Kaggle credentials needed)
python run_all.py --fast --systems E --out-dir results_fast
python scripts/verify_ledger.py --results-dir results_fast

# Offline smoke test across synthetic A-E
python run_all.py --synthetic-test --fast
```

---

## Repository Structure

```text
mitm-xai-triage/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.py                      # Modular v5 runner (--systems A,B,C,D,E)
├── data/lab_sessions/
│   ├── DATASHEET.md                # Full 6-session lab topology, PCAP SHA-256 hashes, & schema
│   └── session_{1..6}_{raw.csv,truth.json}
├── scripts/
│   ├── capture_lab_ssh.py          # Host-side VMware SSH/SCP + tshark orchestrator
│   └── verify_ledger.py            # Automated consistency auditor across all v5 CSVs/JSONs
├── notebooks/
│   ├── reproduce_fast.ipynb        # Quick ~15-20 min Colab/Kaggle runner (exports mitm_results_v5_fast.zip)
│   └── reproduce_all.ipynb         # Full deep archival Colab/Kaggle runner (exports mitm_results_v5.zip)
├── src/
│   ├── data_loader.py              # Systems A-D Kaggle loaders + stateful provenance + inventory
│   ├── lab_loader.py               # System E 6-session loader, idle tail trim, causal buffer, cross-tool tests & ablations
│   ├── preprocess.py               # Numeric coercion, fixed-N StratifiedGroupKFold, FAISS range_search clustering
│   ├── stateful.py                 # Causal pre-split O(N) streaming state, Real Learned Arpwatch, & v5 metrics
│   ├── retrieval.py                # MitM-only P@k/MRR, tie-aware HNSW Recall@3, selective prediction, latency
│   ├── explain.py                  # Unified GroupKFold RF, stratified TreeSHAP (n<=500), SOC Triage Cards
│   └── evaluate.py                 # Fixed-N stratified 5-stage audit, 5-seed epsilon sweep, B=5000 cluster bootstrap
└── results/                        # Verified CSV tables, JSON audits, claims ledger, 300-DPI PNGs
```

## Generated v6 Artifacts (`results/`)

| File | Description |
| :--- | :--- |
| `table_cross_dataset_audit_v6.csv` | Fixed-$N$ stratified 5-stage audit (`clustering_feature_set="stateless_standardized_features"`) with `pr_auc`, `raw_lift`, `normalized_lift`, `mcc`, `f1_val_tuned`, `f1_trivial_all_pos`, `n_exact_groups`, `n_eps_clusters` |
| `time_purged_prequential_v6.json` | Time-purged chronological 70/30 + 3-fold expanding-window prequential embargo (`>=60s`) on Systems B & D + stateful feature-space NN proximity comparison |
| `rule_ablation_v6.json` | Explicitly ablated rule baselines (`Arpwatch_BindingOnly`, `Arpwatch_BindingPlusGARP`, `Arpwatch_Full` on B/E; `Host_Fanout_Rule` on D; `NA_No_MAC` on A) with packet- & event-level churn FPs |
| `session7_regime_ttd_v6.json` | Session 7 per-regime metrics (`ARP_Spoofing_Slow15s`, `ARP_Spoofing_Slow45s`, `ARP_Request_Poisoning`) + Time-to-Detect (TTD in seconds from first attack packet) |
| `stateful_cross_dataset_v6.json` | Causal streaming stateful recovery (`Stateful-Only RF` & `Combined RF` first-class) + separated `Split_A`/`Split_B` blind tests (`block_sec=60s`, explicit Holm family) & 7×7 matrix |
| `bootstrap_v6.json` | 5-seed Stage 4 stratified `eps`-cluster bootstrap (`B=5000`, explicit `holm_family_size`/`holm_family_members`) on PR-AUC, MCC, & Val-F1 |
| `system_e_window_sweep.csv`, `system_e_feature_ablation.csv`, `system_e_sensitivity_v6.json` | System E window/buffer sweep (S5–S7), 9-feature ablation, & packet-vs-window (+ non-circular MAC-feature drop) comparison |
| `system_a_ablation_curve.csv`, `system_c_ablation_curve.csv` | Iterative top-TreeSHAP feature ablation curves for Edge-IIoTset (System A) and CICIoT2023 (System C) |
| `claims_ledger_v6.json` | Provenance ledger verified by `scripts/verify_ledger.py` (zero duplicate/mismatched numbers) |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
