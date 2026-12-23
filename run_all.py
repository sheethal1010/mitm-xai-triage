"""Single-command reproduction script generating all paper tables, peer-review audits, and 300-DPI figures."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Prevent OpenBLAS/OpenMP DLL load-order and thread-pool conflicts when combining
# scikit-learn/SHAP with FAISS HNSW in the same process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if os.name == "nt":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

try:
    import faiss as _faiss  # type: ignore

    if os.name == "nt":
        _faiss.omp_set_num_threads(1)
except ImportError:
    pass

import pandas as pd

from src.data_loader import (
    generate_synthetic_system,
    load_system_a_edge_iiot,
    load_system_b_cic_mitm,
)
from src.evaluate import (
    collect_system_hardware,
    group_kfold_ci,
    plot_latency_scaling,
    plot_shap_comparison,
    run_baselines_and_ablation,
    run_multiseed_and_temporal_splits,
    run_progressive_leakage_audit,
)
from src.explain import generate_triage_card, train_and_explain_rf
from src.preprocess import group_aware_split_and_transform
from src.retrieval import (
    benchmark_latency,
    evaluate_retrieval,
    evaluate_retrieval_diagnostics,
    measure_end_to_end_latency,
)


def run_pipeline(synthetic_test: bool = False, out_dir: Path = Path("results")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if synthetic_test:
        print("[MODE] Running offline synthetic smoke test...")
        datasets = [
            generate_synthetic_system("System A", n_samples=2000, random_state=42),
            generate_synthetic_system("System B", n_samples=2400, random_state=43),
        ]
        index_sizes = (1000, 5000, 10000, 25000)
        n_bootstrap = 2000
        e2e_single_trials = 20
        e2e_batch_size = 200
    else:
        print("[MODE] Running full reproduction on Edge-IIoTset (System A) & CIC MitM (System B)...")
        datasets = [
            load_system_a_edge_iiot(normal_per_file=1200, random_state=42),
            load_system_b_cic_mitm(random_state=42),
        ]
        index_sizes = (1000, 5000, 10000, 25000, 50000, 75000, 100000)
        n_bootstrap = 2000
        e2e_single_trials = 40
        e2e_batch_size = 500

    table2_rows = []
    table3_rows = []
    table4_frames = []
    leakage_audit_frames = []
    shap_tables = {}
    triage_cards = []
    bootstrap_summary = {}
    retrieval_diagnostics = {}
    multiseed_summary = {}
    e2e_latency_summary = {}
    latency_source = None

    for X_df, y, meta in datasets:
        sys_name = meta["system"]
        print(f"\n{'='*60}\nProcessing {sys_name}: {meta['dataset']}\n{'='*60}")

        # Stage 3: Exact-fingerprint GroupShuffleSplit (primary benchmark split)
        data = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=42, dedup_mode="exact"
        )
        if data.zero_overlap_warnings:
            print(f"[WARNING] Zero-overlap features detected in {sys_name}: {data.zero_overlap_warnings}")

        # Stage 4: Near-duplicate epsilon-clustered GroupShuffleSplit (eps=0.01)
        data_stage4 = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=42, dedup_mode="epsilon", eps=0.01
        )

        # 1. Per-class MitM retrieval & index fidelity diagnostics (Stage 3 & Stage 4)
        diag_s3 = evaluate_retrieval_diagnostics(
            data.X_train_scaled,
            data.X_test_scaled,
            data.X_train_pca,
            data.X_test_pca,
            data.y_train,
            data.y_test,
            k=3,
        )
        diag_s4 = evaluate_retrieval_diagnostics(
            data_stage4.X_train_scaled,
            data_stage4.X_test_scaled,
            data_stage4.X_train_pca,
            data_stage4.X_test_pca,
            data_stage4.y_train,
            data_stage4.y_test,
            k=3,
        )
        retrieval_diagnostics[sys_name] = {
            "stage3_exact_fingerprint_split": diag_s3,
            "stage4_near_duplicate_cleaned_split": diag_s4,
        }

        # Branch 1 (Stage 3 primary): PCA(16) + k-NN Retrieval
        ret_metrics, _, _, _ = evaluate_retrieval(
            data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3, 5)
        )

        # Branch 2 (Stage 3 primary): Raw-Feature RF + SHAP
        best_rf, shap_df, _, _ = train_and_explain_rf(
            data.X_train_raw,
            data.y_train,
            data.X_test_raw,
            data.feature_names,
            data.groups_train,
            max_shap_samples=300 if synthetic_test else 500,
            random_state=42,
        )
        shap_tables[sys_name] = shap_df

        # Leak-free 5-fold GroupKFold 95% CI on Raw-Feature RF
        cv_f1, ci_lo, ci_hi = group_kfold_ci(
            best_rf, data.X_train_raw, data.y_train, data.groups_train, n_splits=5
        )

        # 2. Progressive 5-stage leakage & shortcut audit
        df_audit = run_progressive_leakage_audit(
            X_df, y, meta, data_stage3=data, data_stage4=data_stage4, random_state=42
        )
        leakage_audit_frames.append(df_audit)

        # 3 & 4. Null baselines, supervised baselines, ablation & group-level paired bootstrap (B=2000)
        df_base, boot_res, stump_info = run_baselines_and_ablation(
            data, best_rf, sys_name, n_bootstrap=n_bootstrap, random_state=42
        )
        table4_frames.append(df_base)
        bootstrap_summary[sys_name] = boot_res

        # 3b. 5-Seed Multi-Split Evaluation (+ System B time-ordered 70/30 split)
        ms_res = run_multiseed_and_temporal_splits(
            X_df, y, meta, best_rf_template=best_rf, seeds=(42, 101, 202, 303, 404)
        )
        ms_res["decision_stump_rule"] = stump_info
        multiseed_summary[sys_name] = ms_res

        # 5. Honest End-to-End Timing (batch=1 and batch=500 breakdown by component)
        e2e_latency_summary[sys_name] = measure_end_to_end_latency(
            scaler=data.scaler,
            pca=data.pca,
            X_train_pca=data.X_train_pca,
            rf_model=best_rf,
            X_test_raw=data.X_test_raw,
            k=3,
            n_single_trials=e2e_single_trials,
            batch_size=e2e_batch_size,
            random_state=42,
        )

        # 5b. Held-out SOC Triage Card generated strictly from Stage 4 near-duplicate-cleaned split
        _, nn_s4, _, _ = evaluate_retrieval(
            data_stage4.X_train_pca,
            data_stage4.y_train,
            data_stage4.X_test_pca,
            data_stage4.y_test,
            k_list=(1, 3),
        )
        rf_s4, _, shap_pos_s4, shap_idx_s4 = train_and_explain_rf(
            data_stage4.X_train_raw,
            data_stage4.y_train,
            data_stage4.X_test_raw,
            data_stage4.feature_names,
            data_stage4.groups_train,
            max_shap_samples=200 if synthetic_test else 400,
            random_state=42,
        )
        card = generate_triage_card(
            sys_name,
            rf_s4,
            nn_s4,
            data_stage4.X_test_raw,
            data_stage4.X_test_pca,
            data_stage4.y_test,
            data_stage4.y_train,
            shap_pos_s4,
            shap_idx_s4,
            data_stage4.feature_names,
            split_description="Stage 4: Near-duplicate epsilon-clustered GroupShuffleSplit (eps=0.01)",
        )
        triage_cards.append(card)

        # Collect Table II (Dataset Summary)
        table2_rows.append(
            {
                "System": sys_name,
                "Dataset": meta["dataset"],
                "Network_Type": meta["network_type"],
                "Attack_Types": meta["attack_types"],
                "Total_Rows": meta["raw_total_rows"],
                "Unique_Groups": data.n_unique_groups,
                "Stage4_Eps_Clusters": data_stage4.n_unique_groups,
                "Train_Rows": len(data.y_train),
                "Test_Rows": len(data.y_test),
                "Test_MitM": int((data.y_test == 1).sum()),
                "Test_Benign": int((data.y_test == 0).sum()),
                "Clean_Features": len(data.feature_names),
                "PCA_Variance_Retained": round(data.pca_explained_variance, 4),
            }
        )

        # Collect Table III (Pooled + Per-Class MitM Retrieval + Index Fidelity + Classification)
        rf_row = df_base[df_base["Method"].str.contains("Dual-Branch RF")].iloc[0]
        table3_rows.append(
            {
                "System": sys_name,
                "Precision@1": round(ret_metrics["Precision@1"], 4),
                "Precision@3": round(ret_metrics["Precision@3"], 4),
                "MRR": round(ret_metrics["MRR"], 4),
                "MitM_Precision@1": round(ret_metrics["MitM_Precision@1"], 4),
                "MitM_Precision@3": round(ret_metrics["MitM_Precision@3"], 4),
                "MitM_MRR": round(ret_metrics["MitM_MRR"], 4),
                "Raw_vs_PCA_Top3_Jaccard": diag_s3["raw_vs_pca_top3_jaccard_mean"],
                "FAISS_HNSW_Recall@3": diag_s3["faiss_hnsw_recall_at_3_vs_exact"],
                "RF_Accuracy": round(float(rf_row["Accuracy"]), 4),
                "RF_Precision": round(float(rf_row["Precision"]), 4),
                "RF_Recall": round(float(rf_row["Recall"]), 4),
                "RF_F1": round(float(rf_row["F1"]), 4),
                "RF_PR_AUC": round(float(rf_row["PR_AUC"]), 4),
                "GroupKFold_F1_Mean": round(cv_f1, 4),
                "GroupKFold_F1_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            }
        )

        if sys_name == "System B":
            latency_source = data.X_train_pca

        # Release raw unstripped copy after finishing system to keep peak memory low
        meta["raw_unstripped_df"] = None

    # Save all CSVs
    pd.DataFrame(table2_rows).to_csv(out_dir / "table2_datasets.csv", index=False)
    pd.DataFrame(table3_rows).to_csv(out_dir / "table3_retrieval_classification.csv", index=False)
    pd.concat(table4_frames, ignore_index=True).to_csv(
        out_dir / "table4_baselines_ablation.csv", index=False
    )
    pd.concat(leakage_audit_frames, ignore_index=True).to_csv(
        out_dir / "table_leakage_audit.csv", index=False
    )

    shap_combined = pd.concat(
        [
            shap_tables["System A"].head(10).assign(System="System A"),
            shap_tables["System B"].head(10).assign(System="System B"),
        ],
        ignore_index=True,
    )
    shap_combined.to_csv(out_dir / "table5_shap_top10.csv", index=False)

    # Save all JSON diagnostics & statistical tests
    with open(out_dir / "retrieval_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(retrieval_diagnostics, f, indent=2)
    with open(out_dir / "multiseed_splits.json", "w", encoding="utf-8") as f:
        json.dump(multiseed_summary, f, indent=2)
    with open(out_dir / "bootstrap_tests.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_summary, f, indent=2)
    with open(out_dir / "triage_case_study.json", "w", encoding="utf-8") as f:
        json.dump(triage_cards, f, indent=2)

    hardware_report = collect_system_hardware()
    hardware_report["end_to_end_latency_ms"] = e2e_latency_summary
    with open(out_dir / "system_hardware.json", "w", encoding="utf-8") as f:
        json.dump(hardware_report, f, indent=2)

    # Latency benchmark & Figures
    latency_df = benchmark_latency(latency_source, index_sizes=index_sizes, k=3)
    latency_df.to_csv(out_dir / "latency_benchmark.csv", index=False)

    plot_shap_comparison(
        shap_tables["System A"],
        shap_tables["System B"],
        out_dir / "fig2_shap_comparison.png",
    )
    plot_latency_scaling(latency_df, out_dir / "fig3_latency_scaling.png")

    print(f"\n[DONE] All tables, audits, JSONs, and 300-DPI figures saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce MITM XAI Incident Triage experiments.")
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run fast offline verification on synthetic data without downloading Kaggle datasets.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_pipeline(synthetic_test=args.synthetic_test, out_dir=args.out_dir)
