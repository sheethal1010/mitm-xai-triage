"""Single-command Sprint 1 (v3) IEEE reproduction script generating all tables, audits, and 300-DPI figures."""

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
    fit_and_eval_with_val_threshold,
    group_kfold_ci,
    plot_epsilon_sweep,
    plot_latency_scaling,
    plot_shap_comparison,
    run_baselines_and_ablation,
    run_epsilon_sweep,
    run_multiseed_and_temporal_splits,
    run_progressive_leakage_audit_v3,
    run_stage4_5seed_cluster_bootstrap_v3,
    run_system_a_iterative_shap_ablation,
    run_time_split_reconciliation,
)
from src.explain import (
    compute_shap_for_rf,
    extract_rf_hyperparameters,
    generate_triage_card,
    train_and_explain_rf,
    tune_rf_with_groupkfold,
)
from src.preprocess import group_aware_split_and_transform
from src.retrieval import (
    benchmark_latency,
    evaluate_retrieval,
    evaluate_retrieval_diagnostics,
    evaluate_selective_prediction,
    measure_end_to_end_latency,
    plot_selective_prediction,
)
from src.stateful import (
    run_planted_shortcut_synthetic_audit,
    run_stateful_layer2_experiment,
)


def run_pipeline(synthetic_test: bool = False, out_dir: Path = Path("results")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if synthetic_test:
        print("[MODE] Running offline synthetic v3 smoke test...")
        datasets = [
            generate_synthetic_system("System A", n_samples=1600, random_state=42),
            generate_synthetic_system("System B", n_samples=2000, random_state=43),
        ]
        index_sizes = (1000, 5000, 10000, 25000)
        n_bootstrap_v3 = 5000
        e2e_single_trials = 20
        e2e_batch_size = 200
        synth_audit_flows = 4000
    else:
        print("[MODE] Running full v3 IEEE reproduction on Edge-IIoTset (System A) & CIC MitM (System B)...")
        datasets = [
            load_system_a_edge_iiot(normal_per_file=1200, random_state=42),
            load_system_b_cic_mitm(random_state=42),
        ]
        index_sizes = (1000, 5000, 10000, 25000, 50000, 75000, 100000)
        n_bootstrap_v3 = 5000
        e2e_single_trials = 40
        e2e_batch_size = 500
        synth_audit_flows = 10_000

    table2_rows = []
    table3_rows = []
    table4_frames = []
    leakage_audit_v3_frames = []
    isolated_controls_frames = []
    epsilon_sweep_frames = []
    selective_pred_frames = []

    shap_tables = {}
    triage_cards = []
    rf_hyperparams_log = {}
    raw_columns_inventory = {}
    retrieval_diagnostics = {}
    multiseed_summary = {}
    stateful_arp_results = {}
    bootstrap_v3_summary = {}
    e2e_latency_summary = {}
    time_split_diagnostics = {}
    system_a_ablation_df = None
    latency_source = None

    eps_grid = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)

    for X_df, y, meta in datasets:
        sys_name = meta["system"]
        print(f"\n{'='*65}\nProcessing {sys_name}: {meta['dataset']}\n{'='*65}")

        raw_columns_inventory[sys_name] = meta["raw_columns_inventory"]

        # Stage 3: Exact-fingerprint GroupShuffleSplit (primary benchmark split)
        data = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=42, dedup_mode="exact"
        )
        if data.zero_overlap_warnings:
            print(f"[WARNING] Zero-overlap features detected in {sys_name}: {data.zero_overlap_warnings}")

        # TASK 1: Tune unified GroupKFold RF ONCE and reuse identically everywhere
        print(f"  [Task 1] Tuning unified GroupKFold Random Forest for {sys_name}...")
        best_rf, cv_best_f1 = tune_rf_with_groupkfold(
            data.X_train_raw, data.y_train, data.groups_train, random_state=42
        )
        train_mitm = int((data.y_train == 1).sum())
        train_benign = int((data.y_train == 0).sum())
        test_mitm = int((data.y_test == 1).sum())
        test_benign = int((data.y_test == 0).sum())
        rf_hyperparams_log[sys_name] = {
            "selected_hyperparameters": extract_rf_hyperparameters(best_rf),
            "groupkfold_gridsearch_best_f1": round(cv_best_f1, 4),
            "stage3_split_class_counts": {
                "train_total": int(len(data.y_train)),
                "train_mitm": train_mitm,
                "train_benign": train_benign,
                "train_mitm_pct": round(float(data.y_train.mean()), 4),
                "test_total": int(len(data.y_test)),
                "test_mitm": test_mitm,
                "test_benign": test_benign,
                "test_mitm_pct": round(float(data.y_test.mean()), 4),
                "majority_class_predicted_by_dummy": (
                    "MitM (1)" if train_mitm > train_benign else "Normal (0)"
                ),
            },
        }

        # TASK 3: True Euclidean distance epsilon sweep (precomputes exact eps=0.01 groups too!)
        print(f"  [Task 3] Running true-distance epsilon sweep {eps_grid}...")
        df_sweep, groups_by_eps = run_epsilon_sweep(
            X_df, y, sys_name, best_rf_template=best_rf, eps_values=eps_grid, random_state=42
        )
        epsilon_sweep_frames.append(df_sweep)

        # Stage 4 split using exact true-distance eps=0.01 connected-component clusters
        eps_001_groups = groups_by_eps[0.01]
        data_stage4 = group_aware_split_and_transform(
            X_df,
            y,
            test_size=0.30,
            n_pca=16,
            random_state=42,
            dedup_mode="epsilon",
            eps=0.01,
            precomputed_groups=eps_001_groups,
        )

        # Retrieval diagnostics (pooled + MitM-only, Jaccard, distance-tie-aware HNSW Recall@3, NN dists)
        print(f"  [Task 6a] Computing distance-tie-aware retrieval diagnostics...")
        diag_s3 = evaluate_retrieval_diagnostics(
            data.X_train_scaled, data.X_test_scaled,
            data.X_train_pca, data.X_test_pca,
            data.y_train, data.y_test, k=3,
        )
        diag_s4 = evaluate_retrieval_diagnostics(
            data_stage4.X_train_scaled, data_stage4.X_test_scaled,
            data_stage4.X_train_pca, data_stage4.X_test_pca,
            data_stage4.y_train, data_stage4.y_test, k=3,
        )
        retrieval_diagnostics[sys_name] = {
            "stage3_exact_fingerprint_split": diag_s3,
            "stage4_true_distance_eps_0_01_split": diag_s4,
        }

        # Branch 1 (Stage 3 primary)
        ret_metrics, _, _, _ = evaluate_retrieval(
            data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3, 5)
        )

        # Branch 2 SHAP on unified best_rf
        shap_df, _, _ = compute_shap_for_rf(
            best_rf,
            data.X_test_raw,
            data.feature_names,
            max_shap_samples=300 if synthetic_test else 500,
            random_state=42,
        )
        shap_tables[sys_name] = shap_df

        # Leak-free 5-fold GroupKFold 95% CI on unified best_rf
        cv_f1, ci_lo, ci_hi = group_kfold_ci(
            best_rf, data.X_train_raw, data.y_train, data.groups_train, n_splits=5
        )

        # TASK 2: Progressive 5-stage audit (unified RF + Val_Threshold) + isolated single-control ablations
        print(f"  [Task 2] Running v3 progressive audit & isolated controls...")
        df_audit_v3, df_iso = run_progressive_leakage_audit_v3(
            X_df, y, meta, data_stage3=data, data_stage4=data_stage4,
            best_rf_template=best_rf, random_state=42,
        )
        leakage_audit_v3_frames.append(df_audit_v3)
        isolated_controls_frames.append(df_iso)

        if sys_name == "System A":
            print("  [Task 2b] Running System A iterative top-TreeSHAP ablation curve...")
            system_a_ablation_df = run_system_a_iterative_shap_ablation(
                data_stage4,
                best_rf_template=best_rf,
                max_steps=15 if synthetic_test else 25,
                max_shap_samples=200 if synthetic_test else 300,
                random_state=42,
            )

        # Table 4 baselines & ablations using unified best_rf
        df_base, stump_info = run_baselines_and_ablation(data, best_rf, sys_name, random_state=42)
        table4_frames.append(df_base)

        # Multi-seed Stage 3 summary + System B time-split reconciliation
        ms_res = run_multiseed_and_temporal_splits(
            X_df, y, meta, best_rf_template=best_rf, seeds=(42, 101, 202, 303, 404)
        )
        ms_res["decision_stump_rule"] = stump_info
        multiseed_summary[sys_name] = ms_res

        if sys_name == "System B":
            print("  [Task 3b] Computing System B time-ordered split distance reconciliation...")
            time_split_diagnostics = run_time_split_reconciliation(
                X_df, y, meta, data_stage4=data_stage4, best_rf_template=best_rf, random_state=42
            )

        # TASK 5: Leak-free stateful Layer-2 / host-behavior feature experiment
        print(f"  [Task 5] Running stateful Layer-2 / ARP feature experiment for {sys_name}...")
        stateful_arp_results[sys_name] = run_stateful_layer2_experiment(
            X_df,
            y,
            meta,
            data_stage4=data_stage4,
            rf_template=best_rf,
            val_eval_fn=fit_and_eval_with_val_threshold,
            random_state=42,
        )

        # TASK 6b: Selective prediction on strict Stage 4 split
        print(f"  [Task 6b] Evaluating selective prediction on Stage 4 split...")
        s4_eval = fit_and_eval_with_val_threshold(
            data_stage4.X_train_raw, data_stage4.y_train, data_stage4.groups_train,
            data_stage4.X_test_raw, data_stage4.y_test,
            rf_template=best_rf, is_group_split=True, random_state=42, return_probs=True,
        )
        df_sel = evaluate_selective_prediction(
            system_name=sys_name,
            rf_probs=s4_eval["_probs"],
            val_threshold=s4_eval["val_threshold"],
            y_test=data_stage4.y_test,
            X_train_pca=data_stage4.X_train_pca,
            y_train=data_stage4.y_train,
            X_test_pca=data_stage4.X_test_pca,
        )
        selective_pred_frames.append(df_sel)

        # TASK 7: Cluster-level 5-seed paired bootstrap (B=5000) on strict Stage 4 split
        print(f"  [Task 7] Running 5-seed Stage 4 cluster bootstrap (B={n_bootstrap_v3})...")
        bootstrap_v3_summary[sys_name] = run_stage4_5seed_cluster_bootstrap_v3(
            X_df,
            y,
            eps_groups=eps_001_groups,
            best_rf_template=best_rf,
            system_name=sys_name,
            seeds=(42, 101, 202, 303, 404),
            n_bootstrap=n_bootstrap_v3,
        )

        # End-to-end latency breakdown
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

        # Held-out SOC Triage Card generated strictly from true-distance Stage 4 split (unified RF)
        _, nn_s4, _, _ = evaluate_retrieval(
            data_stage4.X_train_pca, data_stage4.y_train,
            data_stage4.X_test_pca, data_stage4.y_test, k_list=(1, 3),
        )
        rf_s4, _, shap_pos_s4, shap_idx_s4 = train_and_explain_rf(
            data_stage4.X_train_raw,
            data_stage4.y_train,
            data_stage4.X_test_raw,
            data_stage4.feature_names,
            data_stage4.groups_train,
            max_shap_samples=200 if synthetic_test else 400,
            random_state=42,
            rf_template=best_rf,
        )
        triage_cards.append(
            generate_triage_card(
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
                split_description="Stage 4: True Euclidean distance epsilon-clustered split (eps=0.01)",
            )
        )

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
                "Test_MitM": test_mitm,
                "Test_Benign": test_benign,
                "Clean_Features": len(data.feature_names),
                "PCA_Variance_Retained": round(data.pca_explained_variance, 4),
            }
        )

        # Collect Table III (exact match with Stage 3 audit & Table 4!)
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
                "FAISS_HNSW_Recall@3_TieAware": diag_s3["faiss_hnsw_recall_at_3_distance_tie_aware"],
                "RF_Accuracy": round(float(rf_row["Accuracy"]), 4),
                "RF_Precision": round(float(rf_row["Precision"]), 4),
                "RF_Recall": round(float(rf_row["Recall"]), 4),
                "RF_F1": round(float(rf_row["F1"]), 4),
                "RF_PR_AUC": round(float(rf_row["PR_AUC"]), 4),
                "RF_ROC_AUC": round(float(rf_row["ROC_AUC"]), 4),
                "GroupKFold_F1_Mean": round(cv_f1, 4),
                "GroupKFold_F1_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            }
        )

        if sys_name == "System B":
            latency_source = data.X_train_pca

        meta["raw_unstripped_df"] = None

    # TASK 4: Planted-shortcut controlled synthetic validation of the audit
    print(f"\n[Task 4] Running planted-shortcut synthetic audit validation ({synth_audit_flows} flows)...")
    audit_val_synth = run_planted_shortcut_synthetic_audit(
        val_eval_fn=fit_and_eval_with_val_threshold,
        n_flows=synth_audit_flows,
        attack_ratio=0.20,
        flows_per_burst=40,
        random_state=42,
    )

    # Save all CSV tables
    pd.DataFrame(table2_rows).to_csv(out_dir / "table2_datasets.csv", index=False)
    pd.DataFrame(table3_rows).to_csv(out_dir / "table3_retrieval_classification.csv", index=False)
    pd.concat(table4_frames, ignore_index=True).to_csv(
        out_dir / "table4_baselines_ablation.csv", index=False
    )
    pd.concat(leakage_audit_v3_frames, ignore_index=True).to_csv(
        out_dir / "table_leakage_audit_v3.csv", index=False
    )
    pd.concat(isolated_controls_frames, ignore_index=True).to_csv(
        out_dir / "isolated_controls.csv", index=False
    )
    if system_a_ablation_df is not None:
        system_a_ablation_df.to_csv(out_dir / "system_a_ablation_curve.csv", index=False)

    df_sweep_all = pd.concat(epsilon_sweep_frames, ignore_index=True)
    df_sweep_all.to_csv(out_dir / "epsilon_sweep.csv", index=False)

    df_sel_all = pd.concat(selective_pred_frames, ignore_index=True)
    df_sel_all.to_csv(out_dir / "retrieval_selective_prediction.csv", index=False)

    shap_combined = pd.concat(
        [
            shap_tables["System A"].head(10).assign(System="System A"),
            shap_tables["System B"].head(10).assign(System="System B"),
        ],
        ignore_index=True,
    )
    shap_combined.to_csv(out_dir / "table5_shap_top10.csv", index=False)

    # Save all JSON artifacts
    json_outputs = {
        "rf_hyperparameters.json": rf_hyperparams_log,
        "raw_columns_inventory.json": raw_columns_inventory,
        "retrieval_diagnostics.json": retrieval_diagnostics,
        "multiseed_splits.json": multiseed_summary,
        "time_split_diagnostics.json": time_split_diagnostics,
        "audit_validation_synthetic.json": audit_val_synth,
        "stateful_arp_results.json": stateful_arp_results,
        "bootstrap_v3.json": bootstrap_v3_summary,
        "triage_case_study.json": triage_cards,
    }
    for fname, payload in json_outputs.items():
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    hardware_report = collect_system_hardware()
    hardware_report["end_to_end_latency_ms"] = e2e_latency_summary
    with open(out_dir / "system_hardware.json", "w", encoding="utf-8") as f:
        json.dump(hardware_report, f, indent=2)

    # Stress-test latency benchmark & all 300-DPI Figures
    latency_df = benchmark_latency(latency_source, index_sizes=index_sizes, k=3)
    latency_df.to_csv(out_dir / "latency_benchmark.csv", index=False)

    plot_shap_comparison(
        shap_tables["System A"], shap_tables["System B"], out_dir / "fig2_shap_comparison.png"
    )
    plot_latency_scaling(latency_df, out_dir / "fig3_latency_scaling.png")
    plot_epsilon_sweep(df_sweep_all, out_dir / "fig_epsilon_sweep.png")
    plot_selective_prediction(df_sel_all, out_dir / "fig_selective_prediction.png")

    print(f"\n[DONE] All Sprint 1 (v3) tables, JSONs, and 300-DPI figures saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce MITM XAI Incident Triage Sprint 1 (v3) experiments.")
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run fast offline verification on synthetic data without downloading Kaggle datasets.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_pipeline(synthetic_test=args.synthetic_test, out_dir=args.out_dir)
