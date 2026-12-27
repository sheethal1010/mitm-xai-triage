"""Single-command Sprint 2 (v4) IEEE reproduction script supporting Systems A, B, C, D, and E."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Set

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
    load_system_c_ciciot2023,
    load_system_d_ton_iot,
)
from src.evaluate import (
    collect_system_hardware,
    fit_and_eval_with_val_threshold,
    group_kfold_ci,
    plot_cross_dataset_audit,
    plot_epsilon_sweep,
    plot_latency_scaling,
    plot_shap_comparison,
    run_baselines_and_ablation,
    run_epsilon_sweep,
    run_multiseed_and_temporal_splits,
    run_progressive_leakage_audit_v3,
    run_stage4_5seed_cluster_bootstrap_v4,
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
from src.lab_loader import (
    generate_synthetic_lab_system,
    load_system_e_lab,
    run_lab_cross_session_evaluation,
)
from src.preprocess import (
    clean_and_coerce_features,
    compute_epsilon_near_duplicate_groups,
    group_aware_split_and_transform,
)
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


def _parse_systems(systems_arg: str) -> List[str]:
    if not systems_arg or systems_arg.strip().lower() == "all":
        return ["A", "B", "C", "D", "E"]
    valid = {"A", "B", "C", "D", "E"}
    chosen = []
    for tok in systems_arg.upper().replace("SYSTEM", "").split(","):
        s = tok.strip()
        if s in valid and s not in chosen:
            chosen.append(s)
    if not chosen:
        raise ValueError(f"Invalid --systems '{systems_arg}'. Expected 'all' or comma-separated A,B,C,D,E.")
    return chosen


def _load_selected_datasets(
    selected: List[str],
    synthetic_test: bool,
    lab_dir: Path,
) -> List[Any]:
    datasets = []
    for code in selected:
        if synthetic_test:
            if code == "A":
                datasets.append(generate_synthetic_system("System A", n_samples=1400, random_state=42))
            elif code == "B":
                datasets.append(generate_synthetic_system("System B", n_samples=1600, random_state=43))
            elif code == "C":
                datasets.append(generate_synthetic_system("System C", n_samples=1400, random_state=44))
            elif code == "D":
                datasets.append(generate_synthetic_system("System D", n_samples=1400, random_state=45))
            elif code == "E":
                datasets.append(generate_synthetic_lab_system(n_per_session=350, random_state=46))
        else:
            if code == "A":
                datasets.append(load_system_a_edge_iiot(normal_per_file=1200, random_state=42))
            elif code == "B":
                datasets.append(load_system_b_cic_mitm(random_state=42))
            elif code == "C":
                try:
                    datasets.append(load_system_c_ciciot2023(max_mitm=25_000, max_benign=25_000, random_state=42))
                except Exception as exc:
                    print(f"[WARNING] System C (CICIoT2023) skipped due to download/load error: {exc}", flush=True)
            elif code == "D":
                try:
                    datasets.append(load_system_d_ton_iot(max_mitm=25_000, max_normal=25_000, random_state=42))
                except Exception as exc:
                    print(f"[WARNING] System D (ToN-IoT) skipped due to download/load error: {exc}", flush=True)
            elif code == "E":
                lab_loaded = load_system_e_lab(lab_dir=lab_dir, cooldown_sec=5.0)
                if lab_loaded is not None:
                    datasets.append(lab_loaded)
    return datasets


def _build_claims_ledger(
    df_audit_all: pd.DataFrame,
    stateful_all: Dict[str, Any],
    bootstrap_v4: Dict[str, Any],
    retrieval_diag: Dict[str, Any],
    hardware_report: Dict[str, Any],
    time_split_diag: Dict[str, Any],
    audit_val_synth: Dict[str, Any],
) -> Dict[str, Any]:
    """Auto-generate claims_ledger_v4.json mapping every headline metric to its exact file & key."""
    claims: Dict[str, Any] = {
        "schema_version": "v4_sprint2",
        "systems_evaluated": list(dict.fromkeys(df_audit_all["System"].tolist())) if len(df_audit_all) else [],
        "claims": {},
    }

    for sys_name in claims["systems_evaluated"]:
        sub = df_audit_all[df_audit_all["System"] == sys_name]
        s_claims: Dict[str, Any] = {}

        for stage_key, prefix in [
            ("stage1_naive", "Stage 1"),
            ("stage3_exact_group", "Stage 3"),
            ("stage4_eps_0_01", "Stage 4"),
            ("stage5_shortcut_ablated", "Stage 5"),
        ]:
            m = sub[sub["Stage"].str.startswith(prefix)]
            if len(m) > 0:
                row = m.iloc[0]
                s_claims[stage_key] = {
                    "source_file": "results/table_cross_dataset_audit_v4.csv",
                    "filter": {"System": sys_name, "Stage_prefix": prefix},
                    "RF_F1_ValTuned": float(row["RF_F1_ValTuned"]),
                    "RF_PR_AUC": float(row["RF_PR_AUC"]),
                    "PR_AUC_Lift_Over_Chance": float(row["PR_AUC_Lift_Over_Chance"]),
                    "Test_MitM_Pct": float(row["Test_MitM_Pct"]),
                }

        # Stateful L2 recovery metrics
        sf = stateful_all.get(sys_name, {})
        if sf:
            blk4 = sf.get("stage4_eps_0_01", {})
            s_claims["stateful_stage4_recovery"] = {
                "source_file": "results/stateful_cross_dataset_v4.json",
                "key_path": f"{sys_name}.stage4_eps_0_01",
                "stateful_available": bool(sf.get("stateful_available", False)),
                "stateless_val_f1": blk4.get("stateless_only", {}).get("rf_f1_val_tuned"),
                "stateless_pr_auc": blk4.get("stateless_only", {}).get("pr_auc"),
                "combined_val_f1": blk4.get("stateless_plus_stateful", {}).get("rf_f1_val_tuned"),
                "combined_pr_auc": blk4.get("stateless_plus_stateful", {}).get("pr_auc"),
                "arpwatch_rule_f1": blk4.get("arpwatch_rule_baseline", {}).get("rf_f1_default05"),
                "arpwatch_rule_pr_auc": blk4.get("arpwatch_rule_baseline", {}).get("pr_auc"),
            }
            if "cross_session_evaluation" in sf:
                prim = sf["cross_session_evaluation"].get("primary_cross_session_split", {})
                s_claims["cross_session_blind_test"] = {
                    "source_file": "results/stateful_cross_dataset_v4.json",
                    "key_path": f"{sys_name}.cross_session_evaluation.primary_cross_session_split",
                    "split_spec": prim.get("split_spec"),
                    "stateless_val_f1": prim.get("stateless_only", {}).get("rf_f1_val_tuned"),
                    "stateless_pr_auc": prim.get("stateless_only", {}).get("pr_auc"),
                    "combined_val_f1": prim.get("stateless_plus_stateful", {}).get("rf_f1_val_tuned"),
                    "combined_pr_auc": prim.get("stateless_plus_stateful", {}).get("pr_auc"),
                    "arpwatch_rule_f1": prim.get("arpwatch_rule_baseline", {}).get("rf_f1_default05"),
                }

        # Bootstrap v4 headline deltas
        b4 = bootstrap_v4.get(sys_name, {})
        if b4:
            pr_comp = b4.get("pr_auc_comparisons", {})
            f1_comp = b4.get("val_tuned_f1_comparisons", {})
            s_claims["bootstrap_v4_headline"] = {
                "source_file": "results/bootstrap_v4.json",
                "key_path": f"{sys_name}",
                "best_model_label": b4.get("best_model_label"),
                "n_bootstrap": b4.get("n_bootstrap"),
                "p_resolution_floor": b4.get("p_resolution_floor"),
                "combined_vs_stateless_pr_auc": pr_comp.get("Stateless + Stateful RF__vs__Stateless-Only RF"),
                "combined_vs_stateless_val_f1": f1_comp.get("Stateless + Stateful RF__vs__Stateless-Only RF"),
                "combined_vs_arpwatch_pr_auc": pr_comp.get("Stateless + Stateful RF__vs__Arpwatch/DAI Rule Baseline"),
                "combined_vs_arpwatch_val_f1": f1_comp.get("Stateless + Stateful RF__vs__Arpwatch/DAI Rule Baseline"),
            }

        # Retrieval fidelity
        rd = retrieval_diag.get(sys_name, {})
        if rd:
            d3 = rd.get("stage3_exact_fingerprint_split", {})
            d4 = rd.get("stage4_true_distance_eps_0_01_split", {})
            s_claims["retrieval_fidelity"] = {
                "source_file": "results/retrieval_diagnostics.json",
                "key_path": sys_name,
                "stage3_hnsw_recall_at_3_tie_aware": d3.get("faiss_hnsw_recall_at_3_distance_tie_aware"),
                "stage3_raw_vs_pca_jaccard": d3.get("raw_vs_pca_top3_jaccard_mean"),
                "stage4_mitm_p_at_1": d4.get("mitm_only_retrieval", {}).get("MitM_Precision@1"),
                "stage4_median_nn_dist_scaled": d4.get("nearest_train_to_test_dist_scaled", {}).get("median"),
            }

        # E2E latency
        e2e = hardware_report.get("end_to_end_latency_ms", {}).get(sys_name)
        if e2e:
            s_claims["end_to_end_latency"] = {
                "source_file": "results/system_hardware.json",
                "key_path": f"end_to_end_latency_ms.{sys_name}",
                "single_alert_total_ms": e2e["single_alert_batch_1"]["total_end_to_end_ms_mean"],
                "batch_per_alert_ms": e2e["batch_evaluation"]["total_end_to_end_ms_per_alert"],
            }

        claims["claims"][sys_name] = s_claims

    if time_split_diag:
        claims["claims"]["System_B_time_split_reconciliation"] = {
            "source_file": "results/time_split_diagnostics.json",
            "key_path": "time_ordered_70_30_split",
            "median_d": time_split_diag.get("time_ordered_70_30_split", {}).get("median_d"),
            "pct_test_within_0_01": time_split_diag.get("time_ordered_70_30_split", {}).get("pct_test_within_0_01"),
            "rf_f1_val_tuned": time_split_diag.get("time_ordered_70_30_split", {}).get("rf_f1_val_tuned"),
        }

    if audit_val_synth:
        reg = audit_val_synth.get("regimes", {})
        claims["claims"]["planted_shortcut_validation"] = {
            "source_file": "results/audit_validation_synthetic.json",
            "key_path": "regimes",
            "shortcut_only_stage4_pr_auc": reg.get("shortcut_only", {}).get("stage4_distance_eps_0_01", {}).get("pr_auc"),
            "genuine_signal_stage4_pr_auc": reg.get("genuine_signal_only", {}).get("stage4_distance_eps_0_01", {}).get("pr_auc"),
            "combined_stage4_pr_auc": reg.get("combined_shortcut_and_signal", {}).get("stage4_distance_eps_0_01", {}).get("pr_auc"),
        }

    return claims


def run_pipeline(
    synthetic_test: bool = False,
    out_dir: Path = Path("results"),
    systems_arg: str = "all",
    lab_dir: Path = Path("data/lab_sessions"),
) -> None:
    t_pipeline0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = _parse_systems(systems_arg)
    selected_set: Set[str] = set(selected)

    print(
        f"[MODE] Sprint 2 (v4) pipeline | synthetic={synthetic_test} | systems={','.join(selected)}",
        flush=True,
    )

    datasets = _load_selected_datasets(selected, synthetic_test=synthetic_test, lab_dir=lab_dir)
    if not datasets:
        raise RuntimeError("No datasets were loaded for the selected --systems.")

    if synthetic_test:
        index_sizes = (1000, 5000, 10000, 25000)
        n_bootstrap_v4 = 5000
        e2e_single_trials = 15
        e2e_batch_size = 200
        synth_audit_flows = 4000
    else:
        index_sizes = (1000, 5000, 10000, 25000, 50000, 75000, 100000)
        n_bootstrap_v4 = 5000
        e2e_single_trials = 40
        e2e_batch_size = 500
        synth_audit_flows = 10_000

    table2_rows = []
    table3_rows = []
    table4_frames = []
    cross_audit_frames = []
    isolated_controls_frames = []
    epsilon_sweep_frames = []
    selective_pred_frames = []

    shap_tables = {}
    triage_cards = []
    rf_hyperparams_log = {}
    raw_columns_inventory_v4 = {}
    retrieval_diagnostics = {}
    multiseed_summary = {}
    stateful_cross_v4 = {}
    bootstrap_v4_summary = {}
    e2e_latency_summary = {}
    time_split_diagnostics = {}
    system_a_ablation_df = None
    latency_source = None

    eps_grid = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)

    for X_df, y, meta in datasets:
        t_sys0 = time.perf_counter()
        sys_name = meta["system"]
        is_core_ab = sys_name in ("System A", "System B")
        print(f"\n{'='*68}\nProcessing {sys_name}: {meta['dataset']} ({len(X_df)} rows)\n{'='*68}", flush=True)

        raw_columns_inventory_v4[sys_name] = meta["raw_columns_inventory"]

        # Stage 3: Exact-fingerprint GroupShuffleSplit
        data = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=42, dedup_mode="exact"
        )
        if data.zero_overlap_warnings:
            print(f"  [WARNING] Zero-overlap features in {sys_name}: {data.zero_overlap_warnings}", flush=True)

        # Unified GroupKFold RF tuning ONCE per system
        print(f"  [1/7] Tuning unified GroupKFold Random Forest for {sys_name}...", flush=True)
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

        # True-distance epsilon clustering (single FAISS IndexFlatL2.range_search!)
        if is_core_ab:
            print(f"  [2/7] Running FAISS range_search epsilon sweep {eps_grid}...", flush=True)
            df_sweep, groups_by_eps = run_epsilon_sweep(
                X_df, y, sys_name, best_rf_template=best_rf, eps_values=eps_grid, random_state=42
            )
            epsilon_sweep_frames.append(df_sweep)
            eps_001_groups = groups_by_eps[0.01]
        else:
            print(f"  [2/7] Computing FAISS range_search eps=0.01 clusters for {sys_name}...", flush=True)
            df_clean_tmp, num_c, cat_c = clean_and_coerce_features(X_df)
            eps_001_groups = compute_epsilon_near_duplicate_groups(df_clean_tmp, num_c, cat_c, eps=0.01)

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

        # Retrieval diagnostics (pooled + MitM-only, Jaccard, tie-aware HNSW Recall@3)
        print(f"  [3/7] Computing tie-aware retrieval diagnostics...", flush=True)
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

        ret_metrics, _, _, _ = evaluate_retrieval(
            data.X_train_pca, data.y_train, data.X_test_pca, data.y_test, k_list=(1, 3, 5)
        )

        # Stratified TreeSHAP capped at n=500 rows
        shap_df, _, _ = compute_shap_for_rf(
            best_rf,
            data.X_test_raw,
            data.feature_names,
            max_shap_samples=250 if synthetic_test else 500,
            random_state=42,
            y_test=data.y_test,
        )
        shap_tables[sys_name] = shap_df

        cv_f1, ci_lo, ci_hi = group_kfold_ci(
            best_rf, data.X_train_raw, data.y_train, data.groups_train, n_splits=5
        )

        # Unified 5-stage progressive audit (ALL systems A..E) + isolated controls (A & B)
        print(f"  [4/7] Running 5-stage progressive leakage audit...", flush=True)
        df_audit_sys, df_iso = run_progressive_leakage_audit_v3(
            X_df, y, meta, data_stage3=data, data_stage4=data_stage4,
            best_rf_template=best_rf, random_state=42, run_isolated=is_core_ab,
        )
        cross_audit_frames.append(df_audit_sys)
        if len(df_iso) > 0:
            isolated_controls_frames.append(df_iso)

        if sys_name == "System A":
            print("  [4b/7] Running System A iterative top-TreeSHAP ablation curve...", flush=True)
            system_a_ablation_df = run_system_a_iterative_shap_ablation(
                data_stage4,
                best_rf_template=best_rf,
                max_steps=12 if synthetic_test else 25,
                max_shap_samples=200 if synthetic_test else 300,
                random_state=42,
            )

        # Table 4 baselines & ablation (fast Nystroem+LinearSVC)
        df_base, stump_info = run_baselines_and_ablation(data, best_rf, sys_name, random_state=42)
        table4_frames.append(df_base)

        if is_core_ab:
            ms_res = run_multiseed_and_temporal_splits(
                X_df, y, meta, best_rf_template=best_rf, seeds=(42, 101, 202, 303, 404)
            )
            ms_res["decision_stump_rule"] = stump_info
            multiseed_summary[sys_name] = ms_res

        if sys_name == "System B":
            print("  [4c/7] Computing System B time-ordered split distance reconciliation...", flush=True)
            time_split_diagnostics = run_time_split_reconciliation(
                X_df, y, meta, data_stage4=data_stage4, best_rf_template=best_rf, random_state=42
            )

        # Task 3/5: Stateful Layer-2 / Host-Behavior feature experiment + Arpwatch/DAI rule baseline
        print(f"  [5/7] Running stateful Layer-2 / host-behavior experiment...", flush=True)
        sf_res = run_stateful_layer2_experiment(
            X_df,
            y,
            meta,
            data_stage4=data_stage4,
            rf_template=best_rf,
            val_eval_fn=fit_and_eval_with_val_threshold,
            random_state=42,
        )

        # Track 1 System E: True Cross-Session Split (Train=S1+S2, Val=S3, Test=S4) + S_i -> S_j matrix
        if sys_name == "System E" and meta.get("session_ids") is not None:
            print("  [5b/7] Running System E true cross-session evaluation & S_i -> S_j matrix...", flush=True)
            cross_sess = run_lab_cross_session_evaluation(
                X_df, y, meta, rf_template=best_rf, random_state=42
            )
            sf_res["cross_session_evaluation"] = cross_sess
            prim = cross_sess.get("primary_cross_session_split", {})
            if prim:
                sl_p = prim["stateless_only"]
                cross_audit_frames.append(
                    pd.DataFrame(
                        [
                            {
                                "System": "System E",
                                "Stage": "Cross-Session Blind Test (Train=S1+S2, Val=S3, Test=S4)",
                                "Train_Rows": prim["train_rows"],
                                "Test_Rows": prim["test_rows"],
                                "Train_MitM_Pct": prim["train_mitm_pct"],
                                "Test_MitM_Count": int(round(prim["test_rows"] * prim["test_mitm_pct"])),
                                "Test_MitM_Pct": prim["test_mitm_pct"],
                                "Unique_Train_Groups": 2,
                                "Unique_Test_Groups": 1,
                                "Unique_Test_MitM_Groups": 1,
                                "RF_F1_Default05": sl_p["rf_f1_default05"],
                                "RF_F1_ValTuned": sl_p["rf_f1_val_tuned"],
                                "Val_Threshold": sl_p["val_threshold"],
                                "RF_PR_AUC": sl_p["pr_auc"],
                                "RF_ROC_AUC": sl_p["roc_auc"],
                                "PR_AUC_Lift_Over_Chance": sl_p["pr_auc_lift_over_chance"],
                                "Features": len(data.feature_names),
                                "Notes": prim.get("split_spec", ""),
                            }
                        ]
                    )
                )

        stateful_cross_v4[sys_name] = sf_res

        # Selective prediction on Stage 4 split
        print(f"  [6/7] Evaluating Stage 4 selective prediction...", flush=True)
        s4_eval = fit_and_eval_with_val_threshold(
            data_stage4.X_train_raw, data_stage4.y_train, data_stage4.groups_train,
            data_stage4.X_test_raw, data_stage4.y_test,
            rf_template=best_rf, is_group_split=True, random_state=42, return_probs=True,
        )
        selective_pred_frames.append(
            evaluate_selective_prediction(
                system_name=sys_name,
                rf_probs=s4_eval["_probs"],
                val_threshold=s4_eval["val_threshold"],
                y_test=data_stage4.y_test,
                X_train_pca=data_stage4.X_train_pca,
                y_train=data_stage4.y_train,
                X_test_pca=data_stage4.X_test_pca,
            )
        )

        # Task 4: Upgraded 5-seed Stage 4 Cluster Bootstrap (B=5000, BOTH PR-AUC & Val-Tuned F1!)
        print(f"  [7/7] Running v4 5-seed Stage 4 cluster bootstrap (B={n_bootstrap_v4}, PR-AUC + Val-F1)...", flush=True)
        bootstrap_v4_summary[sys_name] = run_stage4_5seed_cluster_bootstrap_v4(
            X_df,
            y,
            meta=meta,
            eps_groups=eps_001_groups,
            best_rf_template=best_rf,
            seeds=(42, 101, 202, 303, 404),
            n_bootstrap=n_bootstrap_v4,
        )

        # Honest end-to-end latency breakdown + Stage 4 SOC Triage Card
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
            y_test=data_stage4.y_test,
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

        if latency_source is None or sys_name == "System B":
            latency_source = data.X_train_pca

        meta["raw_unstripped_df"] = None
        print(f"  [DONE {sys_name}] Elapsed: {time.perf_counter() - t_sys0:.1f}s", flush=True)

    # Planted-shortcut controlled synthetic validation (run when A/B or all selected)
    audit_val_synth: Dict[str, Any] = {}
    if "A" in selected_set or "B" in selected_set:
        print(f"\n[Synthetic Audit] Running planted-shortcut validation ({synth_audit_flows} flows)...", flush=True)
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

    df_cross_audit = pd.concat(cross_audit_frames, ignore_index=True)
    df_cross_audit.to_csv(out_dir / "table_cross_dataset_audit_v4.csv", index=False)
    # Keep backward-compatible v3 filename for A/B rows
    df_cross_audit.to_csv(out_dir / "table_leakage_audit_v3.csv", index=False)

    if isolated_controls_frames:
        pd.concat(isolated_controls_frames, ignore_index=True).to_csv(
            out_dir / "isolated_controls.csv", index=False
        )
    if system_a_ablation_df is not None:
        system_a_ablation_df.to_csv(out_dir / "system_a_ablation_curve.csv", index=False)

    if epsilon_sweep_frames:
        df_sweep_all = pd.concat(epsilon_sweep_frames, ignore_index=True)
        df_sweep_all.to_csv(out_dir / "epsilon_sweep.csv", index=False)
        plot_epsilon_sweep(df_sweep_all, out_dir / "fig_epsilon_sweep.png")

    df_sel_all = pd.concat(selective_pred_frames, ignore_index=True)
    df_sel_all.to_csv(out_dir / "retrieval_selective_prediction.csv", index=False)
    plot_selective_prediction(df_sel_all, out_dir / "fig_selective_prediction.png")

    shap_frames = [
        df_s.head(10).assign(System=s_name) for s_name, df_s in shap_tables.items()
    ]
    pd.concat(shap_frames, ignore_index=True).to_csv(out_dir / "table5_shap_top10.csv", index=False)

    # Save 300-DPI cross-dataset Sprint 2 headline figure
    plot_cross_dataset_audit(
        df_cross_audit, stateful_cross_v4, out_dir / "fig_cross_dataset_audit.png"
    )

    hardware_report = collect_system_hardware()
    hardware_report["end_to_end_latency_ms"] = e2e_latency_summary
    hardware_report["total_pipeline_runtime_sec"] = round(time.perf_counter() - t_pipeline0, 2)

    claims_ledger_v4 = _build_claims_ledger(
        df_audit_all=df_cross_audit,
        stateful_all=stateful_cross_v4,
        bootstrap_v4=bootstrap_v4_summary,
        retrieval_diag=retrieval_diagnostics,
        hardware_report=hardware_report,
        time_split_diag=time_split_diagnostics,
        audit_val_synth=audit_val_synth,
    )

    json_outputs = {
        "rf_hyperparameters.json": rf_hyperparams_log,
        "raw_columns_inventory_v4.json": raw_columns_inventory_v4,
        "retrieval_diagnostics.json": retrieval_diagnostics,
        "multiseed_splits.json": multiseed_summary,
        "time_split_diagnostics.json": time_split_diagnostics,
        "audit_validation_synthetic.json": audit_val_synth,
        "stateful_cross_dataset_v4.json": stateful_cross_v4,
        "bootstrap_v4.json": bootstrap_v4_summary,
        "system_hardware.json": hardware_report,
        "triage_case_study.json": triage_cards,
        "claims_ledger_v4.json": claims_ledger_v4,
    }
    for fname, payload in json_outputs.items():
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if latency_source is not None:
        latency_df = benchmark_latency(latency_source, index_sizes=index_sizes, k=3)
        latency_df.to_csv(out_dir / "latency_benchmark.csv", index=False)
        plot_latency_scaling(latency_df, out_dir / "fig3_latency_scaling.png")

    if "System A" in shap_tables and "System B" in shap_tables:
        plot_shap_comparison(
            shap_tables["System A"], shap_tables["System B"], out_dir / "fig2_shap_comparison.png"
        )

    total_sec = time.perf_counter() - t_pipeline0
    print(
        f"\n[DONE] Sprint 2 (v4) finished in {total_sec:.1f}s ({total_sec/60.0:.2f} min). "
        f"Outputs saved to: {out_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reproduce MITM XAI Incident Triage Sprint 2 (v4) experiments across Systems A-E."
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run fast offline verification on synthetic data without downloading Kaggle datasets.",
    )
    parser.add_argument(
        "--systems",
        type=str,
        default="all",
        help="Comma-separated systems to run: e.g., 'all', 'A,B', 'C,D,E' (default: all).",
    )
    parser.add_argument(
        "--lab-dir",
        type=Path,
        default=Path("data/lab_sessions"),
        help="Directory containing VMware 4-session lab CSVs and truth JSONs for System E.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_pipeline(
        synthetic_test=args.synthetic_test,
        out_dir=args.out_dir,
        systems_arg=args.systems,
        lab_dir=args.lab_dir,
    )
