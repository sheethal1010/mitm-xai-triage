"""Single-command v5 IEEE reproduction script supporting Systems A, B, C, D, and E (6-session lab)."""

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

import numpy as np
import pandas as pd

from src.data_loader import (
    generate_synthetic_system,
    load_system_a_edge_iiot,
    load_system_b_cic_mitm,
    load_system_c_ciciot2023,
    load_system_d_ton_iot,
)
from src.evaluate import (
    _internal_val_split,
    collect_system_hardware,
    fit_and_eval_with_val_threshold,
    group_kfold_ci,
    plot_cross_dataset_audit,
    plot_epsilon_sweep,
    plot_latency_scaling,
    plot_shap_comparison,
    run_baselines_and_ablation,
    run_epsilon_sweep,
    run_iterative_shap_ablation,
    run_multiseed_and_temporal_splits,
    run_progressive_leakage_audit_v5,
    run_stage4_5seed_cluster_bootstrap_v5,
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
    run_lab_cross_session_evaluation_v5,
    run_system_e_sensitivity_and_ablations,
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
    compute_causal_stateful_features_stream,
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
                lab_loaded = load_system_e_lab(
                    lab_dir=lab_dir, window_sec=60.0, buffer_sec=60.0, tail_pad_sec=180.0, label_mode="window"
                )
                if lab_loaded is not None:
                    datasets.append(lab_loaded)
    return datasets


def _build_claims_ledger_v5(
    df_audit_all: pd.DataFrame,
    stateful_all: Dict[str, Any],
    bootstrap_v5: Dict[str, Any],
    retrieval_diag: Dict[str, Any],
    hardware_report: Dict[str, Any],
    time_split_diag: Dict[str, Any],
    audit_val_synth: Dict[str, Any],
    sys_e_sensitivity: Dict[str, Any],
) -> Dict[str, Any]:
    """Auto-generate claims_ledger_v5.json mapping every headline metric to its exact file & key."""
    claims: Dict[str, Any] = {
        "schema_version": "v5_ieee",
        "systems_evaluated": list(dict.fromkeys(df_audit_all["System"].tolist())) if len(df_audit_all) else [],
        "claims": {},
    }

    for sys_name in claims["systems_evaluated"]:
        sub = df_audit_all[df_audit_all["System"] == sys_name]
        s_claims: Dict[str, Any] = {}

        for stage_key, prefix in [
            ("stage1_naive", "Stage 1:"),
            ("stage2_stripped", "Stage 2:"),
            ("stage3_exact_group", "Stage 3:"),
            ("stage3b_size_matched", "Stage 3b:"),
            ("stage4_eps_0_01", "Stage 4:"),
            ("stage5_shortcut_ablated", "Stage 5:"),
        ]:
            m = sub[sub["Stage"].str.startswith(prefix)]
            if len(m) > 0:
                row = m.iloc[0]
                s_claims[stage_key] = {
                    "source_file": "results/table_cross_dataset_audit_v5.csv",
                    "filter": {"System": sys_name, "Stage_prefix": prefix},
                    "n_train": int(row["n_train"]),
                    "n_test": int(row["n_test"]),
                    "pi_test": float(row["pi_test"]),
                    "pr_auc": float(row["pr_auc"]),
                    "raw_lift": float(row["raw_lift"]),
                    "normalized_lift": float(row["normalized_lift"]),
                    "mcc": float(row["mcc"]),
                    "f1_val_tuned": float(row["f1_val_tuned"]),
                    "f1_trivial_all_pos": float(row["f1_trivial_all_pos"]),
                }

        sf = stateful_all.get(sys_name, {})
        if sf:
            blk4 = sf.get("stage4_eps_0_01", {})
            s_claims["stateful_stage4_recovery"] = {
                "source_file": "results/stateful_cross_dataset_v5.json",
                "key_path": f"{sys_name}.stage4_eps_0_01",
                "stateful_available": bool(sf.get("stateful_available", False)),
                "provenance_category": sf.get("stateful_provenance", {}).get("category"),
                "stateless_pr_auc": blk4.get("stateless_only", {}).get("pr_auc"),
                "stateless_norm_lift": blk4.get("stateless_only", {}).get("normalized_lift"),
                "stateless_mcc": blk4.get("stateless_only", {}).get("mcc"),
                "stateful_pr_auc": blk4.get("stateful_only", {}).get("pr_auc"),
                "stateful_norm_lift": blk4.get("stateful_only", {}).get("normalized_lift"),
                "combined_pr_auc": blk4.get("stateless_plus_stateful", {}).get("pr_auc"),
                "combined_norm_lift": blk4.get("stateless_plus_stateful", {}).get("normalized_lift"),
                "combined_mcc": blk4.get("stateless_plus_stateful", {}).get("mcc"),
                "real_arpwatch_pr_auc": blk4.get("real_arpwatch_baseline", {}).get("pr_auc"),
                "real_arpwatch_norm_lift": blk4.get("real_arpwatch_baseline", {}).get("normalized_lift"),
                "real_arpwatch_mcc": blk4.get("real_arpwatch_baseline", {}).get("mcc"),
            }
            if "cross_session_evaluation" in sf:
                blind = sf["cross_session_evaluation"].get("blind_cross_tool_tests", {})
                for bk in ("blind_S4_dsniff_rotated_mac", "blind_S5_ettercap_benign_churn", "blind_S6_scapy_low_slow_benign_churn"):
                    if bk in blind:
                        bobj = blind[bk]
                        s_claims[bk] = {
                            "source_file": "results/stateful_cross_dataset_v5.json",
                            "key_path": f"{sys_name}.cross_session_evaluation.blind_cross_tool_tests.{bk}",
                            "pi_test": bobj.get("pi_test"),
                            "stateless_pr_auc": bobj.get("stateless_only", {}).get("pr_auc"),
                            "stateless_mcc": bobj.get("stateless_only", {}).get("mcc"),
                            "stateful_pr_auc": bobj.get("stateful_only", {}).get("pr_auc"),
                            "combined_pr_auc": bobj.get("combined_rf", {}).get("pr_auc"),
                            "combined_norm_lift": bobj.get("combined_rf", {}).get("normalized_lift"),
                            "combined_mcc": bobj.get("combined_rf", {}).get("mcc"),
                            "combined_garp_churn_fpr": bobj.get("combined_rf", {}).get("benign_garp_churn_fpr"),
                            "real_arpwatch_pr_auc": bobj.get("real_arpwatch", {}).get("pr_auc"),
                            "real_arpwatch_mcc": bobj.get("real_arpwatch", {}).get("mcc"),
                            "real_arpwatch_garp_churn_fpr": bobj.get("real_arpwatch", {}).get("benign_garp_churn_fpr"),
                        }

        b5 = bootstrap_v5.get(sys_name, {})
        if b5:
            pr_comp = b5.get("pr_auc_comparisons", {})
            mcc_comp = b5.get("mcc_comparisons", {})
            f1_comp = b5.get("val_tuned_f1_comparisons", {})
            s_claims["bootstrap_v5_headline"] = {
                "source_file": "results/bootstrap_v5.json",
                "key_path": f"{sys_name}",
                "best_model_label": b5.get("best_model_label"),
                "n_bootstrap": b5.get("n_bootstrap"),
                "combined_vs_stateless_pr_auc": pr_comp.get("Combined RF__vs__Stateless-Only RF"),
                "combined_vs_arpwatch_pr_auc": pr_comp.get("Combined RF__vs__Real Arpwatch"),
                "combined_vs_stateless_mcc": mcc_comp.get("Combined RF__vs__Stateless-Only RF"),
                "combined_vs_arpwatch_val_f1": f1_comp.get("Combined RF__vs__Real Arpwatch"),
            }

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
            "pr_auc": time_split_diag.get("time_ordered_70_30_split", {}).get("pr_auc"),
            "normalized_lift": time_split_diag.get("time_ordered_70_30_split", {}).get("normalized_lift"),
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

    if sys_e_sensitivity:
        claims["claims"]["System_E_sensitivity_v5"] = {
            "source_file": "results/system_e_sensitivity_v5.json",
            "n_window_configs": len(sys_e_sensitivity.get("window_buffer_sweep", [])),
            "n_feature_ablation_rows": len(sys_e_sensitivity.get("per_feature_ablation", [])),
            "has_packet_vs_window_comparison": bool(sys_e_sensitivity.get("packet_vs_window_labels_S5_S6")),
        }

    return claims


def run_pipeline(
    synthetic_test: bool = False,
    fast_mode: bool = False,
    out_dir: Path = Path("results"),
    systems_arg: str = "all",
    lab_dir: Path = Path("data/lab_sessions"),
) -> None:
    t_pipeline0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = _parse_systems(systems_arg)
    selected_set: Set[str] = set(selected)
    mode_tag = "synthetic" if synthetic_test else ("fast" if fast_mode else "full_deep")

    print(
        f"[MODE] v5 IEEE pipeline | mode={mode_tag} | synthetic={synthetic_test} | fast={fast_mode} | systems={','.join(selected)}",
        flush=True,
    )

    datasets = _load_selected_datasets(selected, synthetic_test=synthetic_test, lab_dir=lab_dir)
    if not datasets:
        raise RuntimeError("No datasets were loaded for the selected --systems.")

    if synthetic_test:
        index_sizes = (1000, 5000, 10000, 25000)
        n_bootstrap_v5 = 2000 if fast_mode else 5000
        e2e_single_trials = 15
        e2e_batch_size = 200
        synth_audit_flows = 4000
        seeds_eval = (42, 101, 202) if fast_mode else (42, 101, 202, 303, 404)
        shap_table_n = 200
        shap_triage_n = 150
        ablation_steps = 12
        ablation_shap_n = 100
    elif fast_mode:
        index_sizes = (1000, 5000, 10000, 25000, 50000)
        n_bootstrap_v5 = 2000
        e2e_single_trials = 25
        e2e_batch_size = 300
        synth_audit_flows = 5000
        seeds_eval = (42, 101, 202)
        shap_table_n = 200
        shap_triage_n = 200
        ablation_steps = 15
        ablation_shap_n = 100
    else:
        index_sizes = (1000, 5000, 10000, 25000, 50000, 75000, 100000)
        n_bootstrap_v5 = 5000
        e2e_single_trials = 40
        e2e_batch_size = 500
        synth_audit_flows = 10_000
        seeds_eval = (42, 101, 202, 303, 404)
        shap_table_n = 500
        shap_triage_n = 400
        ablation_steps = 20
        ablation_shap_n = 150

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
    raw_columns_inventory_v5 = {}
    retrieval_diagnostics = {}
    multiseed_summary = {}
    stateful_cross_v5 = {}
    bootstrap_v5_summary = {}
    e2e_latency_summary = {}
    time_split_diagnostics = {}
    system_a_ablation_df = None
    system_c_ablation_df = None
    sys_e_window_df = None
    sys_e_feat_df = None
    sys_e_sensitivity_json: Dict[str, Any] = {}
    latency_source = None

    eps_grid = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
    seeds_5 = seeds_eval

    for X_df, y, meta in datasets:
        t_sys0 = time.perf_counter()
        sys_name = meta["system"]
        is_core_ab = sys_name in ("System A", "System B")
        print(f"\n{'='*68}\nProcessing {sys_name}: {meta['dataset']} ({len(X_df)} rows)\n{'='*68}", flush=True)

        raw_columns_inventory_v5[sys_name] = {
            **meta["raw_columns_inventory"],
            "stateful_provenance": meta.get("stateful_provenance", {}),
        }

        # Precompute CAUSAL streaming stateful features ONCE on full time-ordered stream BEFORE splitting!
        if "precomputed_stateful_df" in meta and "precomputed_stateful_info" in meta:
            precomputed_sf = (meta["precomputed_stateful_df"], meta["precomputed_stateful_info"])
        else:
            t_sf_pre = time.perf_counter()
            sf_full_df, sf_full_info = compute_causal_stateful_features_stream(
                meta["raw_unstripped_df"],
                meta.get("timestamps"),
                window_sec=60.0,
                session_ids=meta.get("session_ids"),
            )
            precomputed_sf = (sf_full_df, sf_full_info)
            print(
                f"  [0/7] Precomputed causal streaming stateful features ({len(sf_full_info['features'])} cols) "
                f"on full stream in {time.perf_counter() - t_sf_pre:.2f}s.",
                flush=True,
            )

        # Stage 3: Exact-fingerprint STRATIFIED GroupSplit
        data = group_aware_split_and_transform(
            X_df, y, test_size=0.30, n_pca=16, random_state=42, dedup_mode="exact", stratified=True
        )
        if data.zero_overlap_warnings:
            print(f"  [WARNING] Zero-overlap features in {sys_name}: {data.zero_overlap_warnings}", flush=True)

        # Unified GroupKFold RF tuning ONCE per system
        print(f"  [1/7] Tuning unified GroupKFold Random Forest for {sys_name} (mode={mode_tag})...", flush=True)
        best_rf, cv_best_f1 = tune_rf_with_groupkfold(
            data.X_train_raw, data.y_train, data.groups_train, random_state=42, fast_mode=fast_mode
        )
        train_mitm = int((data.y_train == 1).sum())
        train_benign = int((data.y_train == 0).sum())
        test_mitm = int((data.y_test == 1).sum())
        test_benign = int((data.y_test == 0).sum())
        rf_hyperparams_log[sys_name] = {
            "selected_hyperparameters": extract_rf_hyperparameters(best_rf),
            "groupkfold_gridsearch_best_f1": round(cv_best_f1, 4),
            "stage3_split_class_counts": {
                "n_train": int(len(data.y_train)),
                "train_mitm": train_mitm,
                "train_benign": train_benign,
                "pi_train": round(float(data.y_train.mean()), 4),
                "n_test": int(len(data.y_test)),
                "test_mitm": test_mitm,
                "test_benign": test_benign,
                "pi_test": round(float(data.y_test.mean()), 4),
                "majority_class_predicted_by_dummy": "MitM (1)" if train_mitm > train_benign else "Normal (0)",
            },
        }

        # Stratified epsilon sweep (Systems A, B, and E) or single eps=0.01 cluster computation
        if sys_name in ("System A", "System B", "System E"):
            print(f"  [2/7] Running {len(seeds_5)}-seed stratified FAISS epsilon sweep {eps_grid}...", flush=True)
            df_sweep, groups_by_eps = run_epsilon_sweep(
                X_df, y, sys_name, best_rf_template=best_rf, eps_values=eps_grid, seeds=seeds_5
            )
            epsilon_sweep_frames.append(df_sweep)
            eps_001_groups = groups_by_eps[0.01]
        else:
            print(f"  [2/7] Computing FAISS range_search eps=0.01 clusters for {sys_name}...", flush=True)
            df_clean_tmp, num_c, cat_c = clean_and_coerce_features(X_df)
            eps_001_groups = compute_epsilon_near_duplicate_groups(df_clean_tmp, num_c, cat_c, eps=0.01)

        # Stage 4: Stratified True-Distance eps=0.01 split (with fixed_n_train cap matched to Stage 3/4)
        fixed_n_tr_cap = min(int(round(len(y) * 0.70)), int(len(data.train_idx)))
        data_stage4 = group_aware_split_and_transform(
            X_df,
            y,
            test_size=0.30,
            n_pca=16,
            random_state=42,
            dedup_mode="epsilon",
            eps=0.01,
            precomputed_groups=eps_001_groups,
            stratified=True,
            max_train_rows=fixed_n_tr_cap,
        )

        # Retrieval diagnostics
        print("  [3/7] Computing tie-aware retrieval diagnostics...", flush=True)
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

        shap_df, _, _ = compute_shap_for_rf(
            best_rf,
            data.X_test_raw,
            data.feature_names,
            max_shap_samples=shap_table_n,
            random_state=42,
            y_test=data.y_test,
        )
        shap_tables[sys_name] = shap_df

        cv_f1, ci_lo, ci_hi = group_kfold_ci(
            best_rf, data.X_train_raw, data.y_train, data.groups_train, n_splits=5
        )

        # Unified v5 5-stage progressive audit (fixed n_train, stratified group splits, Stage 3b size-matched)
        print("  [4/7] Running v5 fixed-n_train stratified 5-stage progressive leakage audit...", flush=True)
        df_audit_sys, df_iso = run_progressive_leakage_audit_v5(
            X_df, y, meta, data_stage3=data, data_stage4=data_stage4,
            best_rf_template=best_rf, random_state=42, run_isolated=is_core_ab,
        )
        cross_audit_frames.append(df_audit_sys)
        if len(df_iso) > 0:
            isolated_controls_frames.append(df_iso)

        # Iterative top-TreeSHAP ablation on System A (Edge-IIoTset) AND System C (CICIoT2023)
        if sys_name == "System A":
            print(f"  [4b/7] Running System A iterative top-TreeSHAP ablation curve (steps={ablation_steps})...", flush=True)
            system_a_ablation_df = run_iterative_shap_ablation(
                data_stage4, "System A", best_rf_template=best_rf,
                max_steps=ablation_steps,
                max_shap_samples=ablation_shap_n,
                random_state=42,
            )
        elif sys_name == "System C":
            print(f"  [4b/7] Running System C (CICIoT2023) iterative top-TreeSHAP ablation curve (steps={ablation_steps})...", flush=True)
            system_c_ablation_df = run_iterative_shap_ablation(
                data_stage4, "System C", best_rf_template=best_rf,
                max_steps=ablation_steps,
                max_shap_samples=ablation_shap_n,
                random_state=42,
            )

        # Table 4 baselines & ablation
        df_base, stump_info = run_baselines_and_ablation(
            data, best_rf, sys_name, random_state=42, fast_mode=fast_mode
        )
        table4_frames.append(df_base)

        if is_core_ab:
            ms_res = run_multiseed_and_temporal_splits(
                X_df, y, meta, best_rf_template=best_rf, seeds=seeds_5
            )
            ms_res["decision_stump_rule"] = stump_info
            multiseed_summary[sys_name] = ms_res

        if sys_name == "System B":
            print("  [4c/7] Computing System B time-ordered split distance reconciliation...", flush=True)
            time_split_diagnostics = run_time_split_reconciliation(
                X_df, y, meta, data_stage4=data_stage4, best_rf_template=best_rf, random_state=42
            )

        # Causal Streaming Stateful Experiment + Real Learned Binding-Table Arpwatch
        print("  [5/7] Running v5 causal stateful experiment + Real Learned Arpwatch...", flush=True)
        sf_res = run_stateful_layer2_experiment(
            X_df,
            y,
            meta,
            data_stage4=data_stage4,
            rf_template=best_rf,
            val_eval_fn=fit_and_eval_with_val_threshold,
            val_split_fn=_internal_val_split,
            random_state=42,
            precomputed_sf_full=precomputed_sf,
        )

        # System E: Blind Cross-Tool Tests (S5 Ettercap, S6 Low-Slow, S4 dsniff) + 6x6 Matrix + Sensitivity/Ablation
        if sys_name == "System E" and meta.get("session_ids") is not None:
            print("  [5b/7] Running System E blind cross-tool tests (S4/S5/S6 + B=5000 block bootstrap) & 6x6 matrix...", flush=True)
            cross_sess = run_lab_cross_session_evaluation_v5(
                X_df, y, meta, rf_template=best_rf, n_bootstrap=n_bootstrap_v5, random_state=42
            )
            sf_res["cross_session_evaluation"] = cross_sess

            # Append Blind Cross-Tool Stateless rows into table_cross_dataset_audit_v5.csv
            blind_tests = cross_sess.get("blind_cross_tool_tests", {})
            for bkey, stage_title in [
                ("blind_S5_ettercap_benign_churn", "Cross-Tool Blind Test: S1-S3 -> Val S4 -> Test S5 (Ettercap)"),
                ("blind_S6_scapy_low_slow_benign_churn", "Cross-Tool Blind Test: S1-S3 -> Val S4 -> Test S6 (Low-Slow)"),
            ]:
                if bkey in blind_tests:
                    bobj = blind_tests[bkey]
                    sl_b = bobj["stateless_only"]
                    cross_audit_frames.append(
                        pd.DataFrame(
                            [
                                {
                                    "System": "System E",
                                    "Stage": stage_title,
                                    "n_train": bobj["n_train"],
                                    "n_test": bobj["n_test"],
                                    "pi_train": bobj["pi_train"],
                                    "pi_test": bobj["pi_test"],
                                    "Test_MitM_Count": int(round(bobj["n_test"] * bobj["pi_test"])),
                                    "n_exact_groups": int(data.n_unique_groups),
                                    "n_eps_clusters": int(data_stage4.n_unique_groups),
                                    "Unique_Train_Groups": 3,
                                    "Unique_Test_Groups": 1,
                                    "Unique_Test_MitM_Groups": 1,
                                    "RF_F1_Default05": sl_b["f1_val_tuned"],
                                    "f1_val_tuned": sl_b["f1_val_tuned"],
                                    "f1_trivial_all_pos": sl_b["f1_trivial_all_pos"],
                                    "Val_Threshold": sl_b["val_threshold"],
                                    "pr_auc": sl_b["pr_auc"],
                                    "raw_lift": sl_b["raw_lift"],
                                    "normalized_lift": sl_b["normalized_lift"],
                                    "mcc": sl_b["mcc"],
                                    "RF_ROC_AUC": sl_b["roc_auc"],
                                    "Features": len(data.feature_names),
                                    "Notes": bobj.get("split_spec", ""),
                                }
                            ]
                        )
                    )

            if not synthetic_test and lab_dir.exists():
                print("  [5c/7] Running System E window/buffer sweep, 9-feature ablation, & packet-vs-window comparison...", flush=True)
                sys_e_window_df, sys_e_feat_df, sys_e_sensitivity_json = run_system_e_sensitivity_and_ablations(
                    lab_dir=lab_dir, rf_template=best_rf, random_state=42
                )

        stateful_cross_v5[sys_name] = sf_res

        # Selective prediction on Stage 4 split
        print("  [6/7] Evaluating Stage 4 selective prediction...", flush=True)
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

        # v5 Stage 4 Stratified Cluster Bootstrap (PR-AUC + MCC + Val-F1, Causal Stateful + Real Arpwatch)
        print(f"  [7/7] Running v5 {len(seeds_5)}-seed Stage 4 cluster bootstrap (B={n_bootstrap_v5}, PR-AUC + MCC + Val-F1)...", flush=True)
        bootstrap_v5_summary[sys_name] = run_stage4_5seed_cluster_bootstrap_v5(
            X_df,
            y,
            meta=meta,
            eps_groups=eps_001_groups,
            best_rf_template=best_rf,
            seeds=seeds_5,
            n_bootstrap=n_bootstrap_v5,
            precomputed_sf_full=precomputed_sf,
            fast_mode=fast_mode,
        )

        # End-to-end latency breakdown + Stage 4 SOC Triage Card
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
            max_shap_samples=shap_triage_n,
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
                split_description="Stage 4: Stratified True-Distance epsilon-clustered split (eps=0.01)",
            )
        )

        table2_rows.append(
            {
                "System": sys_name,
                "Dataset": meta["dataset"],
                "Network_Type": meta["network_type"],
                "Attack_Types": meta["attack_types"],
                "Stateful_Provenance": meta.get("stateful_provenance", {}).get("category", "unknown"),
                "Total_Rows": meta["raw_total_rows"],
                "n_exact_groups": data.n_unique_groups,
                "n_eps_clusters": data_stage4.n_unique_groups,
                "n_train": len(data.y_train),
                "n_test": len(data.y_test),
                "pi_train": round(float(data.y_train.mean()), 4),
                "pi_test": round(float(data.y_test.mean()), 4),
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
                "RF_MCC": round(float(rf_row["MCC"]), 4),
                "RF_PR_AUC": round(float(rf_row["PR_AUC"]), 4),
                "RF_Normalized_Lift": round(float(rf_row["Normalized_Lift"]), 4),
                "RF_ROC_AUC": round(float(rf_row["ROC_AUC"]), 4),
                "GroupKFold_F1_Mean": round(cv_f1, 4),
                "GroupKFold_F1_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            }
        )

        if latency_source is None or sys_name == "System B":
            latency_source = data.X_train_pca

        meta["raw_unstripped_df"] = None
        meta["precomputed_stateful_df"] = None
        print(f"  [DONE {sys_name}] Elapsed: {time.perf_counter() - t_sys0:.1f}s", flush=True)

    # Planted-shortcut controlled synthetic validation (run when A/B selected)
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
    pd.concat(table4_frames, ignore_index=True).to_csv(out_dir / "table4_baselines_ablation.csv", index=False)

    df_cross_audit = pd.concat(cross_audit_frames, ignore_index=True)
    df_cross_audit.to_csv(out_dir / "table_cross_dataset_audit_v5.csv", index=False)

    if isolated_controls_frames:
        pd.concat(isolated_controls_frames, ignore_index=True).to_csv(
            out_dir / "isolated_controls.csv", index=False
        )
    if system_a_ablation_df is not None:
        system_a_ablation_df.to_csv(out_dir / "system_a_ablation_curve.csv", index=False)
    if system_c_ablation_df is not None:
        system_c_ablation_df.to_csv(out_dir / "system_c_ablation_curve.csv", index=False)
    if sys_e_window_df is not None and len(sys_e_window_df) > 0:
        sys_e_window_df.to_csv(out_dir / "system_e_window_sweep.csv", index=False)
    if sys_e_feat_df is not None and len(sys_e_feat_df) > 0:
        sys_e_feat_df.to_csv(out_dir / "system_e_feature_ablation.csv", index=False)

    if epsilon_sweep_frames:
        df_sweep_all = pd.concat(epsilon_sweep_frames, ignore_index=True)
        df_sweep_all.to_csv(out_dir / "epsilon_sweep.csv", index=False)
        plot_epsilon_sweep(df_sweep_all, out_dir / "fig_epsilon_sweep.png")

    df_sel_all = pd.concat(selective_pred_frames, ignore_index=True)
    df_sel_all.to_csv(out_dir / "retrieval_selective_prediction.csv", index=False)
    plot_selective_prediction(df_sel_all, out_dir / "fig_selective_prediction.png")

    shap_frames = [df_s.head(10).assign(System=s_name) for s_name, df_s in shap_tables.items()]
    pd.concat(shap_frames, ignore_index=True).to_csv(out_dir / "table5_shap_top10.csv", index=False)

    plot_cross_dataset_audit(df_cross_audit, stateful_cross_v5, out_dir / "fig_cross_dataset_audit.png")

    hardware_report = collect_system_hardware()
    hardware_report["run_mode"] = mode_tag
    hardware_report["end_to_end_latency_ms"] = e2e_latency_summary
    hardware_report["total_pipeline_runtime_sec"] = round(time.perf_counter() - t_pipeline0, 2)

    claims_ledger_v5 = _build_claims_ledger_v5(
        df_audit_all=df_cross_audit,
        stateful_all=stateful_cross_v5,
        bootstrap_v5=bootstrap_v5_summary,
        retrieval_diag=retrieval_diagnostics,
        hardware_report=hardware_report,
        time_split_diag=time_split_diagnostics,
        audit_val_synth=audit_val_synth,
        sys_e_sensitivity=sys_e_sensitivity_json,
    )
    claims_ledger_v5["run_mode"] = mode_tag

    json_outputs = {
        "rf_hyperparameters.json": rf_hyperparams_log,
        "raw_columns_inventory_v5.json": raw_columns_inventory_v5,
        "retrieval_diagnostics.json": retrieval_diagnostics,
        "multiseed_splits.json": multiseed_summary,
        "time_split_diagnostics.json": time_split_diagnostics,
        "audit_validation_synthetic.json": audit_val_synth,
        "stateful_cross_dataset_v5.json": stateful_cross_v5,
        "bootstrap_v5.json": bootstrap_v5_summary,
        "system_e_sensitivity_v5.json": sys_e_sensitivity_json,
        "system_hardware.json": hardware_report,
        "triage_case_study.json": triage_cards,
        "claims_ledger_v5.json": claims_ledger_v5,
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
        f"\n[DONE] v5 pipeline finished in {total_sec:.1f}s ({total_sec/60.0:.2f} min). "
        f"Outputs saved to: {out_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reproduce MITM XAI Incident Triage v5 IEEE experiments across Systems A-E."
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run fast offline verification on synthetic data without downloading Kaggle datasets.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quick ~15-20 min 5-system reproduction mode (bounded RF depth, HistGradientBoosting, 3-seed sweep/bootstrap B=2000, 15-step SHAP ablation). Default without --fast runs the full deep IEEE archival benchmark.",
    )
    parser.add_argument(
        "--systems",
        type=str,
        default="all",
        help="Comma-separated systems to run: e.g., 'all', 'A,B', 'C,D,E', 'E' (default: all).",
    )
    parser.add_argument(
        "--lab-dir",
        type=Path,
        default=Path("data/lab_sessions"),
        help="Directory containing VMware 6-session lab CSVs and truth JSONs for System E.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_pipeline(
        synthetic_test=args.synthetic_test,
        fast_mode=args.fast,
        out_dir=args.out_dir,
        systems_arg=args.systems,
        lab_dir=args.lab_dir,
    )
