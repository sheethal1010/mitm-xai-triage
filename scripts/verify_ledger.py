"""Audit all v6 result JSON/CSVs for internal consistency (zero duplicate/mismatched numbers) and print summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _close(a: Any, b: Any, tol: float = 5e-4) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return True
        return abs(fa - fb) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def verify_results(results_dir: Path) -> int:
    errors: List[str] = []
    warnings: List[str] = []

    audit_csv = results_dir / "table_cross_dataset_audit_v6.csv"
    t3_csv = results_dir / "table3_retrieval_classification.csv"
    t4_csv = results_dir / "table4_baselines_ablation.csv"
    sf_json = results_dir / "stateful_cross_dataset_v6.json"
    boot_json = results_dir / "bootstrap_v6.json"
    tp_json = results_dir / "time_purged_prequential_v6.json"
    rule_json = results_dir / "rule_ablation_v6.json"
    s7_json = results_dir / "session7_regime_ttd_v6.json"
    ledger_json = results_dir / "claims_ledger_v6.json"
    sweep_csv = results_dir / "epsilon_sweep.csv"

    required_files = [audit_csv, t3_csv, t4_csv, sf_json, boot_json, tp_json, rule_json, s7_json, ledger_json]
    for p in required_files:
        if not p.exists():
            errors.append(f"Missing required v6 result file: {p}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1

    df_audit = pd.read_csv(audit_csv)
    df_t3 = pd.read_csv(t3_csv)
    df_t4 = pd.read_csv(t4_csv)
    with open(sf_json, "r", encoding="utf-8") as f:
        stateful = json.load(f)
    with open(boot_json, "r", encoding="utf-8") as f:
        bootstrap = json.load(f)
    with open(tp_json, "r", encoding="utf-8") as f:
        time_purged = json.load(f)
    with open(rule_json, "r", encoding="utf-8") as f:
        rule_ablation = json.load(f)
    with open(s7_json, "r", encoding="utf-8") as f:
        s7_ttd = json.load(f)
    with open(ledger_json, "r", encoding="utf-8") as f:
        ledger = json.load(f)

    # 1. Duplicate check on (System, Stage)
    dups = df_audit.duplicated(subset=["System", "Stage"], keep=False)
    if dups.any():
        errors.append(
            f"Duplicate (System, Stage) rows in {audit_csv.name}: "
            f"{df_audit.loc[dups, ['System', 'Stage']].to_dict('records')}"
        )

    # 2. Mathematical identity & clustering_feature_set checks on table_cross_dataset_audit_v6.csv
    required_cols = [
        "clustering_feature_set", "n_train", "n_test", "pi_train", "pi_test",
        "n_exact_groups", "n_eps_clusters", "pr_auc", "raw_lift", "normalized_lift",
        "mcc", "f1_val_tuned", "f1_trivial_all_pos",
    ]
    missing_cols = [c for c in required_cols if c not in df_audit.columns]
    if missing_cols:
        errors.append(f"Missing required v6 columns in {audit_csv.name}: {missing_cols}")
    else:
        for idx, r in df_audit.iterrows():
            pi = float(r["pi_test"])
            ap = float(r["pr_auc"])
            rl = float(r["raw_lift"])
            nl = float(r["normalized_lift"])
            f1_triv = float(r["f1_trivial_all_pos"])
            mcc = float(r["mcc"])
            exp_rl = ap - pi
            exp_nl = exp_rl / max(1.0 - pi, 1e-12)
            exp_f1t = (2.0 * pi / (1.0 + pi)) if pi > 0 else 0.0
            if not _close(rl, exp_rl, tol=6e-4):
                errors.append(f"Row {idx} ({r['System']} | {r['Stage']}): raw_lift={rl} != pr_auc-pi={exp_rl:.4f}")
            if not _close(nl, exp_nl, tol=1e-3):
                errors.append(f"Row {idx} ({r['System']} | {r['Stage']}): normalized_lift={nl} != {exp_nl:.4f}")
            if not _close(f1_triv, exp_f1t, tol=6e-4):
                errors.append(f"Row {idx} ({r['System']} | {r['Stage']}): f1_trivial_all_pos={f1_triv} != {exp_f1t:.4f}")
            if not (-1.0001 <= mcc <= 1.0001):
                errors.append(f"Row {idx} ({r['System']} | {r['Stage']}): MCC out of range ({mcc})")

    # 3. Cross-check Stage 3 in audit CSV == Table 3 == Table 4 Dual-Branch RF
    for _, r3 in df_t3.iterrows():
        sys_name = r3["System"]
        m_s3 = df_audit[(df_audit["System"] == sys_name) & (df_audit["Stage"].str.startswith("Stage 3:"))]
        m_t4 = df_t4[(df_t4["System"] == sys_name) & (df_t4["Method"].str.contains("Dual-Branch RF"))]
        if len(m_s3) != 1:
            errors.append(f"{sys_name}: expected 1 Stage 3 row in audit CSV, found {len(m_s3)}")
        else:
            r_s3 = m_s3.iloc[0]
            if not _close(r_s3["RF_F1_Default05"], r3["RF_F1"], tol=5e-4):
                errors.append(f"{sys_name}: Stage 3 RF_F1_Default05 != Table 3 RF_F1")
            if not _close(r_s3["pr_auc"], r3["RF_PR_AUC"], tol=5e-4):
                errors.append(f"{sys_name}: Stage 3 pr_auc != Table 3 RF_PR_AUC")
        if len(m_t4) != 1:
            errors.append(f"{sys_name}: expected 1 Dual-Branch RF row in Table 4, found {len(m_t4)}")
        else:
            r_t4 = m_t4.iloc[0]
            if not _close(r_t4["F1"], r3["RF_F1"], tol=5e-4):
                errors.append(f"{sys_name}: Table 4 F1 != Table 3 RF_F1")
            if not _close(r_t4["PR_AUC"], r3["RF_PR_AUC"], tol=5e-4):
                errors.append(f"{sys_name}: Table 4 PR_AUC != Table 3 RF_PR_AUC")

    # 4. Cross-check Stage 4 audit == stateful_cross_dataset_v6.json + check honest rule naming
    for sys_name, sf_obj in stateful.items():
        if sf_obj.get("clustering_feature_set") != "stateless_standardized_features":
            errors.append(f"{sys_name}: missing clustering_feature_set='stateless_standardized_features' in stateful JSON")
        m_s4 = df_audit[(df_audit["System"] == sys_name) & (df_audit["Stage"].str.startswith("Stage 4:"))]
        blk4 = sf_obj.get("stage4_eps_0_01", {})
        sl4 = blk4.get("stateless_only", {})
        if len(m_s4) == 1 and sl4:
            r_s4 = m_s4.iloc[0]
            for k in ("pr_auc", "normalized_lift", "mcc", "f1_val_tuned"):
                if not _close(r_s4[k], sl4.get(k), tol=5e-4):
                    errors.append(f"{sys_name}: Stage 4 audit {k}={r_s4[k]} != stateful_v6 {k}={sl4.get(k)}")
        prule = blk4.get("primary_rule_name")
        if sys_name == "System A" and prule != "NA_No_MAC":
            errors.append(f"System A primary_rule_name must be 'NA_No_MAC', got '{prule}'")
        if sys_name == "System D" and prule != "Host_Fanout_Rule":
            errors.append(f"System D primary_rule_name must be 'Host_Fanout_Rule', got '{prule}'")

        # Check System E Split_A/Split_B separation & block_sec == 60.0 & Holm family logging
        if sys_name == "System E" and "cross_session_evaluation" in sf_obj:
            ce = sf_obj["cross_session_evaluation"]
            if "Split_A" not in ce or "Split_B" not in ce:
                errors.append("System E missing separated Split_A / Split_B protocols")
            for sp_name in ("Split_A", "Split_B"):
                for bk, bobj in ce.get(sp_name, {}).items():
                    if isinstance(bobj, dict) and "block_bootstrap_60s_B5000" in bobj:
                        bb = bobj["block_bootstrap_60s_B5000"]
                        if float(bb.get("block_sec", 0.0)) < 60.0:
                            errors.append(f"System E {bk}: block_sec={bb.get('block_sec')} < 60.0")
                        if bb.get("holm_family_size") != len(bb.get("holm_family_members", [])):
                            errors.append(f"System E {bk}: holm_family_size mismatch")

    # 5. Cross-check claims_ledger_v6.json against source CSVs/JSONs
    for sys_name in ledger.get("systems_evaluated", []):
        sc = ledger["claims"].get(sys_name, {})
        for stage_key, prefix in [
            ("stage1_naive", "Stage 1:"),
            ("stage3_exact_group", "Stage 3:"),
            ("stage3b_size_matched", "Stage 3b:"),
            ("stage4_eps_0_01", "Stage 4:"),
            ("stage5_shortcut_ablated", "Stage 5:"),
        ]:
            if stage_key in sc:
                m = df_audit[(df_audit["System"] == sys_name) & (df_audit["Stage"].str.startswith(prefix))]
                if len(m) != 1:
                    errors.append(f"Ledger {sys_name}.{stage_key} missing in audit CSV")
                else:
                    row = m.iloc[0]
                    for k in ("pr_auc", "normalized_lift", "mcc", "f1_val_tuned"):
                        if not _close(sc[stage_key][k], row[k], tol=5e-4):
                            errors.append(
                                f"Ledger mismatch {sys_name}.{stage_key}.{k}: ledger={sc[stage_key][k]} vs csv={row[k]}"
                            )

    # 6. Check bootstrap_v6.json CI, Holm family, & p_holm >= p_raw invariants
    for sys_name, bobj in bootstrap.items():
        if bobj.get("holm_family_size") != len(bobj.get("holm_family_members", [])):
            errors.append(f"Bootstrap {sys_name}: holm_family_size != len(holm_family_members)")
        if bobj.get("clustering_feature_set") != "stateless_standardized_features":
            errors.append(f"Bootstrap {sys_name}: missing clustering_feature_set")
        for comp_block in ("pr_auc_comparisons", "mcc_comparisons", "val_tuned_f1_comparisons"):
            for pair_k, c in bobj.get(comp_block, {}).items():
                lo, hi = c["delta_95ci"]
                if lo > hi + 1e-9:
                    errors.append(f"Bootstrap CI inverted in {sys_name}.{comp_block}.{pair_k}: [{lo}, {hi}]")
                if c["p_holm"] + 1e-6 < c["p_raw"]:
                    errors.append(
                        f"Bootstrap Holm p < raw p in {sys_name}.{comp_block}.{pair_k}: {c['p_holm']} < {c['p_raw']}"
                    )

    # 7. Check time_purged_prequential_v6.json invariants (embargo >= 60s, block_sec >= 60s)
    for sys_name, tp in time_purged.items():
        if float(tp.get("embargo_sec", 0.0)) < 60.0:
            errors.append(f"Time-purged {sys_name}: embargo_sec < 60.0")
        ch = tp.get("chronological_70_30_embargo", {})
        if "block_bootstrap_60s" in ch and float(ch["block_bootstrap_60s"].get("block_sec", 0.0)) < 60.0:
            errors.append(f"Time-purged {sys_name}: block_sec < 60.0")

    # 8. Optional CSV checks
    if sweep_csv.exists():
        df_sw = pd.read_csv(sweep_csv)
        if df_sw.duplicated(subset=["System", "eps"]).any():
            errors.append("Duplicate (System, eps) rows in epsilon_sweep.csv")
    for opt_name in ("system_e_window_sweep.csv", "system_a_ablation_curve.csv", "system_c_ablation_curve.csv"):
        p_opt = results_dir / opt_name
        if p_opt.exists():
            df_o = pd.read_csv(p_opt)
            for idx, r in df_o.iterrows():
                if "pr_auc" in r and "pi_test" in r and "raw_lift" in r:
                    if not _close(r["raw_lift"], float(r["pr_auc"]) - float(r["pi_test"]), tol=6e-4):
                        errors.append(f"{opt_name} row {idx}: raw_lift mismatch")

    # =========================================================================
    # PRINT CONSOLIDATED v6 AUDIT SUMMARY
    # =========================================================================
    print("=" * 96)
    print(f"MITM-XAI-TRIAGE v6 LEDGER AUDIT SUMMARY ({results_dir})")
    print("=" * 96)
    cols_show = ["System", "Stage", "n_train", "n_test", "pi_test", "pr_auc", "normalized_lift", "mcc", "f1_val_tuned", "f1_trivial_all_pos"]
    avail_show = [c for c in cols_show if c in df_audit.columns]
    print("\n--- 1. Fixed-N Stratified Audit Table (table_cross_dataset_audit_v6.csv) ---")
    print(df_audit[avail_show].to_string(index=False))

    print("\n--- 2. Stage 4 Causal Stateful Recovery (Stateful-Only & Combined RF vs. Honest Rule Baselines) ---")
    for sys_name, sf_obj in stateful.items():
        blk4 = sf_obj.get("stage4_eps_0_01", {})
        prov = sf_obj.get("stateful_provenance", {}).get("category", "?")
        sl = blk4.get("stateless_only", {})
        sf = blk4.get("stateful_only", {})
        cb = blk4.get("stateless_plus_stateful", {})
        rn = blk4.get("primary_rule_name", "?")
        rl = blk4.get("primary_rule_baseline", {})
        prox = sf_obj.get("stateful_space_nn_proximity_stage4", {})
        print(
            f"  {sys_name} [{prov} | sf_NN<=0.01: {prox.get('pct_test_within_0_01')}%]: "
            f"Stateless AP={sl.get('pr_auc')} (MCC={sl.get('mcc')}) | "
            f"Stateful-Only AP={sf.get('pr_auc')} (MCC={sf.get('mcc')}) | "
            f"Combined AP={cb.get('pr_auc')} (MCC={cb.get('mcc')}) | "
            f"{rn} AP={rl.get('pr_auc')} (MCC={rl.get('mcc')})"
        )

    if time_purged:
        print("\n--- 3. Time-Purged Chronological & 3-Fold Prequential Embargo (>=60s) ---")
        for sys_name, tp in time_purged.items():
            ch = tp.get("chronological_70_30_embargo", {})
            prox_tp = ch.get("stateful_space_nn_proximity", {})
            pr_sum = tp.get("expanding_window_3fold_prequential", {}).get("summary", {})
            print(
                f"  {sys_name} Chrono 70/30 (purged={ch.get('n_purged_embargo')}, sf_NN<=0.01={prox_tp.get('pct_test_within_0_01')}%): "
                f"Stateless AP={ch.get('stateless_only', {}).get('pr_auc')} | "
                f"Stateful-Only AP={ch.get('stateful_only', {}).get('pr_auc')} | "
                f"Combined AP={ch.get('combined_rf', {}).get('pr_auc')} | "
                f"3-Fold Valid={pr_sum.get('n_valid_folds')}/{pr_sum.get('n_total_folds')}"
            )

    if "System E" in stateful and "cross_session_evaluation" in stateful["System E"]:
        ce = stateful["System E"]["cross_session_evaluation"]
        print("\n--- 4. System E Separated Blind Protocols (Split_A & Split_B, 60s Block Bootstrap) ---")
        for sp_name in ("Split_A", "Split_B"):
            for bk, bobj in ce.get(sp_name, {}).items():
                if not isinstance(bobj, dict) or "stateless_only" not in bobj:
                    continue
                av = bobj.get("arpwatch_variants", {})
                ab = av.get("Arpwatch_BindingOnly", {})
                af = av.get("Arpwatch_Full", {})
                sf_m = bobj["stateful_only"]
                cb_m = bobj["combined_rf"]
                print(
                    f"  [{sp_name}] {bk} (pi={bobj['pi_test']}): "
                    f"Stateless AP={bobj['stateless_only']['pr_auc']} | "
                    f"Stateful-Only AP={sf_m['pr_auc']} (MCC={sf_m['mcc']}, churnFP={sf_m.get('benign_churn_fp_packets')}/{sf_m.get('benign_churn_total_packets')} pkts, {sf_m.get('benign_churn_fp_windows')}/{sf_m.get('benign_churn_total_windows')} wins) | "
                    f"Combined AP={cb_m['pr_auc']} (MCC={cb_m['mcc']}, churnFP={cb_m.get('benign_churn_fp_packets')}/{cb_m.get('benign_churn_total_packets')}) | "
                    f"ArpBindOnly AP={ab.get('pr_auc')} (churnFP={ab.get('benign_churn_fp_packets')}/{ab.get('benign_churn_total_packets')}) | "
                    f"ArpFull AP={af.get('pr_auc')} (churnFP={af.get('benign_churn_fp_packets')}/{af.get('benign_churn_total_packets')})"
                )

    if s7_ttd and "per_attack_regime_and_ttd" in s7_ttd:
        print("\n--- 5. Session 7 Per-Regime Metrics & Time-to-Detect (TTD sec) ---")
        for reg_name, reg_obj in s7_ttd["per_attack_regime_and_ttd"].items():
            parts = []
            for mname, mm in reg_obj["models"].items():
                ttd = mm["time_to_detect"]["ttd_sec"]
                parts.append(f"{mname}: AP={mm['pr_auc']}, MCC={mm['mcc']}, TTD={ttd}s")
            print(f"  {reg_name}: " + " | ".join(parts))

    print("\n" + "=" * 96)
    if warnings:
        for w in warnings:
            print(f"[WARN] {w}")
    if errors:
        print(f"[FAILED] Found {len(errors)} ledger consistency error(s):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("[PASS] Zero duplicate/mismatched numbers across all v6 CSVs, JSONs, and claims_ledger_v6.json!")
    print("=" * 96)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify internal consistency of v6 result artifacts.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    sys.exit(verify_results(args.results_dir))


if __name__ == "__main__":
    main()
