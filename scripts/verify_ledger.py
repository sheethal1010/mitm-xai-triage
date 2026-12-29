"""Audit all v5 result JSON/CSVs for internal consistency (zero duplicate/mismatched numbers) and print summary."""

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

    audit_csv = results_dir / "table_cross_dataset_audit_v5.csv"
    t3_csv = results_dir / "table3_retrieval_classification.csv"
    t4_csv = results_dir / "table4_baselines_ablation.csv"
    sf_json = results_dir / "stateful_cross_dataset_v5.json"
    boot_json = results_dir / "bootstrap_v5.json"
    ledger_json = results_dir / "claims_ledger_v5.json"
    sweep_csv = results_dir / "epsilon_sweep.csv"

    required_files = [audit_csv, t3_csv, t4_csv, sf_json, boot_json, ledger_json]
    for p in required_files:
        if not p.exists():
            errors.append(f"Missing required result file: {p}")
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
    with open(ledger_json, "r", encoding="utf-8") as f:
        ledger = json.load(f)

    # 1. Duplicate check on (System, Stage)
    dups = df_audit.duplicated(subset=["System", "Stage"], keep=False)
    if dups.any():
        errors.append(
            f"Duplicate (System, Stage) rows in {audit_csv.name}: "
            f"{df_audit.loc[dups, ['System', 'Stage']].to_dict('records')}"
        )

    # 2. Mathematical identity checks on every row of table_cross_dataset_audit_v5.csv
    required_cols = [
        "n_train", "n_test", "pi_train", "pi_test", "n_exact_groups", "n_eps_clusters",
        "pr_auc", "raw_lift", "normalized_lift", "mcc", "f1_val_tuned", "f1_trivial_all_pos",
    ]
    missing_cols = [c for c in required_cols if c not in df_audit.columns]
    if missing_cols:
        errors.append(f"Missing required v5 columns in {audit_csv.name}: {missing_cols}")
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
                errors.append(
                    f"{sys_name}: Stage 3 RF_F1_Default05 ({r_s3['RF_F1_Default05']}) != Table 3 RF_F1 ({r3['RF_F1']})"
                )
            if not _close(r_s3["pr_auc"], r3["RF_PR_AUC"], tol=5e-4):
                errors.append(
                    f"{sys_name}: Stage 3 pr_auc ({r_s3['pr_auc']}) != Table 3 RF_PR_AUC ({r3['RF_PR_AUC']})"
                )
        if len(m_t4) != 1:
            errors.append(f"{sys_name}: expected 1 Dual-Branch RF row in Table 4, found {len(m_t4)}")
        else:
            r_t4 = m_t4.iloc[0]
            if not _close(r_t4["F1"], r3["RF_F1"], tol=5e-4):
                errors.append(f"{sys_name}: Table 4 F1 ({r_t4['F1']}) != Table 3 RF_F1 ({r3['RF_F1']})")
            if not _close(r_t4["PR_AUC"], r3["RF_PR_AUC"], tol=5e-4):
                errors.append(f"{sys_name}: Table 4 PR_AUC ({r_t4['PR_AUC']}) != Table 3 RF_PR_AUC ({r3['RF_PR_AUC']})")

    # 4. Cross-check Stage 4 in audit CSV == stateful_cross_dataset_v5.json (stateless_only)
    for sys_name, sf_obj in stateful.items():
        m_s4 = df_audit[(df_audit["System"] == sys_name) & (df_audit["Stage"].str.startswith("Stage 4:"))]
        sl4 = sf_obj.get("stage4_eps_0_01", {}).get("stateless_only", {})
        if len(m_s4) == 1 and sl4:
            r_s4 = m_s4.iloc[0]
            for k in ("pr_auc", "normalized_lift", "mcc", "f1_val_tuned"):
                if not _close(r_s4[k], sl4.get(k), tol=5e-4):
                    errors.append(
                        f"{sys_name}: Stage 4 audit {k}={r_s4[k]} != stateful_v5 stateless_only {k}={sl4.get(k)}"
                    )

    # 5. Cross-check claims_ledger_v5.json against source files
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

    # 6. Check bootstrap_v5.json CI & Holm invariants
    for sys_name, bobj in bootstrap.items():
        for comp_block in ("pr_auc_comparisons", "mcc_comparisons", "val_tuned_f1_comparisons"):
            for pair_k, c in bobj.get(comp_block, {}).items():
                lo, hi = c["delta_95ci"]
                if lo > hi + 1e-9:
                    errors.append(f"Bootstrap CI inverted in {sys_name}.{comp_block}.{pair_k}: [{lo}, {hi}]")
                if c["p_holm"] + 1e-6 < c["p_raw"]:
                    errors.append(
                        f"Bootstrap Holm p < raw p in {sys_name}.{comp_block}.{pair_k}: {c['p_holm']} < {c['p_raw']}"
                    )

    # 7. Check optional CSVs (epsilon_sweep, system_e_window_sweep, system_a/c ablation)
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

    # Print consolidated summary
    print("=" * 88)
    print(f"MITM-XAI-TRIAGE v5 LEDGER AUDIT SUMMARY ({results_dir})")
    print("=" * 88)
    cols_show = ["System", "Stage", "n_train", "n_test", "pi_test", "pr_auc", "normalized_lift", "mcc", "f1_val_tuned", "f1_trivial_all_pos"]
    avail_show = [c for c in cols_show if c in df_audit.columns]
    print("\n--- 1. Fixed-N Stratified Audit Table (table_cross_dataset_audit_v5.csv) ---")
    print(df_audit[avail_show].to_string(index=False))

    print("\n--- 2. Stage 4 Causal Stateful Recovery vs. Real Learned Arpwatch ---")
    for sys_name, sf_obj in stateful.items():
        blk4 = sf_obj.get("stage4_eps_0_01", {})
        prov = sf_obj.get("stateful_provenance", {}).get("category", "?")
        sl = blk4.get("stateless_only", {})
        sf = blk4.get("stateful_only", {})
        cb = blk4.get("stateless_plus_stateful", {})
        rl = blk4.get("real_arpwatch_baseline", {})
        print(
            f"  {sys_name} [{prov}]: "
            f"Stateless AP={sl.get('pr_auc')} (NL={sl.get('normalized_lift')}, MCC={sl.get('mcc')}) | "
            f"Stateful AP={sf.get('pr_auc')} | "
            f"Combined AP={cb.get('pr_auc')} (NL={cb.get('normalized_lift')}, MCC={cb.get('mcc')}) | "
            f"RealArpwatch AP={rl.get('pr_auc')} (MCC={rl.get('mcc')})"
        )
        if "cross_session_evaluation" in sf_obj:
            print("    -> System E Blind Cross-Tool Tests & Benign GARP Churn FPR:")
            for bk, bobj in sf_obj["cross_session_evaluation"].get("blind_cross_tool_tests", {}).items():
                print(
                    f"       {bk} (pi={bobj['pi_test']}): "
                    f"Stateless AP={bobj['stateless_only']['pr_auc']} (FPR_churn={bobj['stateless_only'].get('benign_garp_churn_fpr')}) | "
                    f"Stateful AP={bobj['stateful_only']['pr_auc']} (FPR_churn={bobj['stateful_only'].get('benign_garp_churn_fpr')}) | "
                    f"Combined AP={bobj['combined_rf']['pr_auc']} (MCC={bobj['combined_rf']['mcc']}, FPR_churn={bobj['combined_rf'].get('benign_garp_churn_fpr')}) | "
                    f"RealArpwatch AP={bobj['real_arpwatch']['pr_auc']} (MCC={bobj['real_arpwatch']['mcc']}, FPR_churn={bobj['real_arpwatch'].get('benign_garp_churn_fpr')})"
                )
            od = sf_obj["cross_session_evaluation"].get("off_diagonal_summary", {})
            if od:
                n_pairs = sf_obj["cross_session_evaluation"].get("n_off_diagonal_pairs")
                print(
                    f"    -> 6x6 Matrix ({n_pairs} off-diagonal pairs): "
                    f"Stateless AP={od['stateless_pr_auc']['mean']}+/-{od['stateless_pr_auc']['std']} | "
                    f"Combined AP={od['combined_pr_auc']['mean']}+/-{od['combined_pr_auc']['std']} | "
                    f"RealArpwatch AP={od['arpwatch_pr_auc']['mean']}+/-{od['arpwatch_pr_auc']['std']}"
                )

    print("\n" + "=" * 88)
    if warnings:
        for w in warnings:
            print(f"[WARN] {w}")
    if errors:
        print(f"[FAILED] Found {len(errors)} ledger consistency error(s):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("[PASS] Zero duplicate/mismatched numbers across all v5 CSVs, JSONs, and claims_ledger_v5.json!")
    print("=" * 88)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify internal consistency of v5 result artifacts.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    sys.exit(verify_results(args.results_dir))


if __name__ == "__main__":
    main()

