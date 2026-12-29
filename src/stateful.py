"""Task 4 (planted-shortcut synthetic audit validation) & Task 5 (leak-free stateful Layer-2 features)."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data_loader import get_shortcut_spec
from .preprocess import (
    PreparedData,
    drop_shortcut_columns_from_prepared,
    group_aware_split_and_transform,
    random_split_and_transform,
)
from .retrieval import evaluate_retrieval


def _safe_str_col(df: pd.DataFrame, col: str) -> List[str]:
    return [
        s if s not in ("", "nan", "none", "0", "0.0") else ""
        for s in df[col].fillna("").astype(str).str.strip().str.lower().tolist()
    ]


def _pick_col(df: pd.DataFrame, candidates: Tuple[str, ...]) -> Optional[str]:
    low_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    return None


def compute_stateful_features_within_split(
    raw_split_df: pd.DataFrame,
    timestamps_split: Optional[np.ndarray],
    window_ms: float = 60_000.0,
    window_rows: int = 200,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute rolling-window Layer-2 & host-behavior features STRICTLY within a single split.

    Sorted chronologically by `timestamps_split` (if available) or capture order; only trailing
    (past + current) events inside THIS split are visible at each flow (zero lookahead, zero
    cross-split state). All raw identifiers are dropped afterward—only numeric stateful statistics
    are returned, aligned to `raw_split_df`'s original row order.
    """
    n = len(raw_split_df)
    if n == 0:
        return pd.DataFrame(index=raw_split_df.index), {"features": [], "has_mac_ip": False, "has_arp": False}

    # Determine chronological order strictly within this split
    use_time = timestamps_split is not None and len(timestamps_split) == n
    if use_time:
        ts_clean = np.asarray(timestamps_split, dtype=np.float64)
        # Detect if timestamps are in seconds rather than milliseconds
        span = float(np.nanmax(ts_clean) - np.nanmin(ts_clean))
        eff_window = window_ms if span > 1e5 else (window_ms / 1000.0)
        order = np.argsort(ts_clean, kind="mergesort")
    else:
        ts_clean = np.arange(n, dtype=np.float64)
        eff_window = float(window_rows)
        order = np.arange(n, dtype=int)

    df_ord = raw_split_df.iloc[order].reset_index(drop=True)
    ts_ord = ts_clean[order]

    src_ip_col = _pick_col(df_ord, ("src_ip", "ip.src_host", "arp.src.proto_ipv4"))
    dst_ip_col = _pick_col(df_ord, ("dst_ip", "ip.dst_host", "arp.dst.proto_ipv4"))
    src_mac_col = _pick_col(df_ord, ("src_mac",))
    arp_op_col = _pick_col(df_ord, ("arp.opcode",))
    arp_grat_col = _pick_col(df_ord, ("arp.isgratuitous",))
    arp_src_ip_col = _pick_col(df_ord, ("arp.src.proto_ipv4",))
    arp_dst_ip_col = _pick_col(df_ord, ("arp.dst.proto_ipv4",))

    has_mac_ip = (src_ip_col is not None) and (src_mac_col is not None)
    has_arp = arp_op_col is not None
    has_ip = src_ip_col is not None

    src_ips = _safe_str_col(df_ord, src_ip_col) if src_ip_col else [""] * n
    dst_ips = _safe_str_col(df_ord, dst_ip_col) if dst_ip_col else [""] * n
    src_macs = _safe_str_col(df_ord, src_mac_col) if src_mac_col else [""] * n

    arp_ops = (
        pd.to_numeric(df_ord[arp_op_col], errors="coerce").fillna(0.0).values
        if arp_op_col
        else np.zeros(n, dtype=np.float64)
    )
    if arp_grat_col:
        arp_grat_flags = (
            df_ord[arp_grat_col]
            .fillna(False)
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "1.0", "yes"})
            .values
        )
    else:
        arp_grat_flags = np.zeros(n, dtype=bool)
    arp_src_ips = _safe_str_col(df_ord, arp_src_ip_col) if arp_src_ip_col else [""] * n
    arp_dst_ips = _safe_str_col(df_ord, arp_dst_ip_col) if arp_dst_ip_col else [""] * n

    feat_arrays: Dict[str, np.ndarray] = {}
    if has_mac_ip:
        feat_arrays["sf_unique_macs_per_src_ip"] = np.zeros(n, dtype=np.float32)
        feat_arrays["sf_mac_ip_binding_churn"] = np.zeros(n, dtype=np.float32)
        feat_arrays["sf_unique_ips_per_src_mac"] = np.zeros(n, dtype=np.float32)
    if has_arp:
        feat_arrays["sf_arp_reply_ratio_win"] = np.zeros(n, dtype=np.float32)
        feat_arrays["sf_gratuitous_arp_rate_win"] = np.zeros(n, dtype=np.float32)
        feat_arrays["sf_arp_packet_burst_win"] = np.zeros(n, dtype=np.float32)
    if has_ip:
        feat_arrays["sf_host_flow_burst_win"] = np.zeros(n, dtype=np.float32)
        feat_arrays["sf_host_unique_dst_fanout_win"] = np.zeros(n, dtype=np.float32)
        feat_arrays["sf_dst_unique_src_fanin_win"] = np.zeros(n, dtype=np.float32)

    # Trailing rolling-window state containers (O(N) amortized)
    ip_mac_win: Dict[str, deque] = defaultdict(deque)
    ip_mac_counts: Dict[str, Counter] = defaultdict(Counter)
    ip_churn_win: Dict[str, deque] = defaultdict(deque)
    ip_last_mac: Dict[str, str] = {}

    mac_ip_win: Dict[str, deque] = defaultdict(deque)
    mac_ip_counts: Dict[str, Counter] = defaultdict(Counter)

    host_flow_win: Dict[str, deque] = defaultdict(deque)
    host_dst_counts: Dict[str, Counter] = defaultdict(Counter)

    dst_src_win: Dict[str, deque] = defaultdict(deque)
    dst_src_counts: Dict[str, Counter] = defaultdict(Counter)

    arp_host_win: Dict[str, deque] = defaultdict(deque)
    arp_host_replies: Dict[str, int] = defaultdict(int)
    arp_host_reqs: Dict[str, int] = defaultdict(int)
    arp_host_grat: Dict[str, int] = defaultdict(int)

    for i in range(n):
        now_t = float(ts_ord[i])
        cutoff = now_t - eff_window
        sip = src_ips[i]
        dip = dst_ips[i]
        smac = src_macs[i]

        # 1. Layer-2 MAC <-> IP binding rolling window
        if has_mac_ip:
            if sip and smac:
                dq = ip_mac_win[sip]
                cnt = ip_mac_counts[sip]
                while dq and (dq[0][0] < cutoff or len(dq) >= window_rows):
                    _, old_m = dq.popleft()
                    cnt[old_m] -= 1
                    if cnt[old_m] <= 0:
                        del cnt[old_m]
                dq.append((now_t, smac))
                cnt[smac] += 1

                # Binding change / churn detection
                prev_m = ip_last_mac.get(sip)
                changed = 1 if (prev_m is not None and prev_m != smac) else 0
                ip_last_mac[sip] = smac
                cdq = ip_churn_win[sip]
                while cdq and (cdq[0][0] < cutoff or len(cdq) >= window_rows):
                    cdq.popleft()
                if changed:
                    cdq.append((now_t, 1))

                # Reverse mapping: unique IPs claimed by same MAC
                mdq = mac_ip_win[smac]
                mcnt = mac_ip_counts[smac]
                while mdq and (mdq[0][0] < cutoff or len(mdq) >= window_rows):
                    _, old_ip = mdq.popleft()
                    mcnt[old_ip] -= 1
                    if mcnt[old_ip] <= 0:
                        del mcnt[old_ip]
                mdq.append((now_t, sip))
                mcnt[sip] += 1

                feat_arrays["sf_unique_macs_per_src_ip"][i] = float(len(cnt))
                feat_arrays["sf_mac_ip_binding_churn"][i] = float(len(cdq))
                feat_arrays["sf_unique_ips_per_src_mac"][i] = float(len(mcnt))

        # 2. ARP request/reply asymmetry & gratuitous ARP rate
        if has_arp:
            host_key = sip or arp_src_ips[i] or "__global__"
            op = int(round(arp_ops[i]))
            is_req = 1 if op == 1 else 0
            is_rep = 1 if op == 2 else 0
            is_grat = (
                1
                if (
                    bool(arp_grat_flags[i])
                    or (arp_src_ips[i] and arp_src_ips[i] == arp_dst_ips[i])
                    or (is_rep and not arp_dst_ips[i])
                )
                else 0
            )
            adq = arp_host_win[host_key]
            while adq and (adq[0][0] < cutoff or len(adq) >= window_rows):
                _, o_req, o_rep, o_grat = adq.popleft()
                arp_host_reqs[host_key] -= o_req
                arp_host_replies[host_key] -= o_rep
                arp_host_grat[host_key] -= o_grat
            if is_req or is_rep or is_grat:
                adq.append((now_t, is_req, is_rep, is_grat))
                arp_host_reqs[host_key] += is_req
                arp_host_replies[host_key] += is_rep
                arp_host_grat[host_key] += is_grat

            n_arp = len(adq)
            if n_arp > 0:
                feat_arrays["sf_arp_reply_ratio_win"][i] = float(
                    arp_host_replies[host_key] / max(arp_host_reqs[host_key] + arp_host_replies[host_key], 1)
                )
                feat_arrays["sf_gratuitous_arp_rate_win"][i] = float(arp_host_grat[host_key] / n_arp)
                feat_arrays["sf_arp_packet_burst_win"][i] = float(n_arp)

        # 3. Per-host flow burst rate & destination fan-out / fan-in
        if has_ip:
            if sip:
                hdq = host_flow_win[sip]
                hcnt = host_dst_counts[sip]
                while hdq and (hdq[0][0] < cutoff or len(hdq) >= window_rows):
                    _, old_d = hdq.popleft()
                    if old_d:
                        hcnt[old_d] -= 1
                        if hcnt[old_d] <= 0:
                            del hcnt[old_d]
                hdq.append((now_t, dip))
                if dip:
                    hcnt[dip] += 1
                feat_arrays["sf_host_flow_burst_win"][i] = float(len(hdq))
                feat_arrays["sf_host_unique_dst_fanout_win"][i] = float(len(hcnt))

            if dip:
                ddq = dst_src_win[dip]
                dcnt = dst_src_counts[dip]
                while ddq and (ddq[0][0] < cutoff or len(ddq) >= window_rows):
                    _, old_s = ddq.popleft()
                    if old_s:
                        dcnt[old_s] -= 1
                        if dcnt[old_s] <= 0:
                            del dcnt[old_s]
                ddq.append((now_t, sip))
                if sip:
                    dcnt[sip] += 1
                feat_arrays["sf_dst_unique_src_fanin_win"][i] = float(len(dcnt))

    # Restore original row ordering of raw_split_df
    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)

    aligned = {col: arr[inv_order] for col, arr in feat_arrays.items()}
    sf_df = pd.DataFrame(aligned, index=raw_split_df.index)
    info = {
        "features": list(aligned.keys()),
        "has_mac_ip": has_mac_ip,
        "has_arp": has_arp,
        "has_ip": has_ip,
        "sorted_by_timestamp": bool(use_time),
        "window_param": eff_window if use_time else window_rows,
        "columns_used_then_dropped": [
            c for c in (src_ip_col, dst_ip_col, src_mac_col, arp_op_col, arp_src_ip_col, arp_dst_ip_col)
            if c is not None
        ],
    }
    return sf_df, info


def _eval_feature_matrix(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    rf_template: RandomForestClassifier,
    val_eval_fn: Callable,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate RF (default + val-tuned) + MitM-only retrieval P@1/P@3/MRR on a feature matrix."""
    metrics = val_eval_fn(
        X_tr, y_tr, g_tr, X_te, y_te, rf_template=rf_template, is_group_split=True, random_state=random_state
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    n_pca = max(1, min(16, X_tr_s.shape[1], X_tr_s.shape[0]))
    pca = PCA(n_components=n_pca, random_state=random_state)
    X_tr_p = pca.fit_transform(X_tr_s).astype(np.float32)
    X_te_p = pca.transform(X_te_s).astype(np.float32)
    ret, _, _, _ = evaluate_retrieval(X_tr_p, y_tr, X_te_p, y_te, k_list=(1, 3))
    metrics.update(
        {
            "n_features": int(X_tr.shape[1]),
            "mitm_only_p_at_1": round(ret["MitM_Precision@1"], 4),
            "mitm_only_p_at_3": round(ret["MitM_Precision@3"], 4),
            "mitm_only_mrr": round(ret["MitM_MRR"], 4),
            "pooled_p_at_1": round(ret["Precision@1"], 4),
        }
    )
    return metrics


def _eval_arpwatch_rule(
    sf_test_df: pd.DataFrame,
    y_test: np.ndarray,
    sf_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic arpwatch-style stateful rule baseline (zero training required)."""
    test_prev = float((y_test == 1).mean())
    if sf_info["has_mac_ip"]:
        u_mac = sf_test_df["sf_unique_macs_per_src_ip"].values
        churn = sf_test_df["sf_mac_ip_binding_churn"].values
        u_ip = sf_test_df["sf_unique_ips_per_src_mac"].values
        preds = ((u_mac > 1.0) | (churn > 0.0) | (u_ip > 1.0)).astype(int)
        score = np.maximum(0.0, u_mac - 1.0) + churn + np.maximum(0.0, u_ip - 1.0)
        rule_desc = "flag if (unique_macs_per_src_ip > 1) OR (mac_ip_binding_churn > 0) OR (unique_ips_per_src_mac > 1)"
    elif sf_info["has_arp"]:
        grat = sf_test_df["sf_gratuitous_arp_rate_win"].values
        rep_ratio = sf_test_df["sf_arp_reply_ratio_win"].values
        burst = sf_test_df["sf_arp_packet_burst_win"].values
        preds = ((grat > 0.0) | ((rep_ratio > 0.5) & (burst > 1.0))).astype(int)
        score = grat + rep_ratio * np.log1p(burst)
        rule_desc = "flag if (gratuitous_arp_rate_win > 0) OR (arp_reply_ratio_win > 0.5 AND arp_packet_burst_win > 1)"
    elif sf_info["has_ip"]:
        fanout = sf_test_df["sf_host_unique_dst_fanout_win"].values
        burst = sf_test_df["sf_host_flow_burst_win"].values
        thresh = float(np.percentile(fanout, 80)) if len(fanout) else 1.0
        preds = (fanout > max(thresh, 2.0)).astype(int)
        score = fanout + 0.01 * burst
        rule_desc = "fallback host-fanout rule (no MAC/ARP columns in CSV): flag if host_unique_dst_fanout_win > p80"
    else:
        preds = np.zeros(len(y_test), dtype=int)
        score = np.zeros(len(y_test), dtype=np.float32)
        rule_desc = "no identifier/ARP columns available"

    f1_v = float(f1_score(y_test, preds, zero_division=0))
    pr_v = float(average_precision_score(y_test, score)) if len(np.unique(y_test)) == 2 else float("nan")
    roc_v = float(roc_auc_score(y_test, score)) if len(np.unique(y_test)) == 2 else float("nan")
    return {
        "rule": rule_desc,
        "rf_f1_default05": round(f1_v, 4),
        "rf_f1_val_tuned": round(f1_v, 4),
        "val_threshold": None,
        "pr_auc": round(pr_v, 4),
        "roc_auc": round(roc_v, 4),
        "pr_auc_lift_over_chance": round(pr_v - test_prev, 4),
        "mitm_only_p_at_1": None,
        "flagged_rate": round(float(preds.mean()), 4),
    }


def run_stateful_layer2_experiment(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage4: PreparedData,
    rf_template: RandomForestClassifier,
    val_eval_fn: Callable,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run Task 5: Stage 4 and Stage 5 with stateless, stateful, combined, and arpwatch rule."""
    sys_name = meta["system"]
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta.get("timestamps")

    # Compute rolling stateful features STRICTLY independently inside train_idx and test_idx
    ts_tr = timestamps[data_stage4.train_idx] if timestamps is not None else None
    ts_te = timestamps[data_stage4.test_idx] if timestamps is not None else None

    print(
        f"    [Task 5/{sys_name}] Starting O(N) deque+Counter stateful feature engineering "
        f"(train={len(data_stage4.train_idx)}, test={len(data_stage4.test_idx)})...",
        flush=True,
    )
    t_fe0 = time.perf_counter()
    sf_train_df, sf_info = compute_stateful_features_within_split(
        raw_df.iloc[data_stage4.train_idx].reset_index(drop=True), ts_tr
    )
    sf_test_df, _ = compute_stateful_features_within_split(
        raw_df.iloc[data_stage4.test_idx].reset_index(drop=True), ts_te
    )
    fe_sec = time.perf_counter() - t_fe0
    print(
        f"    [Task 5/{sys_name}] Stateful feature engineering done in {fe_sec:.2f}s "
        f"({len(sf_info['features'])} features).",
        flush=True,
    )

    X_sf_tr = sf_train_df.values.astype(np.float32)
    X_sf_te = sf_test_df.values.astype(np.float32)

    # Build Stage 5 shortcut-ablated stateless features on the EXACT same Stage 4 split
    raw_drop, ohe_pref = get_shortcut_spec(sys_name)
    data_stage5, dropped_s5 = drop_shortcut_columns_from_prepared(
        X_df,
        y,
        data_stage4,
        raw_drop_cols=raw_drop,
        ohe_drop_prefixes=ohe_pref,
        random_state=random_state,
    )

    stateful_available = X_sf_tr.shape[1] > 0

    # Stateful-only and arpwatch rule are identical for Stage 4 and Stage 5 (same split indices)
    t_sf0 = time.perf_counter()
    if stateful_available:
        cached_stateful_res = _eval_feature_matrix(
            X_sf_tr,
            data_stage4.y_train,
            data_stage4.groups_train,
            X_sf_te,
            data_stage4.y_test,
            rf_template=rf_template,
            val_eval_fn=val_eval_fn,
            random_state=random_state,
        )
        cached_rule_res = _eval_arpwatch_rule(sf_test_df, data_stage4.y_test, sf_info)
    else:
        cached_stateful_res = {"available": False, "note": "No raw IP/MAC/ARP columns in dataset"}
        cached_rule_res = {"available": False, "note": "No raw IP/MAC/ARP columns in dataset"}
    print(
        f"    [Task 5/{sys_name}] Stateful-only RF + retrieval + arpwatch rule done in "
        f"{time.perf_counter() - t_sf0:.2f}s (available={stateful_available}).",
        flush=True,
    )

    def _run_stage_block(stage_prep: PreparedData, stage_tag: str) -> Dict[str, Any]:
        t_m0 = time.perf_counter()
        stateless_res = _eval_feature_matrix(
            stage_prep.X_train_raw,
            stage_prep.y_train,
            stage_prep.groups_train,
            stage_prep.X_test_raw,
            stage_prep.y_test,
            rf_template=rf_template,
            val_eval_fn=val_eval_fn,
            random_state=random_state,
        )
        if stateful_available:
            X_comb_tr = np.hstack([stage_prep.X_train_raw, X_sf_tr])
            X_comb_te = np.hstack([stage_prep.X_test_raw, X_sf_te])
            combined_res = _eval_feature_matrix(
                X_comb_tr,
                stage_prep.y_train,
                stage_prep.groups_train,
                X_comb_te,
                stage_prep.y_test,
                rf_template=rf_template,
                val_eval_fn=val_eval_fn,
                random_state=random_state,
            )
        else:
            combined_res = {"available": False, "note": "No raw IP/MAC/ARP columns in dataset"}

        print(
            f"    [Task 5/{sys_name}] {stage_tag} stateless & combined RF + retrieval done in "
            f"{time.perf_counter() - t_m0:.2f}s.",
            flush=True,
        )
        return {
            "test_mitm_pct": round(float((stage_prep.y_test == 1).mean()), 4),
            "stateless_only": stateless_res,
            "stateful_only": cached_stateful_res,
            "stateless_plus_stateful": combined_res,
            "arpwatch_rule_baseline": cached_rule_res,
        }

    return {
        "system": sys_name,
        "stateful_available": stateful_available,
        "stateful_engineering_metadata": sf_info,
        "timing_seconds": {"feature_engineering": round(fe_sec, 4)},
        "stage5_shortcuts_dropped": dropped_s5,
        "stage4_eps_0_01": _run_stage_block(data_stage4, "Stage 4"),
        "stage5_shortcut_ablated": _run_stage_block(data_stage5, "Stage 5"),
    }


def run_planted_shortcut_synthetic_audit(
    val_eval_fn: Callable,
    n_flows: int = 10_000,
    attack_ratio: float = 0.20,
    flows_per_burst: int = 40,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Task 4: Controlled synthetic validation of Stages 1-4 with planted shortcut & genuine signal.

    Generates 10,000 flows (20% attack) grouped into 250 bursts (40 flows/burst):
      - Planted shortcut: near-duplicate burst/host signature randomized across sessions
        (independent of label across bursts, near-identical within a burst + 30% exact copies).
      - Planted genuine signal: true class-separating flow statistics consistent across sessions
        (with realistic burst correlation so combining with shortcut still clusters at eps=0.01).
    Verifies that Stage 4 removes the planted shortcut (~chance PR-AUC ~0.20) while preserving
    the genuine signal (high F1 & PR-AUC).
    """
    rng = np.random.default_rng(random_state)
    n_bursts = n_flows // flows_per_burst
    n_attack_bursts = int(round(n_bursts * attack_ratio))
    n_benign_bursts = n_bursts - n_attack_bursts

    burst_labels = np.array([1] * n_attack_bursts + [0] * n_benign_bursts, dtype=int)
    rng.shuffle(burst_labels)

    n_short = 6
    n_sig = 6
    shortcut_rows = np.zeros((n_flows, n_short), dtype=np.float32)
    signal_rows = np.zeros((n_flows, n_sig), dtype=np.float32)
    y = np.zeros(n_flows, dtype=int)
    session_ids = np.zeros(n_flows, dtype=int)

    for b in range(n_bursts):
        s = b * flows_per_burst
        e = s + flows_per_burst
        lbl = int(burst_labels[b])
        y[s:e] = lbl
        session_ids[s:e] = b

        # (a) Planted shortcut: arbitrary host/burst fingerprint independent of class across bursts
        burst_shortcut_center = rng.normal(loc=0.0, scale=3.0, size=n_short)
        # (b) Planted genuine signal: class-consistent shift (+1.4 on informative dims) across bursts
        sig_shift = np.array([1.4, 1.3, 1.2, 1.1, 0.9, 0.8]) if lbl == 1 else np.zeros(n_sig)
        burst_sig_center = rng.normal(loc=sig_shift, scale=0.85, size=n_sig)

        # Within each burst: 30% exact copies + 70% tight near-duplicates (jitter ~5e-4)
        n_exact = int(flows_per_burst * 0.30)
        n_jitter = flows_per_burst - n_exact

        shortcut_rows[s : s + n_exact] = burst_shortcut_center
        shortcut_rows[s + n_exact : e] = burst_shortcut_center + rng.normal(
            0.0, 5e-4, size=(n_jitter, n_short)
        )

        signal_rows[s : s + n_exact] = burst_sig_center
        signal_rows[s + n_exact : e] = burst_sig_center + rng.normal(
            0.0, 5e-4, size=(n_jitter, n_sig)
        )

    short_cols = [f"shortcut_{j}" for j in range(n_short)]
    sig_cols = [f"genuine_signal_{j}" for j in range(n_sig)]

    df_short = pd.DataFrame(shortcut_rows, columns=short_cols)
    df_sig = pd.DataFrame(signal_rows, columns=sig_cols)
    df_both = pd.concat([df_short, df_sig], axis=1)

    # For Stage 1 (unstripped), append a burst host identifier column
    host_id_col = [f"10.{(b // 250) % 255}.{b % 255}.1" for b in session_ids]

    rf_tmpl = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    regimes = [
        ("shortcut_only", df_short),
        ("genuine_signal_only", df_sig),
        ("combined_shortcut_and_signal", df_both),
    ]

    results: Dict[str, Any] = {
        "benchmark_spec": {
            "n_flows": int(n_flows),
            "attack_prevalence": float(y.mean()),
            "n_sessions_bursts": int(n_bursts),
            "flows_per_burst": int(flows_per_burst),
            "within_burst_jitter_sigma": 0.0005,
            "stage4_eps": 0.01,
        },
        "regimes": {},
    }

    for regime_name, df_feat in regimes:
        df_unstripped = df_feat.copy()
        df_unstripped["burst_host_ip"] = host_id_col

        stages_out: Dict[str, Any] = {}

        # Stage 1: Naive random 70/30 on unstripped
        d1 = random_split_and_transform(df_unstripped, y, test_size=0.30, coerce_numeric=False, random_state=random_state)
        stages_out["stage1_naive_random"] = val_eval_fn(
            d1.X_train_raw, d1.y_train, d1.groups_train, d1.X_test_raw, d1.y_test,
            rf_template=rf_tmpl, is_group_split=False, random_state=random_state,
        )

        # Stage 2: ID-stripped random 70/30
        d2 = random_split_and_transform(df_feat, y, test_size=0.30, coerce_numeric=True, random_state=random_state)
        stages_out["stage2_stripped_random"] = val_eval_fn(
            d2.X_train_raw, d2.y_train, d2.groups_train, d2.X_test_raw, d2.y_test,
            rf_template=rf_tmpl, is_group_split=False, random_state=random_state,
        )

        # Stage 3: Exact-fingerprint GroupShuffleSplit (near-dups still leak!)
        d3 = group_aware_split_and_transform(df_feat, y, test_size=0.30, dedup_mode="exact", random_state=random_state)
        m3 = val_eval_fn(
            d3.X_train_raw, d3.y_train, d3.groups_train, d3.X_test_raw, d3.y_test,
            rf_template=rf_tmpl, is_group_split=True, random_state=random_state,
        )
        m3["unique_groups"] = d3.n_unique_groups
        stages_out["stage3_exact_group"] = m3

        # Stage 4: True distance epsilon=0.01 GroupShuffleSplit (clusters entire bursts!)
        d4 = group_aware_split_and_transform(
            df_feat, y, test_size=0.30, dedup_mode="epsilon", eps=0.01, random_state=random_state
        )
        m4 = val_eval_fn(
            d4.X_train_raw, d4.y_train, d4.groups_train, d4.X_test_raw, d4.y_test,
            rf_template=rf_tmpl, is_group_split=True, random_state=random_state,
        )
        m4["unique_groups"] = d4.n_unique_groups
        stages_out["stage4_distance_eps_0_01"] = m4

        results["regimes"][regime_name] = stages_out

    return results
