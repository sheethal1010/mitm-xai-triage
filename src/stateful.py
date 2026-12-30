"""v6 Causal Streaming Stateful Features, 3-Variant Ablated Arpwatch, Time-Purged Prequential Embargo, & Planted-Shortcut Audit."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from .data_loader import get_shortcut_spec
from .preprocess import (
    PreparedData,
    _fit_transform_on_indices,
    clean_and_coerce_features,
    drop_shortcut_columns_from_prepared,
    group_aware_split_and_transform,
    random_split_and_transform,
)
from .retrieval import evaluate_retrieval


def _fast_1nn_euclid(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Exact 1-NN Euclidean distances via FAISS IndexFlatL2 (or brute fallback)."""
    if X_train.shape[0] == 0 or X_test.shape[0] == 0 or X_train.shape[1] == 0:
        return np.zeros(X_test.shape[0], dtype=np.float64)
    try:
        import faiss  # type: ignore

        X_tr_f32 = np.ascontiguousarray(X_train.astype(np.float32))
        X_te_f32 = np.ascontiguousarray(X_test.astype(np.float32))
        flat = faiss.IndexFlatL2(X_tr_f32.shape[1])
        flat.add(X_tr_f32)
        d_sq, _ = flat.search(X_te_f32, 1)
        return np.sqrt(np.maximum(d_sq[:, 0], 0.0)).astype(np.float64)
    except ImportError:
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute")
        nn.fit(X_train)
        d1, _ = nn.kneighbors(X_test)
        return d1[:, 0].astype(np.float64)


def compute_stateful_space_proximity(X_sf_train: np.ndarray, X_sf_test: np.ndarray) -> Dict[str, Any]:
    """Measure nearest-neighbor proximity in standardized stateful feature space."""
    if X_sf_train.shape[1] == 0 or X_sf_train.shape[0] == 0 or X_sf_test.shape[0] == 0:
        return {"available": False}
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_sf_train).astype(np.float32)
    X_te_s = scaler.transform(X_sf_test).astype(np.float32)
    d1 = _fast_1nn_euclid(X_tr_s, X_te_s)
    return {
        "available": True,
        "n_stateful_features": int(X_sf_train.shape[1]),
        "median_d": round(float(np.median(d1)), 6),
        "p05_d": round(float(np.percentile(d1, 5)), 6),
        "p95_d": round(float(np.percentile(d1, 95)), 6),
        "pct_test_within_0_01": round(float((d1 <= 0.01).mean() * 100.0), 3),
        "frac_test_within_0_01": round(float((d1 <= 0.01).mean()), 6),
        "pct_test_exact_duplicates": round(float((d1 <= 1e-6).mean() * 100.0), 3),
    }


def compute_v5_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
    preds_override: Optional[np.ndarray] = None,
    benign_churn_mask: Optional[np.ndarray] = None,
    benign_churn_window_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute standardized v6 metrics: PR-AUC, raw/normalized lift, MCC, val-tuned F1, trivial F1, & churn packet/event FPs."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    preds = (
        np.asarray(preds_override, dtype=int)
        if preds_override is not None
        else (scores >= threshold).astype(int)
    )
    pi = float((y_true == 1).mean()) if len(y_true) > 0 else 0.0
    f1_trivial = (2.0 * pi / (1.0 + pi)) if pi > 0 else 0.0

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, scores)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_true, scores)) if has_both else float("nan")
    raw_lift = (pr_auc - pi) if has_both else float("nan")
    norm_lift = ((pr_auc - pi) / max(1.0 - pi, 1e-12)) if has_both else float("nan")
    f1_val = float(f1_score(y_true, preds, zero_division=0))
    mcc_val = float(matthews_corrcoef(y_true, preds)) if has_both else 0.0

    out: Dict[str, Any] = {
        "n_test": int(len(y_true)),
        "pi_test": round(pi, 4),
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else None,
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "raw_lift": round(raw_lift, 4) if np.isfinite(raw_lift) else None,
        "normalized_lift": round(norm_lift, 4) if np.isfinite(norm_lift) else None,
        "mcc": round(mcc_val, 4),
        "f1_val_tuned": round(f1_val, 4),
        "f1_trivial_all_pos": round(f1_trivial, 4),
        "val_threshold": round(float(threshold), 4),
        "flagged_rate": round(float(preds.mean()), 4) if len(preds) else 0.0,
    }
    if benign_churn_mask is not None:
        cm = np.asarray(benign_churn_mask, dtype=bool)
        if cm.any():
            fp_pkts = int((preds[cm] == 1).sum())
            tot_pkts = int(cm.sum())
            fpr = float(fp_pkts / max(tot_pkts, 1))
            out["benign_churn_fp_packets"] = fp_pkts
            out["benign_churn_total_packets"] = tot_pkts
            out["benign_churn_fpr"] = round(fpr, 4)
            out["benign_churn_fpr_pct"] = round(fpr * 100.0, 2)
            # Keep v5-compatible alias fields
            out["benign_garp_churn_rows"] = tot_pkts
            out["benign_garp_churn_fpr"] = round(fpr, 4)

            if benign_churn_window_ids is not None:
                wids = np.asarray(benign_churn_window_ids, dtype=int)
                uniq_w = sorted(int(w) for w in np.unique(wids[cm]) if w >= 0)
                fp_wins = sum(1 for w in uniq_w if np.any(preds[wids == w] == 1))
                tot_wins = len(uniq_w)
                out["benign_churn_fp_windows"] = int(fp_wins)
                out["benign_churn_total_windows"] = int(tot_wins)
                out["benign_churn_event_fpr"] = round(float(fp_wins / max(tot_wins, 1)), 4) if tot_wins > 0 else None
        else:
            out["benign_churn_fp_packets"] = 0
            out["benign_churn_total_packets"] = 0
            out["benign_churn_fpr"] = None
            out["benign_churn_fpr_pct"] = None
            out["benign_churn_fp_windows"] = 0
            out["benign_churn_total_windows"] = 0
            out["benign_churn_event_fpr"] = None
            out["benign_garp_churn_rows"] = 0
            out["benign_garp_churn_fpr"] = None
    return out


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


def _compute_single_causal_stream(
    raw_df: pd.DataFrame,
    timestamps: Optional[np.ndarray],
    window_sec: float = 60.0,
    window_rows_cap: int = 500,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Single O(N) strictly backward-looking causal pass over time-ordered stream (t - W, t].

    Zero future packets are ever accessed; preserves true stream density before any split.
    """
    n = len(raw_df)
    if n == 0:
        return pd.DataFrame(index=raw_df.index), {"features": [], "has_mac_ip": False, "has_arp": False, "has_ip": False}

    use_time = timestamps is not None and len(timestamps) == n
    if use_time:
        ts_clean = np.asarray(timestamps, dtype=np.float64)
        span = float(np.nanmax(ts_clean) - np.nanmin(ts_clean))
        eff_window = (window_sec * 1000.0) if span > 1e5 else float(window_sec)
        order = np.argsort(ts_clean, kind="mergesort")
    else:
        ts_clean = np.arange(n, dtype=np.float64)
        eff_window = float(min(200, window_rows_cap))
        order = np.arange(n, dtype=int)

    df_ord = raw_df.iloc[order].reset_index(drop=True)
    ts_ord = ts_clean[order]

    src_ip_col = _pick_col(df_ord, ("src_ip", "ip.src", "ip.src_host", "arp.src.proto_ipv4"))
    dst_ip_col = _pick_col(df_ord, ("dst_ip", "ip.dst", "ip.dst_host", "arp.dst.proto_ipv4"))
    src_mac_col = _pick_col(df_ord, ("src_mac", "eth.src", "arp.src.hw_mac"))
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
            .fillna("")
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

        if has_mac_ip and sip and smac:
            dq = ip_mac_win[sip]
            cnt = ip_mac_counts[sip]
            while dq and (dq[0][0] < cutoff or len(dq) >= window_rows_cap):
                _, old_m = dq.popleft()
                cnt[old_m] -= 1
                if cnt[old_m] <= 0:
                    del cnt[old_m]
            dq.append((now_t, smac))
            cnt[smac] += 1

            prev_m = ip_last_mac.get(sip)
            changed = 1 if (prev_m is not None and prev_m != smac) else 0
            ip_last_mac[sip] = smac
            cdq = ip_churn_win[sip]
            while cdq and (cdq[0][0] < cutoff or len(cdq) >= window_rows_cap):
                cdq.popleft()
            if changed:
                cdq.append((now_t, 1))

            mdq = mac_ip_win[smac]
            mcnt = mac_ip_counts[smac]
            while mdq and (mdq[0][0] < cutoff or len(mdq) >= window_rows_cap):
                _, old_ip = mdq.popleft()
                mcnt[old_ip] -= 1
                if mcnt[old_ip] <= 0:
                    del mcnt[old_ip]
            mdq.append((now_t, sip))
            mcnt[sip] += 1

            feat_arrays["sf_unique_macs_per_src_ip"][i] = float(len(cnt))
            feat_arrays["sf_mac_ip_binding_churn"][i] = float(len(cdq))
            feat_arrays["sf_unique_ips_per_src_mac"][i] = float(len(mcnt))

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
            while adq and (adq[0][0] < cutoff or len(adq) >= window_rows_cap):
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

        if has_ip:
            if sip:
                hdq = host_flow_win[sip]
                hcnt = host_dst_counts[sip]
                while hdq and (hdq[0][0] < cutoff or len(hdq) >= window_rows_cap):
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
                while ddq and (ddq[0][0] < cutoff or len(ddq) >= window_rows_cap):
                    _, old_s = ddq.popleft()
                    if old_s:
                        dcnt[old_s] -= 1
                        if dcnt[old_s] <= 0:
                            del dcnt[old_s]
                ddq.append((now_t, sip))
                if sip:
                    dcnt[sip] += 1
                feat_arrays["sf_dst_unique_src_fanin_win"][i] = float(len(dcnt))

    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)
    aligned = {col: arr[inv_order] for col, arr in feat_arrays.items()}
    sf_df = pd.DataFrame(aligned, index=raw_df.index)
    info = {
        "features": list(aligned.keys()),
        "has_mac_ip": has_mac_ip,
        "has_arp": has_arp,
        "has_ip": has_ip,
        "sorted_by_timestamp": bool(use_time),
        "window_sec": float(window_sec),
        "effective_window_units": eff_window,
        "causal_mode": "full_stream_backward_only_(t-W,t]",
        "columns_used_then_dropped": [
            c
            for c in (src_ip_col, dst_ip_col, src_mac_col, arp_op_col, arp_grat_col, arp_src_ip_col, arp_dst_ip_col)
            if c is not None
        ],
    }
    return sf_df, info


def compute_causal_stateful_features_stream(
    raw_df: pd.DataFrame,
    timestamps: Optional[np.ndarray],
    window_sec: float = 60.0,
    session_ids: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute causal rolling-window stateful features on full time-ordered stream BEFORE splitting."""
    if session_ids is None:
        return _compute_single_causal_stream(raw_df, timestamps, window_sec=window_sec)

    sess_arr = np.asarray(session_ids)
    chunks = []
    info_ref: Dict[str, Any] = {}
    for sid in sorted(np.unique(sess_arr).tolist()):
        idx = np.where(sess_arr == sid)[0]
        ts_s = timestamps[idx] if timestamps is not None else None
        sf_s, info_s = _compute_single_causal_stream(
            raw_df.iloc[idx].reset_index(drop=True), ts_s, window_sec=window_sec
        )
        sf_s.index = raw_df.index[idx]
        chunks.append(sf_s)
        info_ref = info_s
    out_df = pd.concat(chunks).loc[raw_df.index]
    info_ref["per_session_reset"] = True
    return out_df, info_ref


def compute_stateful_features_within_split(
    raw_split_df: pd.DataFrame,
    timestamps_split: Optional[np.ndarray],
    window_ms: float = 60_000.0,
    window_rows: int = 200,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    return _compute_single_causal_stream(
        raw_split_df, timestamps_split, window_sec=window_ms / 1000.0, window_rows_cap=max(window_rows, 500)
    )


class RealArpwatchBaseline:
    """Explicitly ablated stateful rule baseline with strict validation-only threshold tuning.

    Supported variants:
      - "binding_only" (`Arpwatch_BindingOnly`): learned (IP->MAC) binding conflicts & flip-flops ONLY (ZERO GARP, ZERO DNS).
      - "binding_plus_garp" (`Arpwatch_BindingPlusGARP`): binding conflicts + GARP/ARP burst rate (ZERO DNS).
      - "full" (`Arpwatch_Full`): binding conflicts + GARP/ARP burst + DNS response anomalies.
      - "host_fanout" (`Host_Fanout_Rule`): non-MAC IP fan-out/burst rule for IP-only datasets (System D ToN-IoT).
    """

    VARIANT_DISPLAY = {
        "binding_only": "Arpwatch_BindingOnly",
        "binding_plus_garp": "Arpwatch_BindingPlusGARP",
        "full": "Arpwatch_Full",
        "host_fanout": "Host_Fanout_Rule",
    }

    def __init__(self, window_sec: float = 60.0, variant: str = "full"):
        self.window_sec = float(window_sec)
        self.variant = variant
        self.learned_ip_to_mac: Dict[str, str] = {}
        self.learned_mac_to_ips: Dict[str, set] = {}
        self.benign_burst_mean: float = 1.0
        self.benign_burst_std: float = 1.0
        self.benign_fanout_mean: float = 1.0
        self.benign_fanout_std: float = 1.0
        self.threshold: float = 1.0
        self.rule_name: str = self.VARIANT_DISPLAY.get(variant, "Arpwatch_Full")
        self.has_mac_ip: bool = False
        self.has_arp: bool = False
        self.has_dns: bool = False

    def fit_bindings(
        self,
        raw_train_df: pd.DataFrame,
        y_train: np.ndarray,
        sf_train_df: pd.DataFrame,
    ) -> "RealArpwatchBaseline":
        """Learn (IP -> primary MAC) binding table & benign baselines strictly from benign training rows."""
        benign_mask = np.asarray(y_train, dtype=int) == 0
        df_b = raw_train_df.iloc[np.where(benign_mask)[0]]
        sf_b = sf_train_df.iloc[np.where(benign_mask)[0]]

        src_ip_col = _pick_col(df_b, ("src_ip", "ip.src", "ip.src_host", "arp.src.proto_ipv4"))
        src_mac_col = _pick_col(df_b, ("src_mac", "eth.src", "arp.src.hw_mac"))
        arp_op_col = _pick_col(df_b, ("arp.opcode",))
        dns_resp_col = _pick_col(df_b, ("dns.flags.response",))

        self.has_mac_ip = (src_ip_col is not None) and (src_mac_col is not None)
        self.has_arp = arp_op_col is not None
        self.has_dns = dns_resp_col is not None

        self.learned_ip_to_mac = {}
        self.learned_mac_to_ips = defaultdict(set)

        if self.has_mac_ip and len(df_b) > 0 and self.variant != "host_fanout":
            s_ips = _safe_str_col(df_b, src_ip_col)
            s_macs = _safe_str_col(df_b, src_mac_col)
            ip_mac_tally: Dict[str, Counter] = defaultdict(Counter)
            for ip, mac in zip(s_ips, s_macs):
                if ip and mac:
                    ip_mac_tally[ip][mac] += 1
            for ip, cnt in ip_mac_tally.items():
                primary_mac = cnt.most_common(1)[0][0]
                self.learned_ip_to_mac[ip] = primary_mac
                self.learned_mac_to_ips[primary_mac].add(ip)
            self.rule_name = self.VARIANT_DISPLAY.get(self.variant, "Arpwatch_Full")
        else:
            self.rule_name = "Host_Fanout_Rule"

        if "sf_host_flow_burst_win" in sf_b.columns and len(sf_b) > 0:
            vals = sf_b["sf_host_flow_burst_win"].values.astype(np.float64)
            self.benign_burst_mean = float(vals.mean())
            self.benign_burst_std = float(max(vals.std(), 1.0))
        if "sf_host_unique_dst_fanout_win" in sf_b.columns and len(sf_b) > 0:
            vals = sf_b["sf_host_unique_dst_fanout_win"].values.astype(np.float64)
            self.benign_fanout_mean = float(vals.mean())
            self.benign_fanout_std = float(max(vals.std(), 1.0))

        return self

    def score_stream(
        self,
        raw_df: pd.DataFrame,
        sf_df: pd.DataFrame,
    ) -> np.ndarray:
        """Compute continuous anomaly score causally per packet strictly according to variant."""
        n = len(raw_df)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        score = np.zeros(n, dtype=np.float64)

        # Host-fanout rule for MAC-free IP-only datasets (System D ToN-IoT)
        if self.variant == "host_fanout" or not self.has_mac_ip:
            if "sf_host_unique_dst_fanout_win" in sf_df.columns:
                z_fan = np.maximum(
                    0.0,
                    (sf_df["sf_host_unique_dst_fanout_win"].values - self.benign_fanout_mean)
                    / self.benign_fanout_std,
                )
                score += z_fan
            if "sf_host_flow_burst_win" in sf_df.columns:
                z_burst = np.maximum(
                    0.0,
                    (sf_df["sf_host_flow_burst_win"].values - self.benign_burst_mean)
                    / self.benign_burst_std,
                )
                score += 0.5 * z_burst
            return score

        # 1. Learned (IP -> MAC) binding table conflicts + live MAC-IP flip-flops (ALL Arpwatch variants)
        src_ip_col = _pick_col(raw_df, ("src_ip", "ip.src", "ip.src_host", "arp.src.proto_ipv4"))
        src_mac_col = _pick_col(raw_df, ("src_mac", "eth.src", "arp.src.hw_mac"))
        if src_ip_col and src_mac_col:
            s_ips = _safe_str_col(raw_df, src_ip_col)
            s_macs = _safe_str_col(raw_df, src_mac_col)
            table_conflict = np.zeros(n, dtype=np.float64)
            for i, (ip, mac) in enumerate(zip(s_ips, s_macs)):
                if ip and mac:
                    known = self.learned_ip_to_mac.get(ip)
                    if known is not None and known != mac:
                        table_conflict[i] = 2.0
            score += table_conflict

        if "sf_unique_macs_per_src_ip" in sf_df.columns:
            score += 1.5 * np.maximum(0.0, sf_df["sf_unique_macs_per_src_ip"].values - 1.0)
        if "sf_mac_ip_binding_churn" in sf_df.columns:
            score += np.log1p(np.maximum(0.0, sf_df["sf_mac_ip_binding_churn"].values))
        if "sf_unique_ips_per_src_mac" in sf_df.columns:
            score += 1.0 * np.maximum(0.0, sf_df["sf_unique_ips_per_src_mac"].values - 1.0)

        if self.variant == "binding_only":
            return score

        # 2. GARP / ARP burst rate term (Arpwatch_BindingPlusGARP and Arpwatch_Full)
        if self.has_arp and "sf_arp_packet_burst_win" in sf_df.columns:
            grat_r = sf_df["sf_gratuitous_arp_rate_win"].values.astype(np.float64)
            rep_r = sf_df["sf_arp_reply_ratio_win"].values.astype(np.float64)
            burst = sf_df["sf_arp_packet_burst_win"].values.astype(np.float64)
            score += 0.6 * grat_r * np.log1p(burst) + 0.5 * rep_r * np.log1p(burst)

        if self.variant == "binding_plus_garp":
            return score

        # 3. DNS response anomaly term (Arpwatch_Full ONLY)
        if self.has_dns:
            dns_resp_col = _pick_col(raw_df, ("dns.flags.response",))
            dns_ans_col = _pick_col(raw_df, ("dns.count.answers",))
            if dns_resp_col:
                is_dns_resp = (
                    raw_df[dns_resp_col]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .isin({"true", "1", "1.0", "yes"})
                    .values.astype(np.float64)
                )
                if dns_ans_col:
                    ans_cnt = pd.to_numeric(raw_df[dns_ans_col], errors="coerce").fillna(0.0).values
                    score += 0.35 * is_dns_resp * np.log1p(np.maximum(0.0, ans_cnt))
                else:
                    score += 0.25 * is_dns_resp

        return score

    def tune_threshold(
        self,
        raw_val_df: pd.DataFrame,
        sf_val_df: pd.DataFrame,
        y_val: np.ndarray,
    ) -> float:
        """Tune alert threshold strictly on validation fold/session (never test)."""
        val_scores = self.score_stream(raw_val_df, sf_val_df)
        uniq = np.unique(val_scores)
        if len(uniq) <= 1:
            self.threshold = float(uniq[0] + 1e-6) if len(uniq) == 1 else 1.0
            return self.threshold
        cands = np.unique(np.percentile(val_scores, np.linspace(5, 99, 150)))
        best_thr, best_f1 = float(cands[0]), -1.0
        for thr in cands:
            f1_v = float(f1_score(y_val, (val_scores >= thr).astype(int), zero_division=0))
            if f1_v > best_f1 + 1e-12:
                best_f1 = f1_v
                best_thr = float(thr)
        self.threshold = round(best_thr, 6)
        return self.threshold

    def evaluate(
        self,
        raw_test_df: pd.DataFrame,
        sf_test_df: pd.DataFrame,
        y_test: np.ndarray,
        benign_churn_mask: Optional[np.ndarray] = None,
        benign_churn_window_ids: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        scores = self.score_stream(raw_test_df, sf_test_df)
        preds = (scores >= self.threshold).astype(int)
        metrics = compute_v5_binary_metrics(
            y_test,
            scores,
            threshold=self.threshold,
            preds_override=preds,
            benign_churn_mask=benign_churn_mask,
            benign_churn_window_ids=benign_churn_window_ids,
        )
        metrics["rule_name"] = self.rule_name
        metrics["variant"] = self.variant
        metrics["learned_bindings_count"] = int(len(self.learned_ip_to_mac))
        return metrics, scores, preds


def evaluate_rule_variants_for_system(
    sys_name: str,
    raw_tr_df: pd.DataFrame,
    sf_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    raw_va_df: pd.DataFrame,
    sf_va_df: pd.DataFrame,
    y_va: np.ndarray,
    raw_te_df: pd.DataFrame,
    sf_te_df: pd.DataFrame,
    y_te: np.ndarray,
    has_mac_ip: bool,
    has_ip: bool,
    window_sec: float = 60.0,
    benign_churn_mask: Optional[np.ndarray] = None,
    benign_churn_window_ids: Optional[np.ndarray] = None,
    refit_on_full_train: bool = True,
    raw_full_tr_df: Optional[pd.DataFrame] = None,
    sf_full_tr_df: Optional[pd.DataFrame] = None,
    y_full_tr: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], str, Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate honest system-appropriate ablated rule baselines.

    - MAC-bearing systems (B, E): evaluates `Arpwatch_BindingOnly`, `Arpwatch_BindingPlusGARP`, `Arpwatch_Full`.
    - IP-only System D (ToN-IoT): evaluates `Host_Fanout_Rule`.
    - MAC-free System A (Edge-IIoTset): returns `NA_No_MAC`.
    - Identifier-free System C (CICIoT2023): returns `NA_Identifier_Free`.
    Returns: (all_variants_dict, primary_rule_name, primary_scores, primary_preds)
    """
    if sys_name == "System C" or (not has_mac_ip and not has_ip):
        return (
            {
                "primary_rule_name": "NA_Identifier_Free",
                "NA_Identifier_Free": {
                    "rule_name": "NA_Identifier_Free",
                    "available": False,
                    "note": "Identifier-free dataset (no raw IP/MAC/ARP columns).",
                },
            },
            "NA_Identifier_Free",
            None,
            None,
        )

    if sys_name == "System A" or (not has_mac_ip and sys_name != "System D"):
        return (
            {
                "primary_rule_name": "NA_No_MAC",
                "NA_No_MAC": {
                    "rule_name": "NA_No_MAC",
                    "available": False,
                    "note": "Dataset lacks Layer-2 MAC addresses; MAC-binding Arpwatch is not applicable.",
                },
            },
            "NA_No_MAC",
            None,
            None,
        )

    def _run_one(variant: str) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        r = RealArpwatchBaseline(window_sec=window_sec, variant=variant)
        r.fit_bindings(raw_tr_df, y_tr, sf_tr_df)
        r.tune_threshold(raw_va_df, sf_va_df, y_va)
        if refit_on_full_train and raw_full_tr_df is not None and sf_full_tr_df is not None and y_full_tr is not None:
            r.fit_bindings(raw_full_tr_df, y_full_tr, sf_full_tr_df)
        return r.evaluate(
            raw_te_df,
            sf_te_df,
            y_te,
            benign_churn_mask=benign_churn_mask,
            benign_churn_window_ids=benign_churn_window_ids,
        )

    if not has_mac_ip:
        # System D (ToN-IoT): IP-only host fan-out rule (NEVER called Arpwatch)
        m_hf, s_hf, p_hf = _run_one("host_fanout")
        return (
            {
                "primary_rule_name": "Host_Fanout_Rule",
                "Host_Fanout_Rule": m_hf,
            },
            "Host_Fanout_Rule",
            s_hf,
            p_hf,
        )

    # True L2 MAC-IP systems (B and E): all 3 explicitly ablated Arpwatch variants
    out: Dict[str, Any] = {"primary_rule_name": "Arpwatch_Full"}
    primary_s = None
    primary_p = None
    for var_key, disp_name in [
        ("binding_only", "Arpwatch_BindingOnly"),
        ("binding_plus_garp", "Arpwatch_BindingPlusGARP"),
        ("full", "Arpwatch_Full"),
    ]:
        mv, sv, pv = _run_one(var_key)
        out[disp_name] = mv
        if disp_name == "Arpwatch_Full":
            primary_s, primary_p = sv, pv
    return out, "Arpwatch_Full", primary_s, primary_p


def block_bootstrap_60s_compare(
    y_test: np.ndarray,
    timestamps_test: np.ndarray,
    model_scores: Dict[str, np.ndarray],
    model_preds: Dict[str, np.ndarray],
    pairs: List[Tuple[str, str]],
    block_sec: float = 60.0,
    n_bootstrap: int = 5000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Vectorized B=5000 time-block bootstrap (block_sec=60s >= W) with explicit Holm-Bonferroni family logging."""
    ts = np.asarray(timestamps_test, dtype=np.float64)
    span = float(np.nanmax(ts) - np.nanmin(ts)) if len(ts) else 0.0
    eff_block = (block_sec * 1000.0) if span > 1e5 else float(block_sec)
    t_rel = ts - np.nanmin(ts)
    block_ids = np.floor(t_rel / max(eff_block, 1.0)).astype(int)
    _, inv = np.unique(block_ids, return_inverse=True)
    n_blocks = int(inv.max()) + 1
    y_pos = (y_test == 1).astype(np.int64)

    all_names = list(model_scores.keys())
    f1_stats, pr_bins = {}, {}
    obs_pr, obs_f1, obs_mcc = {}, {}, {}

    for mname in all_names:
        p = np.asarray(model_preds[mname], dtype=int)
        s = np.asarray(model_scores[mname], dtype=np.float64)
        p_pos = (p == 1).astype(np.int64)
        tp = np.bincount(inv, weights=(p_pos & y_pos), minlength=n_blocks).astype(np.float64)
        fp = np.bincount(inv, weights=(p_pos & (1 - y_pos)), minlength=n_blocks).astype(np.float64)
        fn = np.bincount(inv, weights=((1 - p_pos) & y_pos), minlength=n_blocks).astype(np.float64)
        tn = np.bincount(inv, weights=((1 - p_pos) & (1 - y_pos)), minlength=n_blocks).astype(np.float64)
        f1_stats[mname] = (tp, fp, fn, tn)

        uniq = np.unique(s)
        if len(uniq) <= 256:
            bin_ids = (len(uniq) - 1) - np.searchsorted(uniq, s)
            k_bins = len(uniq)
        else:
            thrs = np.unique(np.percentile(s, np.linspace(0, 100, 257)))
            k_bins = max(1, len(thrs) - 1)
            bin_ids = (k_bins - 1) - np.clip(np.searchsorted(thrs[1:], s, side="right"), 0, k_bins - 1)
        pos_m = np.zeros((n_blocks, k_bins), dtype=np.float32)
        neg_m = np.zeros((n_blocks, k_bins), dtype=np.float32)
        np.add.at(pos_m, (inv[y_test == 1], bin_ids[y_test == 1]), 1.0)
        np.add.at(neg_m, (inv[y_test == 0], bin_ids[y_test == 0]), 1.0)
        pr_bins[mname] = (pos_m, neg_m)

        obs_pr[mname] = float(average_precision_score(y_test, s)) if len(np.unique(y_test)) == 2 else float("nan")
        obs_f1[mname] = float(f1_score(y_test, p, zero_division=0))
        obs_mcc[mname] = float(matthews_corrcoef(y_test, p)) if len(np.unique(y_test)) == 2 else 0.0

    rng = np.random.default_rng(random_state)
    probs_b = np.full(n_blocks, 1.0 / n_blocks, dtype=np.float64)
    chunk = 500
    d_pr = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}
    d_f1 = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}
    d_mcc = {pair: np.empty(n_bootstrap, dtype=np.float64) for pair in pairs}

    for start in range(0, n_bootstrap, chunk):
        end = min(start + chunk, n_bootstrap)
        m = end - start
        counts = rng.multinomial(n_blocks, probs_b, size=m).astype(np.float64)
        counts_f32 = counts.astype(np.float32)

        f1_b, pr_b, mcc_b = {}, {}, {}
        for mname in all_names:
            tp_v, fp_v, fn_v, tn_v = f1_stats[mname]
            TP, FP, FN, TN = counts @ tp_v, counts @ fp_v, counts @ fn_v, counts @ tn_v
            den_f1 = 2.0 * TP + FP + FN
            f1_b[mname] = np.divide(2.0 * TP, den_f1, out=np.zeros_like(den_f1), where=den_f1 > 0)
            den_mcc = np.sqrt(np.maximum((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN), 0.0))
            mcc_b[mname] = np.divide(TP * TN - FP * FN, den_mcc, out=np.zeros_like(den_mcc), where=den_mcc > 0)

            pos_m, neg_m = pr_bins[mname]
            tp_k = (counts_f32 @ pos_m).astype(np.float64)
            fp_k = (counts_f32 @ neg_m).astype(np.float64)
            cum_tp = np.cumsum(tp_k, axis=1)
            cum_fp = np.cumsum(fp_k, axis=1)
            tot_p = cum_tp[:, -1:]
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1.0)
            rec = cum_tp / np.maximum(tot_p, 1.0)
            pr_b[mname] = np.sum(prec * np.diff(rec, axis=1, prepend=0.0), axis=1)

        for pair in pairs:
            a, b = pair
            d_pr[pair][start:end] = pr_b[a] - pr_b[b]
            d_f1[pair][start:end] = f1_b[a] - f1_b[b]
            d_mcc[pair][start:end] = mcc_b[a] - mcc_b[b]

    p_floor = 1.0 / (n_bootstrap + 1.0)
    family_members = [f"{a}__vs__{b}" for a, b in pairs]

    def _summarize(obs_dict: Dict[str, float], boot_dict: Dict[Tuple[str, str], np.ndarray]) -> Dict[str, Any]:
        out = {}
        raw_ps = []
        keys = []
        for pair in pairs:
            a, b = pair
            key = f"{a}__vs__{b}"
            keys.append(key)
            arr = boot_dict[pair]
            obs_delta = obs_dict[a] - obs_dict[b]
            ci = [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
            n_le = int(np.sum(arr <= 0.0))
            n_ge = int(np.sum(arr >= 0.0))
            p_raw = min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (n_bootstrap + 1.0))
            at_floor = bool(min(n_le, n_ge) == 0)
            raw_ps.append(p_raw)
            out[key] = {
                "model_a": a,
                "model_b": b,
                "mean_a": round(obs_dict[a], 4),
                "mean_b": round(obs_dict[b], 4),
                "delta": round(obs_delta, 4),
                "delta_95ci": ci,
                "p_raw": round(float(p_raw), 6),
                "p_raw_at_resolution_floor": at_floor,
                "p_raw_reporting": f"p < {p_floor:.4g}" if at_floor else f"p = {p_raw:.6f}",
            }
        rej, p_holm, _, _ = multipletests(raw_ps, alpha=0.05, method="holm")
        for k, hp, sig in zip(keys, p_holm, rej):
            out[k]["p_holm"] = round(float(hp), 6)
            out[k]["significant_holm_0.05"] = bool(sig)
        return out

    return {
        "n_time_blocks": int(n_blocks),
        "block_sec": float(block_sec),
        "n_bootstrap": int(n_bootstrap),
        "p_resolution_floor": round(p_floor, 6),
        "holm_family_size": int(len(family_members)),
        "holm_family_members": family_members,
        "pr_auc_comparisons": _summarize(obs_pr, d_pr),
        "mcc_comparisons": _summarize(obs_mcc, d_mcc),
        "val_tuned_f1_comparisons": _summarize(obs_f1, d_f1),
    }


def _eval_feature_matrix(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    rf_template: RandomForestClassifier,
    val_eval_fn: Callable,
    random_state: int = 42,
    benign_churn_mask: Optional[np.ndarray] = None,
    benign_churn_window_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate RF (default + val-tuned + MCC + normalized lift) + MitM-only retrieval P@1/P@3/MRR."""
    metrics = val_eval_fn(
        X_tr, y_tr, g_tr, X_te, y_te, rf_template=rf_template, is_group_split=True,
        random_state=random_state, return_probs=True,
    )
    probs = metrics.pop("_probs")
    preds_vt = metrics.pop("_preds_vt")
    metrics.pop("_clf", None)

    v6_m = compute_v5_binary_metrics(
        y_te,
        probs,
        threshold=metrics["val_threshold"],
        preds_override=preds_vt,
        benign_churn_mask=benign_churn_mask,
        benign_churn_window_ids=benign_churn_window_ids,
    )
    metrics.update(v6_m)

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


def run_stateful_layer2_experiment(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    data_stage4: PreparedData,
    rf_template: RandomForestClassifier,
    val_eval_fn: Callable,
    val_split_fn: Callable,
    random_state: int = 42,
    precomputed_sf_full: Optional[Tuple[pd.DataFrame, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run v6 Causal Streaming Stateful Experiment + 3-Variant Ablated Arpwatch / Host_Fanout_Rule on Stage 4 & 5."""
    sys_name = meta["system"]
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta.get("timestamps")
    session_ids = meta.get("session_ids")
    benign_churn_all = meta.get("benign_churn_mask")
    benign_churn_wids_all = meta.get("benign_churn_window_ids")
    benign_churn_te = benign_churn_all[data_stage4.test_idx] if benign_churn_all is not None else None
    benign_churn_wids_te = benign_churn_wids_all[data_stage4.test_idx] if benign_churn_wids_all is not None else None

    t_fe0 = time.perf_counter()
    if precomputed_sf_full is not None:
        sf_full_df, sf_info = precomputed_sf_full
    else:
        sf_full_df, sf_info = compute_causal_stateful_features_stream(
            raw_df, timestamps, window_sec=60.0, session_ids=session_ids
        )
    fe_sec = time.perf_counter() - t_fe0
    print(
        f"    [Task 5/{sys_name}] Causal streaming features ready in {fe_sec:.2f}s "
        f"({len(sf_info['features'])} features, provenance={meta.get('stateful_provenance', {}).get('category')}).",
        flush=True,
    )

    sf_train_df = sf_full_df.iloc[data_stage4.train_idx].reset_index(drop=True)
    sf_test_df = sf_full_df.iloc[data_stage4.test_idx].reset_index(drop=True)
    X_sf_tr = sf_train_df.values.astype(np.float32)
    X_sf_te = sf_test_df.values.astype(np.float32)

    raw_drop, ohe_pref = get_shortcut_spec(sys_name)
    data_stage5, dropped_s5 = drop_shortcut_columns_from_prepared(
        X_df, y, data_stage4, raw_drop_cols=raw_drop, ohe_drop_prefixes=ohe_pref, random_state=random_state
    )

    stateful_available = X_sf_tr.shape[1] > 0
    sf_proximity_s4 = compute_stateful_space_proximity(X_sf_tr, X_sf_te) if stateful_available else {"available": False}

    t_sf0 = time.perf_counter()
    if stateful_available:
        cached_stateful_res = _eval_feature_matrix(
            X_sf_tr, data_stage4.y_train, data_stage4.groups_train,
            X_sf_te, data_stage4.y_test,
            rf_template=rf_template, val_eval_fn=val_eval_fn,
            random_state=random_state,
            benign_churn_mask=benign_churn_te,
            benign_churn_window_ids=benign_churn_wids_te,
        )
        raw_tr_sub = raw_df.iloc[data_stage4.train_idx].reset_index(drop=True)
        raw_te_sub = raw_df.iloc[data_stage4.test_idx].reset_index(drop=True)
        v_tr, v_va = val_split_fn(
            X_sf_tr, data_stage4.y_train, data_stage4.groups_train, is_group_split=True, random_state=random_state
        )
        rule_variants_dict, primary_rule_name, _, _ = evaluate_rule_variants_for_system(
            sys_name=sys_name,
            raw_tr_df=raw_tr_sub.iloc[v_tr],
            sf_tr_df=sf_train_df.iloc[v_tr],
            y_tr=data_stage4.y_train[v_tr],
            raw_va_df=raw_tr_sub.iloc[v_va],
            sf_va_df=sf_train_df.iloc[v_va],
            y_va=data_stage4.y_train[v_va],
            raw_te_df=raw_te_sub,
            sf_te_df=sf_test_df,
            y_te=data_stage4.y_test,
            has_mac_ip=bool(sf_info.get("has_mac_ip", False)),
            has_ip=bool(sf_info.get("has_ip", False)),
            window_sec=60.0,
            benign_churn_mask=benign_churn_te,
            benign_churn_window_ids=benign_churn_wids_te,
            refit_on_full_train=True,
            raw_full_tr_df=raw_tr_sub,
            sf_full_tr_df=sf_train_df,
            y_full_tr=data_stage4.y_train,
        )
        cached_primary_rule = rule_variants_dict[primary_rule_name]
    else:
        cached_stateful_res = {"available": False, "note": "Identifier-free dataset (no raw IP/MAC/ARP columns)"}
        primary_rule_name = "NA_Identifier_Free"
        rule_variants_dict = {
            "primary_rule_name": primary_rule_name,
            primary_rule_name: {"rule_name": primary_rule_name, "available": False, "note": "Identifier-free dataset"},
        }
        cached_primary_rule = rule_variants_dict[primary_rule_name]

    print(
        f"    [Task 5/{sys_name}] Stateful-only RF + Rule variants ({primary_rule_name}) done in {time.perf_counter() - t_sf0:.2f}s.",
        flush=True,
    )

    def _run_stage_block(stage_prep: PreparedData, stage_tag: str) -> Dict[str, Any]:
        t_m0 = time.perf_counter()
        stateless_res = _eval_feature_matrix(
            stage_prep.X_train_raw, stage_prep.y_train, stage_prep.groups_train,
            stage_prep.X_test_raw, stage_prep.y_test,
            rf_template=rf_template, val_eval_fn=val_eval_fn,
            random_state=random_state,
            benign_churn_mask=benign_churn_te,
            benign_churn_window_ids=benign_churn_wids_te,
        )
        if stateful_available:
            X_comb_tr = np.hstack([stage_prep.X_train_raw, X_sf_tr])
            X_comb_te = np.hstack([stage_prep.X_test_raw, X_sf_te])
            combined_res = _eval_feature_matrix(
                X_comb_tr, stage_prep.y_train, stage_prep.groups_train,
                X_comb_te, stage_prep.y_test,
                rf_template=rf_template, val_eval_fn=val_eval_fn,
                random_state=random_state,
                benign_churn_mask=benign_churn_te,
                benign_churn_window_ids=benign_churn_wids_te,
            )
        else:
            combined_res = {"available": False, "note": "Identifier-free dataset"}

        print(
            f"    [Task 5/{sys_name}] {stage_tag} stateless & combined RF done in {time.perf_counter() - t_m0:.2f}s.",
            flush=True,
        )
        return {
            "clustering_feature_set": "stateless_standardized_features",
            "n_train": int(len(stage_prep.y_train)),
            "n_test": int(len(stage_prep.y_test)),
            "pi_train": round(float((stage_prep.y_train == 1).mean()), 4),
            "pi_test": round(float((stage_prep.y_test == 1).mean()), 4),
            "stateless_only": stateless_res,
            "stateful_only": cached_stateful_res,
            "stateless_plus_stateful": combined_res,
            "primary_rule_name": primary_rule_name,
            "primary_rule_baseline": cached_primary_rule,
            "rule_ablation_variants": rule_variants_dict,
        }

    return {
        "system": sys_name,
        "clustering_feature_set": "stateless_standardized_features",
        "stateful_available": stateful_available,
        "stateful_provenance": meta.get("stateful_provenance", {}),
        "stateful_engineering_metadata": sf_info,
        "stateful_space_nn_proximity_stage4": sf_proximity_s4,
        "timing_seconds": {"causal_feature_engineering": round(fe_sec, 4)},
        "stage5_shortcuts_dropped": dropped_s5,
        "stage4_eps_0_01": _run_stage_block(data_stage4, "Stage 4"),
        "stage5_shortcut_ablated": _run_stage_block(data_stage5, "Stage 5"),
    }


def run_time_purged_prequential_evaluation(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    sf_full_df: pd.DataFrame,
    sf_info: Dict[str, Any],
    rf_template: RandomForestClassifier,
    embargo_sec: float = 60.0,
    n_bootstrap: int = 5000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Task 2 (v6): Time-purged chronological 70/30 + 3-fold expanding-window prequential evaluation (embargo >= W=60s).

    Rules out temporal leakage on Systems B (timestamped) and D (stream-ordered) by training strictly on
    past traffic, purging a gap >= 60s, and testing strictly on future traffic with 60s block-bootstrap 95% CIs
    plus stateful feature-space nearest-neighbor proximity audit.
    """
    sys_name = meta["system"]
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta.get("timestamps")
    n = len(y)

    if timestamps is not None and len(timestamps) == n:
        ts_arr = np.asarray(timestamps, dtype=np.float64)
        span = float(np.nanmax(ts_arr) - np.nanmin(ts_arr))
        is_ms = span > 1e5
        embargo_units = float(embargo_sec * 1000.0) if is_ms else float(embargo_sec)
        order = np.argsort(ts_arr, kind="mergesort")
        ts_ord = ts_arr[order]
        ordering_mode = f"timestamp_sorted ({meta.get('timestamp_col')}, units={'ms' if is_ms else 'sec'})"
    else:
        # Stream-ordered fallback (embargo = 200 rows)
        order = np.arange(n, dtype=int)
        ts_ord = np.arange(n, dtype=np.float64)
        embargo_units = 200.0
        ordering_mode = "stream_row_ordered (embargo=200 rows)"

    df_clean, num_cols, cat_cols = clean_and_coerce_features(X_df)
    X_sf_all = sf_full_df.values.astype(np.float32)

    def _tune_thr(val_probs: np.ndarray, y_va: np.ndarray) -> float:
        grid = np.linspace(0.05, 0.95, 181)
        bt, bf = 0.50, -1.0
        for thr in grid:
            fv = float(f1_score(y_va, (val_probs >= thr).astype(int), zero_division=0))
            if fv > bf + 1e-12 or (abs(fv - bf) <= 1e-12 and abs(thr - 0.5) < abs(bt - 0.5)):
                bf, bt = fv, float(thr)
        return round(bt, 4)

    def _eval_chronological_window(
        tr_idx: np.ndarray,
        te_idx: np.ndarray,
        purged_count: int,
        run_boot: bool = True,
    ) -> Dict[str, Any]:
        # Internal chronological 80/20 validation fold inside train (with embargo!) for leak-free threshold tuning
        tr_ts = ts_arr[tr_idx] if timestamps is not None else np.arange(len(tr_idx), dtype=np.float64)
        val_cut_pos = int(round(len(tr_idx) * 0.80))
        t_val_cut = float(tr_ts[min(val_cut_pos, len(tr_idx) - 1)])
        v_tr_local = np.where(tr_ts <= t_val_cut)[0]
        v_va_local = np.where(tr_ts >= t_val_cut + embargo_units)[0]
        if len(v_tr_local) < 20 or len(v_va_local) < 20 or len(np.unique(y[tr_idx[v_tr_local]])) < 2 or len(np.unique(y[tr_idx[v_va_local]])) < 2:
            # Fallback chronological 80/20 inside train without extra gap if train window is short
            v_tr_local = np.arange(0, val_cut_pos)
            v_va_local = np.arange(val_cut_pos, len(tr_idx))
            if len(np.unique(y[tr_idx[v_va_local]])) < 2 or len(np.unique(y[tr_idx[v_tr_local]])) < 2:
                # Stratified fallback strictly inside train
                pos_l = np.where(y[tr_idx] == 1)[0]
                neg_l = np.where(y[tr_idx] == 0)[0]
                v_tr_local = np.sort(np.concatenate([pos_l[: max(1, int(0.8 * len(pos_l)))], neg_l[: max(1, int(0.8 * len(neg_l)))]]))
                v_va_local = np.setdiff1d(np.arange(len(tr_idx)), v_tr_local)

        dummy_groups = np.arange(n, dtype=int)
        prep = _fit_transform_on_indices(
            df_clean=df_clean, numeric_cols=num_cols, categorical_cols=cat_cols,
            y=y, train_idx=tr_idx, test_idx=te_idx, groups=dummy_groups,
            n_pca=16, random_state=random_state, split_mode="time_purged_embargo",
        )
        X_sf_tr = X_sf_all[tr_idx]
        X_sf_te = X_sf_all[te_idx]
        X_cb_tr = np.hstack([prep.X_train_raw, X_sf_tr])
        X_cb_te = np.hstack([prep.X_test_raw, X_sf_te])

        def _fit_eval(X_tr_m: np.ndarray, X_te_m: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
            m_v = clone(rf_template)
            m_v.fit(X_tr_m[v_tr_local], y[tr_idx[v_tr_local]])
            thr = _tune_thr(m_v.predict_proba(X_tr_m[v_va_local])[:, 1], y[tr_idx[v_va_local]])
            m_f = clone(rf_template)
            m_f.fit(X_tr_m, y[tr_idx])
            sc = m_f.predict_proba(X_te_m)[:, 1]
            pr = (sc >= thr).astype(int)
            return compute_v5_binary_metrics(y[te_idx], sc, threshold=thr, preds_override=pr), sc, pr

        m_sl, s_sl, p_sl = _fit_eval(prep.X_train_raw, prep.X_test_raw)
        m_sf, s_sf, p_sf = _fit_eval(X_sf_tr, X_sf_te)
        m_cb, s_cb, p_cb = _fit_eval(X_cb_tr, X_cb_te)

        # Evaluate ablated rule baseline(s)
        raw_tr_sub = raw_df.iloc[tr_idx].reset_index(drop=True)
        raw_te_sub = raw_df.iloc[te_idx].reset_index(drop=True)
        sf_tr_sub = sf_full_df.iloc[tr_idx].reset_index(drop=True)
        sf_te_sub = sf_full_df.iloc[te_idx].reset_index(drop=True)
        rule_dict, primary_rule_name, s_rule, p_rule = evaluate_rule_variants_for_system(
            sys_name=sys_name,
            raw_tr_df=raw_tr_sub.iloc[v_tr_local],
            sf_tr_df=sf_tr_sub.iloc[v_tr_local],
            y_tr=y[tr_idx[v_tr_local]],
            raw_va_df=raw_tr_sub.iloc[v_va_local],
            sf_va_df=sf_tr_sub.iloc[v_va_local],
            y_va=y[tr_idx[v_va_local]],
            raw_te_df=raw_te_sub,
            sf_te_df=sf_te_sub,
            y_te=y[te_idx],
            has_mac_ip=bool(sf_info.get("has_mac_ip", False)),
            has_ip=bool(sf_info.get("has_ip", False)),
            window_sec=embargo_sec,
            refit_on_full_train=True,
            raw_full_tr_df=raw_tr_sub,
            sf_full_tr_df=sf_tr_sub,
            y_full_tr=y[tr_idx],
        )

        # Nearest-neighbor proximity in standardized stateful feature space
        sf_prox = compute_stateful_space_proximity(X_sf_tr, X_sf_te)

        out: Dict[str, Any] = {
            "n_train": int(len(tr_idx)),
            "n_purged_embargo": int(purged_count),
            "n_test": int(len(te_idx)),
            "pi_train": round(float((y[tr_idx] == 1).mean()), 4),
            "pi_test": round(float((y[te_idx] == 1).mean()), 4),
            "embargo_sec": float(embargo_sec),
            "stateful_space_nn_proximity": sf_prox,
            "stateless_only": m_sl,
            "stateful_only": m_sf,
            "combined_rf": m_cb,
            "primary_rule_name": primary_rule_name,
            "rule_ablation_variants": rule_dict,
        }

        if run_boot and len(np.unique(y[te_idx])) == 2:
            model_sc = {
                "Combined RF": s_cb,
                "Stateful-Only RF": s_sf,
                "Stateless-Only RF": s_sl,
            }
            model_pr = {
                "Combined RF": p_cb,
                "Stateful-Only RF": p_sf,
                "Stateless-Only RF": p_sl,
            }
            pairs: List[Tuple[str, str]] = [
                ("Combined RF", "Stateless-Only RF"),
                ("Stateful-Only RF", "Stateless-Only RF"),
                ("Combined RF", "Stateful-Only RF"),
            ]
            if s_rule is not None and p_rule is not None:
                model_sc[primary_rule_name] = s_rule
                model_pr[primary_rule_name] = p_rule
                pairs.extend(
                    [
                        ("Combined RF", primary_rule_name),
                        ("Stateful-Only RF", primary_rule_name),
                    ]
                )
            ts_te = ts_arr[te_idx] if timestamps is not None else np.arange(len(te_idx), dtype=np.float64)
            out["block_bootstrap_60s"] = block_bootstrap_60s_compare(
                y_test=y[te_idx],
                timestamps_test=ts_te,
                model_scores=model_sc,
                model_preds=model_pr,
                pairs=pairs,
                block_sec=60.0,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
        return out

    # 1. Chronological 70/30 Train-on-Past / Test-on-Future with Embargo >= 60s
    chosen_cut = None
    for frac in (0.70, 0.65, 0.75, 0.60, 0.55, 0.80, 0.50, 0.40, 0.85):
        cut_pos = int(round(n * frac))
        t_cut = float(ts_ord[min(cut_pos, n - 1)])
        tr_c = order[ts_ord <= t_cut]
        te_c = order[ts_ord >= t_cut + embargo_units]
        purged_c = int(((ts_ord > t_cut) & (ts_ord < t_cut + embargo_units)).sum())
        if len(tr_c) >= 100 and len(te_c) >= 100 and len(np.unique(y[tr_c])) == 2 and len(np.unique(y[te_c])) == 2:
            chosen_cut = (frac, tr_c, te_c, purged_c)
            break

    chrono_70_30: Dict[str, Any] = {}
    if chosen_cut is not None:
        frac, tr_c, te_c, purged_c = chosen_cut
        chrono_70_30 = _eval_chronological_window(tr_c, te_c, purged_c, run_boot=True)
        chrono_70_30["cut_fraction"] = float(frac)
    else:
        chrono_70_30 = {
            "available": False,
            "note": "No chronological split point with embargo>=60s contained both classes in both past and future.",
        }

    # 2. 3-Fold Expanding-Window Prequential Evaluation (each fold separated by Embargo >= 60s)
    # Build 3 expanding windows on the time-ordered stream: (train_end_frac, test_end_frac)
    preq_folds: List[Dict[str, Any]] = []
    # Find spans where positive class exists so folds are meaningful
    fold_specs = [(0.40, 0.60), (0.60, 0.80), (0.80, 1.00)]
    for fold_i, (tr_end_f, te_end_f) in enumerate(fold_specs, start=1):
        tr_pos = int(round(n * tr_end_f))
        te_end_pos = min(n - 1, int(round(n * te_end_f)) - 1)
        t_tr_end = float(ts_ord[min(tr_pos, n - 1)])
        t_te_end = float(ts_ord[te_end_pos])
        tr_f = order[ts_ord <= t_tr_end]
        purged_f = int(((ts_ord > t_tr_end) & (ts_ord < t_tr_end + embargo_units)).sum())
        te_f = order[(ts_ord >= t_tr_end + embargo_units) & (ts_ord <= t_te_end)]
        if len(tr_f) >= 50 and len(te_f) >= 50 and len(np.unique(y[tr_f])) == 2 and len(np.unique(y[te_f])) == 2:
            f_res = _eval_chronological_window(tr_f, te_f, purged_f, run_boot=True)
            f_res["fold"] = fold_i
            f_res["window_spec"] = f"Train [0..{int(tr_end_f*100)}%] -> Embargo {embargo_sec}s -> Test [{int(tr_end_f*100)}%+emb..{int(te_end_f*100)}%]"
            preq_folds.append(f_res)
        else:
            preq_folds.append(
                {
                    "fold": fold_i,
                    "window_spec": f"Train [0..{int(tr_end_f*100)}%] -> Embargo {embargo_sec}s -> Test [{int(tr_end_f*100)}%+emb..{int(te_end_f*100)}%]",
                    "skipped_single_class": True,
                    "n_train": int(len(tr_f)),
                    "n_purged_embargo": int(purged_f),
                    "n_test": int(len(te_f)),
                    "pi_train": round(float(y[tr_f].mean()), 4) if len(tr_f) else None,
                    "pi_test": round(float(y[te_f].mean()), 4) if len(te_f) else None,
                }
            )

    # Aggregate mean +/- SD across valid prequential folds
    valid_folds = [f for f in preq_folds if not f.get("skipped_single_class")]
    preq_summary: Dict[str, Any] = {"n_valid_folds": len(valid_folds), "n_total_folds": len(preq_folds)}
    if valid_folds:
        for mk in ("stateless_only", "stateful_only", "combined_rf"):
            preq_summary[mk] = {}
            for metric_name in ("pr_auc", "normalized_lift", "mcc", "f1_val_tuned"):
                vals = [f[mk][metric_name] for f in valid_folds if f[mk].get(metric_name) is not None]
                if vals:
                    preq_summary[mk][metric_name] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                    }

    return {
        "system": sys_name,
        "ordering_mode": ordering_mode,
        "embargo_sec": float(embargo_sec),
        "chronological_70_30_embargo": chrono_70_30,
        "expanding_window_3fold_prequential": {
            "summary": preq_summary,
            "folds": preq_folds,
        },
    }


def run_planted_shortcut_synthetic_audit(
    val_eval_fn: Callable,
    n_flows: int = 10_000,
    attack_ratio: float = 0.20,
    flows_per_burst: int = 40,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Controlled 10,000-flow synthetic validation of Stages 1-4 with planted shortcut & genuine signal."""
    rng = np.random.default_rng(random_state)
    n_bursts = n_flows // flows_per_burst
    n_attack_bursts = int(round(n_bursts * attack_ratio))
    n_benign_bursts = n_bursts - n_attack_bursts

    burst_labels = np.array([1] * n_attack_bursts + [0] * n_benign_bursts, dtype=int)
    rng.shuffle(burst_labels)

    n_short, n_sig = 6, 6
    shortcut_rows = np.zeros((n_flows, n_short), dtype=np.float32)
    signal_rows = np.zeros((n_flows, n_sig), dtype=np.float32)
    y = np.zeros(n_flows, dtype=int)
    session_ids = np.zeros(n_flows, dtype=int)

    for b in range(n_bursts):
        s, e = b * flows_per_burst, (b + 1) * flows_per_burst
        lbl = int(burst_labels[b])
        y[s:e] = lbl
        session_ids[s:e] = b

        burst_shortcut_center = rng.normal(loc=0.0, scale=3.0, size=n_short)
        sig_shift = np.array([1.4, 1.3, 1.2, 1.1, 0.9, 0.8]) if lbl == 1 else np.zeros(n_sig)
        burst_sig_center = rng.normal(loc=sig_shift, scale=0.85, size=n_sig)

        n_exact = int(flows_per_burst * 0.30)
        n_jitter = flows_per_burst - n_exact
        shortcut_rows[s : s + n_exact] = burst_shortcut_center
        shortcut_rows[s + n_exact : e] = burst_shortcut_center + rng.normal(0.0, 5e-4, size=(n_jitter, n_short))
        signal_rows[s : s + n_exact] = burst_sig_center
        signal_rows[s + n_exact : e] = burst_sig_center + rng.normal(0.0, 5e-4, size=(n_jitter, n_sig))

    df_short = pd.DataFrame(shortcut_rows, columns=[f"shortcut_{j}" for j in range(n_short)])
    df_sig = pd.DataFrame(signal_rows, columns=[f"genuine_signal_{j}" for j in range(n_sig)])
    df_both = pd.concat([df_short, df_sig], axis=1)
    host_id_col = [f"10.{(b // 250) % 255}.{b % 255}.1" for b in session_ids]

    rf_tmpl = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=2 if os.name == "nt" else -1,
    )

    results: Dict[str, Any] = {
        "benchmark_spec": {
            "n_flows": int(n_flows),
            "attack_prevalence": float(y.mean()),
            "n_sessions_bursts": int(n_bursts),
            "flows_per_burst": int(flows_per_burst),
            "stage4_eps": 0.01,
        },
        "regimes": {},
    }

    for regime_name, df_feat in [
        ("shortcut_only", df_short),
        ("genuine_signal_only", df_sig),
        ("combined_shortcut_and_signal", df_both),
    ]:
        df_unstripped = df_feat.copy()
        df_unstripped["burst_host_ip"] = host_id_col
        stages_out: Dict[str, Any] = {}

        d1 = random_split_and_transform(df_unstripped, y, test_size=0.30, coerce_numeric=False, random_state=random_state)
        stages_out["stage1_naive_random"] = val_eval_fn(
            d1.X_train_raw, d1.y_train, d1.groups_train, d1.X_test_raw, d1.y_test,
            rf_template=rf_tmpl, is_group_split=False, random_state=random_state,
        )
        d2 = random_split_and_transform(df_feat, y, test_size=0.30, coerce_numeric=True, random_state=random_state)
        stages_out["stage2_stripped_random"] = val_eval_fn(
            d2.X_train_raw, d2.y_train, d2.groups_train, d2.X_test_raw, d2.y_test,
            rf_template=rf_tmpl, is_group_split=False, random_state=random_state,
        )
        d3 = group_aware_split_and_transform(df_feat, y, test_size=0.30, dedup_mode="exact", random_state=random_state)
        stages_out["stage3_exact_group"] = val_eval_fn(
            d3.X_train_raw, d3.y_train, d3.groups_train, d3.X_test_raw, d3.y_test,
            rf_template=rf_tmpl, is_group_split=True, random_state=random_state,
        )
        d4 = group_aware_split_and_transform(df_feat, y, test_size=0.30, dedup_mode="epsilon", eps=0.01, random_state=random_state)
        stages_out["stage4_distance_eps_0_01"] = val_eval_fn(
            d4.X_train_raw, d4.y_train, d4.groups_train, d4.X_test_raw, d4.y_test,
            rf_template=rf_tmpl, is_group_split=True, random_state=random_state,
        )
        results["regimes"][regime_name] = stages_out

    return results
