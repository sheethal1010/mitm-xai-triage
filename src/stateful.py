"""v5 Causal Streaming Stateful Features, Real Learned Binding-Table Arpwatch, & Planted-Shortcut Audit."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data_loader import get_shortcut_spec
from .preprocess import (
    PreparedData,
    drop_shortcut_columns_from_prepared,
    group_aware_split_and_transform,
    random_split_and_transform,
)
from .retrieval import evaluate_retrieval


def compute_v5_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
    preds_override: Optional[np.ndarray] = None,
    benign_churn_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute standardized v5 metrics: PR-AUC, raw/normalized lift, MCC, val-tuned F1, trivial F1."""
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
            out["benign_garp_churn_rows"] = int(cm.sum())
            out["benign_garp_churn_fpr"] = round(float(preds[cm].mean()), 4)
        else:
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
        # Detect milliseconds vs seconds cleanly (e.g. CIC MitM ms timestamps span > 1e5)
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
    """Compute causal rolling-window stateful features on the full time-ordered stream BEFORE splitting.

    If `session_ids` is provided (e.g., System E), resets state cleanly per session so each
    session is processed strictly causally without cross-session leakage.
    """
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


# Keep backward-compatible alias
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
    """Real stateful binding-table Arpwatch baseline with validation-tuned alert threshold.

    Learns canonical (IP -> primary MAC) bindings and benign ARP/DNS/host baselines strictly from
    training benign traffic, scores test packets causally on the stream (binding conflicts,
    gratuitous/unsolicited ARP bursts, DNS response anomalies), and tunes its alert threshold
    strictly on a held-out validation fold/session (NEVER on test).
    """

    def __init__(self, window_sec: float = 60.0):
        self.window_sec = float(window_sec)
        self.learned_ip_to_mac: Dict[str, str] = {}
        self.learned_mac_to_ips: Dict[str, set] = {}
        self.benign_burst_mean: float = 1.0
        self.benign_burst_std: float = 1.0
        self.benign_fanout_mean: float = 1.0
        self.benign_fanout_std: float = 1.0
        self.threshold: float = 1.0
        self.mode: str = "binding_table_l2"
        self.has_mac_ip: bool = False
        self.has_arp: bool = False
        self.has_dns: bool = False

    def fit_bindings(
        self,
        raw_train_df: pd.DataFrame,
        y_train: np.ndarray,
        sf_train_df: pd.DataFrame,
    ) -> "RealArpwatchBaseline":
        """Learn (IP -> primary MAC) binding table & benign rates strictly from benign training rows."""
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

        if self.has_mac_ip and len(df_b) > 0:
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
            self.mode = "learned_l2_binding_table+garp+dns"
        elif self.has_arp:
            self.mode = "arp_burst_asymmetry_table"
        else:
            self.mode = "host_ip_fanout_baseline"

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
        """Compute continuous Arpwatch anomaly score causally per packet using learned bindings + rolling state."""
        n = len(raw_df)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        score = np.zeros(n, dtype=np.float64)

        # 1. Learned (IP -> MAC) binding table conflicts + live MAC-IP churn
        if self.has_mac_ip:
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

        # 2. Unsolicited / gratuitous ARP bursts
        if self.has_arp and "sf_arp_packet_burst_win" in sf_df.columns:
            grat_r = sf_df["sf_gratuitous_arp_rate_win"].values.astype(np.float64)
            rep_r = sf_df["sf_arp_reply_ratio_win"].values.astype(np.float64)
            burst = sf_df["sf_arp_packet_burst_win"].values.astype(np.float64)
            # Moderate weight so isolated benign GARP churn stays below sustained spoof bursts
            score += 0.6 * grat_r * np.log1p(burst) + 0.5 * rep_r * np.log1p(burst)

        # 3. DNS response anomaly indicator (when DNS response columns exist)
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

        # 4. Fallback for IP-only datasets (e.g. System D ToN-IoT without L2 MAC/ARP)
        if not self.has_mac_ip and not self.has_arp:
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
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        scores = self.score_stream(raw_test_df, sf_test_df)
        preds = (scores >= self.threshold).astype(int)
        metrics = compute_v5_binary_metrics(
            y_test, scores, threshold=self.threshold, preds_override=preds, benign_churn_mask=benign_churn_mask
        )
        metrics["arpwatch_mode"] = self.mode
        metrics["learned_bindings_count"] = int(len(self.learned_ip_to_mac))
        return metrics, scores, preds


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
) -> Dict[str, Any]:
    """Evaluate RF (default + val-tuned + MCC + normalized lift) + MitM-only retrieval P@1/P@3/MRR."""
    metrics = val_eval_fn(
        X_tr, y_tr, g_tr, X_te, y_te, rf_template=rf_template, is_group_split=True,
        random_state=random_state, return_probs=True,
    )
    probs = metrics.pop("_probs")
    preds_vt = metrics.pop("_preds_vt")
    metrics.pop("_clf", None)

    v5_m = compute_v5_binary_metrics(
        y_te, probs, threshold=metrics["val_threshold"], preds_override=preds_vt,
        benign_churn_mask=benign_churn_mask,
    )
    metrics.update(v5_m)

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
    """Run v5 Causal Streaming Stateful Experiment + Real Learned Binding-Table Arpwatch on Stage 4 & 5."""
    sys_name = meta["system"]
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta.get("timestamps")
    session_ids = meta.get("session_ids")
    benign_churn_all = meta.get("benign_churn_mask")
    benign_churn_te = benign_churn_all[data_stage4.test_idx] if benign_churn_all is not None else None

    t_fe0 = time.perf_counter()
    if precomputed_sf_full is not None:
        sf_full_df, sf_info = precomputed_sf_full
    else:
        print(
            f"    [Task 5/{sys_name}] Computing CAUSAL streaming stateful features on full stream (n={len(raw_df)})...",
            flush=True,
        )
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

    t_sf0 = time.perf_counter()
    if stateful_available:
        cached_stateful_res = _eval_feature_matrix(
            X_sf_tr, data_stage4.y_train, data_stage4.groups_train,
            X_sf_te, data_stage4.y_test,
            rf_template=rf_template, val_eval_fn=val_eval_fn,
            random_state=random_state, benign_churn_mask=benign_churn_te,
        )

        # Fit Real Learned Binding-Table Arpwatch strictly on internal train fold, tune threshold on internal val fold
        raw_tr_sub = raw_df.iloc[data_stage4.train_idx].reset_index(drop=True)
        raw_te_sub = raw_df.iloc[data_stage4.test_idx].reset_index(drop=True)
        v_tr, v_va = val_split_fn(
            X_sf_tr, data_stage4.y_train, data_stage4.groups_train, is_group_split=True, random_state=random_state
        )
        arp = RealArpwatchBaseline(window_sec=60.0)
        arp.fit_bindings(raw_tr_sub.iloc[v_tr], data_stage4.y_train[v_tr], sf_train_df.iloc[v_tr])
        arp.tune_threshold(raw_tr_sub.iloc[v_va], sf_train_df.iloc[v_va], data_stage4.y_train[v_va])
        # Refit binding table on full benign training split (keeping validation-tuned threshold!)
        arp.fit_bindings(raw_tr_sub, data_stage4.y_train, sf_train_df)
        cached_rule_res, _, _ = arp.evaluate(raw_te_sub, sf_test_df, data_stage4.y_test, benign_churn_mask=benign_churn_te)
    else:
        cached_stateful_res = {"available": False, "note": "Identifier-free dataset (no raw IP/MAC/ARP columns)"}
        cached_rule_res = {"available": False, "note": "Identifier-free dataset (no raw IP/MAC/ARP columns)"}

    print(
        f"    [Task 5/{sys_name}] Stateful-only RF + Real Arpwatch done in {time.perf_counter() - t_sf0:.2f}s "
        f"(available={stateful_available}).",
        flush=True,
    )

    def _run_stage_block(stage_prep: PreparedData, stage_tag: str) -> Dict[str, Any]:
        t_m0 = time.perf_counter()
        stateless_res = _eval_feature_matrix(
            stage_prep.X_train_raw, stage_prep.y_train, stage_prep.groups_train,
            stage_prep.X_test_raw, stage_prep.y_test,
            rf_template=rf_template, val_eval_fn=val_eval_fn,
            random_state=random_state, benign_churn_mask=benign_churn_te,
        )
        if stateful_available:
            X_comb_tr = np.hstack([stage_prep.X_train_raw, X_sf_tr])
            X_comb_te = np.hstack([stage_prep.X_test_raw, X_sf_te])
            combined_res = _eval_feature_matrix(
                X_comb_tr, stage_prep.y_train, stage_prep.groups_train,
                X_comb_te, stage_prep.y_test,
                rf_template=rf_template, val_eval_fn=val_eval_fn,
                random_state=random_state, benign_churn_mask=benign_churn_te,
            )
        else:
            combined_res = {"available": False, "note": "Identifier-free dataset"}

        print(
            f"    [Task 5/{sys_name}] {stage_tag} stateless & combined RF done in {time.perf_counter() - t_m0:.2f}s.",
            flush=True,
        )
        return {
            "n_train": int(len(stage_prep.y_train)),
            "n_test": int(len(stage_prep.y_test)),
            "pi_train": round(float((stage_prep.y_train == 1).mean()), 4),
            "pi_test": round(float((stage_prep.y_test == 1).mean()), 4),
            "stateless_only": stateless_res,
            "stateful_only": cached_stateful_res,
            "stateless_plus_stateful": combined_res,
            "real_arpwatch_baseline": cached_rule_res,
        }

    return {
        "system": sys_name,
        "stateful_available": stateful_available,
        "stateful_provenance": meta.get("stateful_provenance", {}),
        "stateful_engineering_metadata": sf_info,
        "timing_seconds": {"causal_feature_engineering": round(fe_sec, 4)},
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
        n_estimators=100, max_depth=15, class_weight="balanced", random_state=random_state, n_jobs=-1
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
        m3 = val_eval_fn(
            d3.X_train_raw, d3.y_train, d3.groups_train, d3.X_test_raw, d3.y_test,
            rf_template=rf_tmpl, is_group_split=True, random_state=random_state,
        )
        m3["unique_groups"] = d3.n_unique_groups
        stages_out["stage3_exact_group"] = m3

        d4 = group_aware_split_and_transform(df_feat, y, test_size=0.30, dedup_mode="epsilon", eps=0.01, random_state=random_state)
        m4 = val_eval_fn(
            d4.X_train_raw, d4.y_train, d4.groups_train, d4.X_test_raw, d4.y_test,
            rf_template=rf_tmpl, is_group_split=True, random_state=random_state,
        )
        m4["unique_groups"] = d4.n_unique_groups
        stages_out["stage4_distance_eps_0_01"] = m4
        results["regimes"][regime_name] = stages_out

    return results
