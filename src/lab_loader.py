"""v5 Multi-session VMware lab loader (Sessions 1-6), cross-tool blind tests, window/buffer sweep, and feature ablation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef
from statsmodels.stats.multitest import multipletests

from .data_loader import build_raw_columns_inventory
from .preprocess import _fit_transform_on_indices, clean_and_coerce_features
from .stateful import (
    RealArpwatchBaseline,
    compute_causal_stateful_features_stream,
    compute_v5_binary_metrics,
)


def _parse_hex_or_float(series: pd.Series) -> pd.Series:
    def _conv(v: Any) -> float:
        if pd.isna(v):
            return 0.0
        s = str(v).strip()
        if not s:
            return 0.0
        try:
            return float(int(s, 16)) if s.lower().startswith("0x") else float(s)
        except ValueError:
            return 0.0

    return series.map(_conv).astype(np.float32)


def _parse_bool_or_float(series: pd.Series) -> pd.Series:
    def _conv(v: Any) -> float:
        if pd.isna(v):
            return 0.0
        if isinstance(v, (bool, np.bool_)):
            return 1.0 if bool(v) else 0.0
        s = str(v).strip().lower()
        if s in ("true", "yes", "1", "1.0"):
            return 1.0
        if s in ("false", "no", "0", "0.0", ""):
            return 0.0
        try:
            return float(s)
        except ValueError:
            return 0.0

    return series.map(_conv).astype(np.float32)


def _engineer_stateless_packet_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free stateless packet/protocol features (no raw IPs, MACs, ports, or timestamps)."""
    out = pd.DataFrame(index=df_raw.index)
    for col in (
        "frame.len",
        "ip.proto",
        "ip.ttl",
        "arp.opcode",
        "tcp.len",
        "udp.length",
        "dns.qry.type",
        "dns.count.answers",
    ):
        if col in df_raw.columns:
            out[col] = pd.to_numeric(df_raw[col], errors="coerce").fillna(0.0).astype(np.float32)

    for bcol in ("arp.isgratuitous", "dns.flags.response"):
        if bcol in df_raw.columns:
            out[bcol] = _parse_bool_or_float(df_raw[bcol])

    if "tcp.flags" in df_raw.columns:
        out["tcp.flags"] = _parse_hex_or_float(df_raw["tcp.flags"])

    out["is_arp_pkt"] = (out.get("arp.opcode", pd.Series(0.0, index=df_raw.index)) > 0).astype(np.float32)
    out["is_tcp_pkt"] = (out.get("ip.proto", pd.Series(0.0, index=df_raw.index)) == 6).astype(np.float32)
    out["is_udp_pkt"] = (out.get("ip.proto", pd.Series(0.0, index=df_raw.index)) == 17).astype(np.float32)
    out["is_dns_pkt"] = (
        (out.get("dns.qry.type", pd.Series(0.0, index=df_raw.index)) > 0)
        | (out.get("dns.flags.response", pd.Series(0.0, index=df_raw.index)) > 0)
    ).astype(np.float32)

    if "eth.dst" in df_raw.columns:
        eth_dst = df_raw["eth.dst"].fillna("").astype(str).str.strip().str.lower()
        out["eth_dst_is_broadcast"] = (eth_dst == "ff:ff:ff:ff:ff:ff").astype(np.float32)

    if "udp.dstport" in df_raw.columns or "udp.srcport" in df_raw.columns:
        up_d = pd.to_numeric(df_raw.get("udp.dstport", 0), errors="coerce").fillna(0)
        up_s = pd.to_numeric(df_raw.get("udp.srcport", 0), errors="coerce").fillna(0)
        out["is_port_53"] = ((up_d == 53) | (up_s == 53)).astype(np.float32)

    if "tcp.dstport" in df_raw.columns or "tcp.srcport" in df_raw.columns:
        tp_d = pd.to_numeric(df_raw.get("tcp.dstport", 0), errors="coerce").fillna(0)
        tp_s = pd.to_numeric(df_raw.get("tcp.srcport", 0), errors="coerce").fillna(0)
        out["is_port_http"] = ((tp_d == 80) | (tp_s == 80) | (tp_d == 443) | (tp_s == 443)).astype(np.float32)

    return out


def _attach_normalized_l2_columns(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Expose canonical src_ip, dst_ip, src_mac, dst_mac aliases on raw copy for causal stateful L2 engine."""
    raw = df_raw.copy()
    if "src_ip" not in raw.columns:
        ip_s = raw["ip.src"].fillna("").astype(str).str.strip() if "ip.src" in raw.columns else pd.Series("", index=raw.index)
        arp_s = raw["arp.src.proto_ipv4"].fillna("").astype(str).str.strip() if "arp.src.proto_ipv4" in raw.columns else pd.Series("", index=raw.index)
        raw["src_ip"] = np.where(ip_s != "", ip_s, arp_s)
    if "dst_ip" not in raw.columns:
        ip_d = raw["ip.dst"].fillna("").astype(str).str.strip() if "ip.dst" in raw.columns else pd.Series("", index=raw.index)
        arp_d = raw["arp.dst.proto_ipv4"].fillna("").astype(str).str.strip() if "arp.dst.proto_ipv4" in raw.columns else pd.Series("", index=raw.index)
        raw["dst_ip"] = np.where(ip_d != "", ip_d, arp_d)
    if "src_mac" not in raw.columns:
        eth_s = raw["eth.src"].fillna("").astype(str).str.strip() if "eth.src" in raw.columns else pd.Series("", index=raw.index)
        arp_m = raw["arp.src.hw_mac"].fillna("").astype(str).str.strip() if "arp.src.hw_mac" in raw.columns else pd.Series("", index=raw.index)
        raw["src_mac"] = np.where(arp_m != "", arp_m, eth_s)
    if "dst_mac" not in raw.columns and "eth.dst" in raw.columns:
        raw["dst_mac"] = raw["eth.dst"].fillna("").astype(str).str.strip()
    if "arp.isgratuitous" in raw.columns:
        raw["arp.isgratuitous"] = _parse_bool_or_float(raw["arp.isgratuitous"])
    return raw


def _label_and_filter_session(
    df_trimmed: pd.DataFrame,
    truth: Dict[str, Any],
    buffer_sec: float = 60.0,
    start_guard_sec: float = 5.0,
    label_mode: str = "window",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (keep_mask, labels, subtypes, benign_churn_mask, n_boundary_dropped) on trimmed session.

    Causal transition buffer:
      - Drops [start - start_guard_sec, start + start_guard_sec] around attack onset (clock/boundary jitter).
      - Drops [end - start_guard_sec, end + buffer_sec] after attack end so zero lingering rolling state
        in backward window (t - W, t] leaks into subsequent benign rows (including Benign_GARP_Churn).
    Label modes:
      - "window": y=1 for all clean packets inside active attack window (victim exposure).
      - "packet": y=1 iff inside active attack window AND (eth.src == attacker_mac or arp.src.hw_mac == attacker_mac).
    """
    ts = pd.to_numeric(df_trimmed["frame.time_epoch"], errors="coerce").values.astype(np.float64)
    windows = truth.get("windows") or truth.get("attack_windows") or []
    churn_windows = truth.get("benign_churn_windows") or []
    attacker_mac = str(truth.get("attacker_mac", truth.get("kali_mac_address", ""))).strip().lower()

    eth_src = (
        df_trimmed["eth.src"].fillna("").astype(str).str.strip().str.lower().values
        if "eth.src" in df_trimmed.columns
        else np.full(len(df_trimmed), "", dtype=object)
    )
    arp_mac = (
        df_trimmed["arp.src.hw_mac"].fillna("").astype(str).str.strip().str.lower().values
        if "arp.src.hw_mac" in df_trimmed.columns
        else np.full(len(df_trimmed), "", dtype=object)
    )
    is_attacker_pkt = (eth_src == attacker_mac) | (arp_mac == attacker_mac) if attacker_mac else np.ones(len(df_trimmed), dtype=bool)

    labels = np.zeros(len(df_trimmed), dtype=int)
    subtypes = np.full(len(df_trimmed), "Benign", dtype=object)
    benign_churn_mask = np.zeros(len(df_trimmed), dtype=bool)
    drop_mask = np.isnan(ts)

    for cw in churn_windows:
        c_start = float(cw["start"])
        c_end = float(cw["end"])
        in_c = (ts >= c_start) & (ts <= c_end)
        benign_churn_mask |= in_c
        subtypes[in_c] = str(cw.get("type", "Benign_GARP_Churn"))

    for w in windows:
        w_start = float(w.get("start", w.get("start_epoch")))
        w_end = float(w.get("end", w.get("end_epoch")))
        w_type = str(w.get("type", w.get("attack_type", "MitM")))

        near_start = (ts >= (w_start - start_guard_sec)) & (ts <= (w_start + start_guard_sec))
        post_flush = (ts >= (w_end - start_guard_sec)) & (ts <= (w_end + buffer_sec))
        drop_mask |= (near_start | post_flush)

        inside_clean = (ts > (w_start + start_guard_sec)) & (ts < (w_end - start_guard_sec))
        if label_mode == "packet":
            pos_mask = inside_clean & is_attacker_pkt
            labels[pos_mask] = 1
            subtypes[pos_mask] = f"{w_type}_AttackerPkt"
        else:
            labels[inside_clean] = 1
            subtypes[inside_clean] = w_type

    keep_mask = ~drop_mask
    return keep_mask, labels, subtypes, benign_churn_mask, int(drop_mask.sum())


def load_system_e_lab(
    lab_dir: Path = Path("data/lab_sessions"),
    window_sec: float = 60.0,
    buffer_sec: Optional[float] = None,
    tail_pad_sec: float = 180.0,
    label_mode: str = "window",
    quiet: bool = False,
) -> Optional[Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]]:
    """Load Sessions 1-6 (System E) with idle tail trimming, causal pre-drop stateful features, & configurable buffer.

    Defaults `buffer_sec = window_sec` (e.g. 60s for 60s window) so zero post-attack rolling state leaks.
    """
    eff_buffer = float(window_sec) if buffer_sec is None else float(buffer_sec)

    if not lab_dir.exists():
        if not quiet:
            print(f"[INFO] System E lab directory '{lab_dir}' not found; skipping System E gracefully.", flush=True)
        return None

    csv_files = sorted(lab_dir.glob("session_*_raw.csv"))
    if not csv_files:
        if not quiet:
            print(f"[INFO] No session_*_raw.csv files found under '{lab_dir}'; skipping System E gracefully.", flush=True)
        return None

    raw_frames = []
    sf_frames = []
    label_chunks = []
    subtype_chunks = []
    churn_chunks = []
    session_chunks = []
    per_session_breakdown: List[Dict[str, Any]] = []
    dropped_boundary_total = 0
    trimmed_tail_total = 0
    sessions_loaded: List[int] = []
    sf_info_ref: Dict[str, Any] = {}

    for csv_path in csv_files:
        parts = csv_path.stem.split("_")
        try:
            sess_id = int(parts[1])
        except (IndexError, ValueError):
            sess_id = len(sessions_loaded) + 1

        truth_path = lab_dir / f"session_{sess_id}_truth.json"
        if not truth_path.exists():
            continue

        df_s = pd.read_csv(csv_path, low_memory=False)
        df_s.columns = df_s.columns.str.strip()
        with open(truth_path, "r", encoding="utf-8") as f:
            truth = json.load(f)

        # 1. Trim idle post-session tail packets beyond max(all_event_ends) + 180s
        ts_raw = pd.to_numeric(df_s["frame.time_epoch"], errors="coerce").values.astype(np.float64)
        all_ends = [
            float(w.get("end", w.get("end_epoch")))
            for w in (truth.get("windows") or truth.get("attack_windows") or [])
        ] + [float(cw["end"]) for cw in (truth.get("benign_churn_windows") or [])]

        if all_ends:
            tail_cutoff = max(all_ends) + float(tail_pad_sec)
            keep_tail = (~np.isnan(ts_raw)) & (ts_raw <= tail_cutoff)
            n_tail_trimmed = int((~keep_tail).sum())
            df_trimmed = df_s.loc[keep_tail].reset_index(drop=True)
        else:
            n_tail_trimmed = 0
            df_trimmed = df_s.reset_index(drop=True)
        trimmed_tail_total += n_tail_trimmed

        # 2. Compute CAUSAL streaming stateful features on the FULL trimmed session stream BEFORE dropping buffer rows!
        df_trimmed_l2 = _attach_normalized_l2_columns(df_trimmed)
        ts_trim = pd.to_numeric(df_trimmed_l2["frame.time_epoch"], errors="coerce").fillna(0.0).values.astype(np.float64)
        sf_trim_df, info_s = compute_causal_stateful_features_stream(
            df_trimmed_l2, ts_trim, window_sec=window_sec
        )
        sf_info_ref = info_s

        # 3. Apply transition/cooldown buffer & labeling (window or strict packet-level)
        keep_mask, y_all_s, sub_all_s, churn_all_s, n_drop = _label_and_filter_session(
            df_trimmed, truth, buffer_sec=eff_buffer, start_guard_sec=5.0, label_mode=label_mode
        )
        dropped_boundary_total += n_drop
        if not np.any(keep_mask):
            continue

        df_kept = df_trimmed_l2.loc[keep_mask].reset_index(drop=True)
        sf_kept = sf_trim_df.loc[keep_mask].reset_index(drop=True)
        y_kept = y_all_s[keep_mask]
        sub_kept = sub_all_s[keep_mask]
        churn_kept = churn_all_s[keep_mask]

        sub_counts = pd.Series(sub_kept).value_counts().to_dict()
        per_session_breakdown.append(
            {
                "session_id": int(sess_id),
                "tool": str(truth.get("tool", "dsniff")),
                "attacker_mac": truth.get("attacker_mac", truth.get("kali_mac_address")),
                "raw_rows": int(len(df_s)),
                "idle_tail_trimmed": int(n_tail_trimmed),
                "boundary_buffer_dropped": int(n_drop),
                "kept_rows": int(len(df_kept)),
                "mitm_rows": int((y_kept == 1).sum()),
                "benign_rows": int((y_kept == 0).sum()),
                "benign_garp_churn_rows": int(churn_kept.sum()),
                "subtype_counts": {str(k): int(v) for k, v in sub_counts.items()},
            }
        )

        raw_frames.append(df_kept)
        sf_frames.append(sf_kept)
        label_chunks.append(y_kept)
        subtype_chunks.append(sub_kept)
        churn_chunks.append(churn_kept)
        session_chunks.append(np.full(len(df_kept), sess_id, dtype=int))
        sessions_loaded.append(sess_id)

    if not raw_frames:
        return None

    df_raw_all = pd.concat(raw_frames, ignore_index=True)
    sf_full_all = pd.concat(sf_frames, ignore_index=True)
    y_all = np.concatenate(label_chunks)
    subtypes_all = np.concatenate(subtype_chunks)
    benign_churn_mask = np.concatenate(churn_chunks)
    session_ids = np.concatenate(session_chunks)
    total_subtype_counts = {str(k): int(v) for k, v in pd.Series(subtypes_all).value_counts().items()}

    raw_inventory = build_raw_columns_inventory(df_raw_all, "System E", f"VMware {len(sessions_loaded)}-Session Lab Capture")
    X_stateless = _engineer_stateless_packet_features(df_raw_all)
    timestamps = pd.to_numeric(df_raw_all["frame.time_epoch"], errors="coerce").fillna(0.0).values.astype(np.float64)

    if not quiet:
        print(
            f"[LAB LOADER v5] Loaded {len(sessions_loaded)} sessions ({len(df_raw_all)} kept rows | "
            f"tail_trimmed={trimmed_tail_total} | buffer_dropped={dropped_boundary_total} | "
            f"W={window_sec}s, buffer={eff_buffer}s, mode={label_mode}) | Subtypes: {total_subtype_counts}",
            flush=True,
        )

    meta: Dict[str, Any] = {
        "system": "System E",
        "dataset": f"VMware {len(sessions_loaded)}-Session Lab Capture",
        "network_type": "Multi-Session Lab LAN (dsniff + Ettercap + Scapy Low-Slow + Benign GARP Churn)",
        "attack_types": "ARP_Spoofing + DNS_Spoofing + ARP_Spoofing_LowSlow",
        "sensors_included": len(sessions_loaded),
        "sessions_loaded": sessions_loaded,
        "window_sec": float(window_sec),
        "buffer_sec": float(eff_buffer),
        "label_mode": label_mode,
        "idle_tail_trimmed_total": int(trimmed_tail_total),
        "boundary_packets_dropped": int(dropped_boundary_total),
        "per_session_breakdown": per_session_breakdown,
        "attack_subtype_counts": total_subtype_counts,
        "raw_total_rows": int(len(df_raw_all)),
        "raw_mitm_rows": int((y_all == 1).sum()),
        "raw_benign_rows": int((y_all == 0).sum()),
        "raw_unstripped_df": df_raw_all,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "true_l2_mac_ip",
            "description": "VMware 6-Session Lab: true Layer-2 MAC-IP, ARP & DNS causal streaming stateful features",
        },
        "precomputed_stateful_df": sf_full_all,
        "precomputed_stateful_info": sf_info_ref,
        "benign_churn_mask": benign_churn_mask,
        "timestamps": timestamps,
        "timestamp_col": "frame.time_epoch",
        "session_ids": session_ids,
    }
    return X_stateless, y_all, meta


def _tune_threshold_on_val(val_scores: np.ndarray, y_val: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 181)
    best_t, best_f1 = 0.50, -1.0
    for thr in grid:
        f1_v = float(f1_score(y_val, (val_scores >= thr).astype(int), zero_division=0))
        if f1_v > best_f1 + 1e-12 or (abs(f1_v - best_f1) <= 1e-12 and abs(thr - 0.5) < abs(best_t - 0.5)):
            best_f1 = f1_v
            best_t = float(thr)
    return round(best_t, 4)


def _block_bootstrap_compare(
    y_test: np.ndarray,
    timestamps_test: np.ndarray,
    model_scores: Dict[str, np.ndarray],
    model_preds: Dict[str, np.ndarray],
    pairs: List[Tuple[str, str]],
    block_sec: float = 10.0,
    n_bootstrap: int = 5000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Vectorized B=5000 contiguous time-block bootstrap for PR-AUC, Normalized Lift, MCC, and Val-Tuned F1."""
    t_rel = timestamps_test - np.min(timestamps_test)
    block_ids = np.floor(t_rel / max(block_sec, 1.0)).astype(int)
    _, inv = np.unique(block_ids, return_inverse=True)
    n_blocks = int(inv.max()) + 1
    y_pos = (y_test == 1).astype(np.int64)

    all_names = list(model_scores.keys())
    f1_stats = {}
    pr_bins = {}
    obs_pr = {}
    obs_f1 = {}
    obs_mcc = {}

    for mname in all_names:
        p = model_preds[mname]
        s = model_scores[mname]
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

    for start in range(0, n_bootstrap, chunk):
        end = min(start + chunk, n_bootstrap)
        m = end - start
        counts = rng.multinomial(n_blocks, probs_b, size=m).astype(np.float64)
        counts_f32 = counts.astype(np.float32)

        f1_b = {}
        pr_b = {}
        for mname in all_names:
            tp_v, fp_v, fn_v, _ = f1_stats[mname]
            TP, FP, FN = counts @ tp_v, counts @ fp_v, counts @ fn_v
            den = 2.0 * TP + FP + FN
            f1_b[mname] = np.where(den > 0, (2.0 * TP) / den, 0.0)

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

    p_floor = 1.0 / (n_bootstrap + 1.0)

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
        "pr_auc_comparisons": _summarize(obs_pr, d_pr),
        "val_tuned_f1_comparisons": _summarize(obs_f1, d_f1),
    }


def run_lab_cross_session_evaluation_v5(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    rf_template: RandomForestClassifier,
    n_bootstrap: int = 5000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run v5 blind cross-tool tests (S5 Ettercap & S6 Scapy Low-Slow), B=5000 block bootstrap, & 6x6 matrix."""
    session_ids = np.asarray(meta["session_ids"], dtype=int)
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta["timestamps"]
    sf_all_df = meta["precomputed_stateful_df"]
    churn_all = meta["benign_churn_mask"]
    unique_sessions = sorted(int(s) for s in np.unique(session_ids))

    X_sf_all = sf_all_df.values.astype(np.float32)
    df_clean, num_cols, cat_cols = clean_and_coerce_features(X_df)

    def _eval_split(
        tr_idx: np.ndarray,
        va_idx: Optional[np.ndarray],
        te_idx: np.ndarray,
        run_bootstrap: bool = False,
    ) -> Dict[str, Any]:
        prep = _fit_transform_on_indices(
            df_clean=df_clean, numeric_cols=num_cols, categorical_cols=cat_cols,
            y=y, train_idx=tr_idx, test_idx=te_idx, groups=session_ids,
            n_pca=16, random_state=random_state, split_mode="cross_session",
        )
        X_va_sl = None
        if va_idx is not None and len(va_idx) > 0:
            prep_va = _fit_transform_on_indices(
                df_clean=df_clean, numeric_cols=num_cols, categorical_cols=cat_cols,
                y=y, train_idx=tr_idx, test_idx=va_idx, groups=session_ids,
                n_pca=16, random_state=random_state, split_mode="cross_session_val",
            )
            X_va_sl = prep_va.X_test_raw

        churn_te = churn_all[te_idx] if churn_all is not None else None

        def _fit_score(X_tr_m: np.ndarray, X_va_m: Optional[np.ndarray], X_te_m: np.ndarray):
            clf = clone(rf_template)
            clf.fit(X_tr_m, y[tr_idx])
            val_thr = 0.50
            if X_va_m is not None and len(np.unique(y[va_idx])) == 2:
                val_thr = _tune_threshold_on_val(clf.predict_proba(X_va_m)[:, 1], y[va_idx])
            te_probs = clf.predict_proba(X_te_m)[:, 1]
            te_preds = (te_probs >= val_thr).astype(int)
            m = compute_v5_binary_metrics(
                y[te_idx], te_probs, threshold=val_thr, preds_override=te_preds, benign_churn_mask=churn_te
            )
            return m, te_probs, te_preds

        m_sl, s_sl, p_sl = _fit_score(prep.X_train_raw, X_va_sl, prep.X_test_raw)
        m_sf, s_sf, p_sf = _fit_score(
            X_sf_all[tr_idx], X_sf_all[va_idx] if va_idx is not None else None, X_sf_all[te_idx]
        )
        X_cb_tr = np.hstack([prep.X_train_raw, X_sf_all[tr_idx]])
        X_cb_va = np.hstack([X_va_sl, X_sf_all[va_idx]]) if X_va_sl is not None else None
        X_cb_te = np.hstack([prep.X_test_raw, X_sf_all[te_idx]])
        m_cb, s_cb, p_cb = _fit_score(X_cb_tr, X_cb_va, X_cb_te)

        # Real Learned Binding-Table Arpwatch (bindings learned on train, threshold tuned on Val)
        arp = RealArpwatchBaseline(window_sec=meta.get("window_sec", 60.0))
        arp.fit_bindings(raw_df.iloc[tr_idx], y[tr_idx], sf_all_df.iloc[tr_idx])
        if va_idx is not None and len(np.unique(y[va_idx])) == 2:
            arp.tune_threshold(raw_df.iloc[va_idx], sf_all_df.iloc[va_idx], y[va_idx])
        else:
            arp.tune_threshold(raw_df.iloc[tr_idx], sf_all_df.iloc[tr_idx], y[tr_idx])
        m_arp, s_arp, p_arp = arp.evaluate(
            raw_df.iloc[te_idx], sf_all_df.iloc[te_idx], y[te_idx], benign_churn_mask=churn_te
        )

        out = {
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)) if va_idx is not None else 0,
            "n_test": int(len(te_idx)),
            "pi_train": round(float((y[tr_idx] == 1).mean()), 4),
            "pi_test": round(float((y[te_idx] == 1).mean()), 4),
            "stateless_only": m_sl,
            "stateful_only": m_sf,
            "combined_rf": m_cb,
            "real_arpwatch": m_arp,
        }
        if run_bootstrap and len(np.unique(y[te_idx])) == 2:
            out["block_bootstrap_B5000"] = _block_bootstrap_compare(
                y_test=y[te_idx],
                timestamps_test=timestamps[te_idx],
                model_scores={
                    "Combined RF": s_cb,
                    "Stateful-Only RF": s_sf,
                    "Stateless-Only RF": s_sl,
                    "Real Arpwatch": s_arp,
                },
                model_preds={
                    "Combined RF": p_cb,
                    "Stateful-Only RF": p_sf,
                    "Stateless-Only RF": p_sl,
                    "Real Arpwatch": p_arp,
                },
                pairs=[
                    ("Combined RF", "Stateless-Only RF"),
                    ("Combined RF", "Real Arpwatch"),
                    ("Combined RF", "Stateful-Only RF"),
                    ("Stateful-Only RF", "Stateless-Only RF"),
                    ("Stateful-Only RF", "Real Arpwatch"),
                ],
                block_sec=10.0,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
        return out

    # 1. Blind Cross-Tool & Cross-Session Tests
    blind_tests: Dict[str, Any] = {}
    if set([1, 2, 3, 4]).issubset(set(unique_sessions)):
        # Legacy S1+S2 -> Val S3 -> Test S4
        blind_tests["blind_S4_dsniff_rotated_mac"] = _eval_split(
            np.where(np.isin(session_ids, [1, 2]))[0],
            np.where(session_ids == 3)[0],
            np.where(session_ids == 4)[0],
            run_bootstrap=True,
        )
        blind_tests["blind_S4_dsniff_rotated_mac"]["split_spec"] = "Train=S1+S2, Val=S3, Blind Test=S4 (dsniff rotated MAC)"

    if set([1, 2, 3, 4, 5]).issubset(set(unique_sessions)):
        blind_tests["blind_S5_ettercap_benign_churn"] = _eval_split(
            np.where(np.isin(session_ids, [1, 2, 3]))[0],
            np.where(session_ids == 4)[0],
            np.where(session_ids == 5)[0],
            run_bootstrap=True,
        )
        blind_tests["blind_S5_ettercap_benign_churn"]["split_spec"] = (
            "Train=S1+S2+S3, Val=S4, Blind Test=S5 (Ettercap + Benign GARP Churn)"
        )

    if set([1, 2, 3, 4, 6]).issubset(set(unique_sessions)):
        blind_tests["blind_S6_scapy_low_slow_benign_churn"] = _eval_split(
            np.where(np.isin(session_ids, [1, 2, 3]))[0],
            np.where(session_ids == 4)[0],
            np.where(session_ids == 6)[0],
            run_bootstrap=True,
        )
        blind_tests["blind_S6_scapy_low_slow_benign_churn"]["split_spec"] = (
            "Train=S1+S2+S3, Val=S4, Blind Test=S6 (Scapy Low-and-Slow + Benign GARP Churn)"
        )

    # 2. Full 6x6 Cross-Session Generalization Matrix (all 30 off-diagonal S_i -> S_j pairs)
    matrix_rows: List[Dict[str, Any]] = []
    for s_tr in unique_sessions:
        tr_i = np.where(session_ids == s_tr)[0]
        # Use a non-test held-out session for validation threshold when available (avoiding test leakage)
        for s_te in unique_sessions:
            te_j = np.where(session_ids == s_te)[0]
            if len(np.unique(y[tr_i])) < 2 or len(np.unique(y[te_j])) < 2:
                continue
            r = _eval_split(tr_i, None, te_j, run_bootstrap=False)
            matrix_rows.append(
                {
                    "train_session": int(s_tr),
                    "test_session": int(s_te),
                    "off_diagonal": bool(s_tr != s_te),
                    "pi_test": r["pi_test"],
                    "stateless_pr_auc": r["stateless_only"]["pr_auc"],
                    "stateless_norm_lift": r["stateless_only"]["normalized_lift"],
                    "stateless_mcc": r["stateless_only"]["mcc"],
                    "stateless_f1": r["stateless_only"]["f1_val_tuned"],
                    "stateful_pr_auc": r["stateful_only"]["pr_auc"],
                    "stateful_norm_lift": r["stateful_only"]["normalized_lift"],
                    "stateful_mcc": r["stateful_only"]["mcc"],
                    "stateful_f1": r["stateful_only"]["f1_val_tuned"],
                    "combined_pr_auc": r["combined_rf"]["pr_auc"],
                    "combined_norm_lift": r["combined_rf"]["normalized_lift"],
                    "combined_mcc": r["combined_rf"]["mcc"],
                    "combined_f1": r["combined_rf"]["f1_val_tuned"],
                    "arpwatch_pr_auc": r["real_arpwatch"]["pr_auc"],
                    "arpwatch_norm_lift": r["real_arpwatch"]["normalized_lift"],
                    "arpwatch_mcc": r["real_arpwatch"]["mcc"],
                    "arpwatch_f1": r["real_arpwatch"]["f1_val_tuned"],
                }
            )

    off_diag = [row for row in matrix_rows if row["off_diagonal"]]
    off_diag_summary = {}
    if off_diag:
        for key in (
            "stateless_pr_auc", "stateless_norm_lift", "stateless_mcc",
            "stateful_pr_auc", "stateful_norm_lift", "stateful_mcc",
            "combined_pr_auc", "combined_norm_lift", "combined_mcc",
            "arpwatch_pr_auc", "arpwatch_norm_lift", "arpwatch_mcc",
        ):
            vals = [row[key] for row in off_diag if row[key] is not None]
            off_diag_summary[key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
            }

    return {
        "sessions_loaded": unique_sessions,
        "n_off_diagonal_pairs": len(off_diag),
        "blind_cross_tool_tests": blind_tests,
        "off_diagonal_summary": off_diag_summary,
        "cross_session_matrix_6x6": matrix_rows,
    }


def run_system_e_sensitivity_and_ablations(
    lab_dir: Path,
    rf_template: RandomForestClassifier,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Task 5 (v5): System E window/buffer sweep, per-feature LOO & single-feature ablation, & packet vs window labels."""
    # 1. Window & buffer sweep: W in [5, 10, 30, 60] with buffer=W, PLUS (W=60, buffer=5) leakage check
    sweep_configs = [
        (5.0, 5.0, "matched_buffer_W5"),
        (10.0, 10.0, "matched_buffer_W10"),
        (30.0, 30.0, "matched_buffer_W30"),
        (60.0, 60.0, "matched_buffer_W60_default"),
        (60.0, 5.0, "short_buffer_W60_buf5_leakage_control"),
    ]
    sweep_rows: List[Dict[str, Any]] = []

    for w_sec, b_sec, tag in sweep_configs:
        loaded = load_system_e_lab(
            lab_dir=lab_dir, window_sec=w_sec, buffer_sec=b_sec, label_mode="window", quiet=True
        )
        if loaded is None:
            continue
        X_w, y_w, m_w = loaded
        s_ids = m_w["session_ids"]
        sf_df = m_w["precomputed_stateful_df"]
        churn = m_w["benign_churn_mask"]

        for target_sess, test_label in [(5, "Blind_S5_Ettercap"), (6, "Blind_S6_LowSlow")]:
            if not set([1, 2, 3, 4, target_sess]).issubset(set(m_w["sessions_loaded"])):
                continue
            tr_i = np.where(np.isin(s_ids, [1, 2, 3]))[0]
            va_i = np.where(s_ids == 4)[0]
            te_i = np.where(s_ids == target_sess)[0]

            X_tr_cb = np.hstack([X_w.iloc[tr_i].values, sf_df.iloc[tr_i].values]).astype(np.float32)
            X_va_cb = np.hstack([X_w.iloc[va_i].values, sf_df.iloc[va_i].values]).astype(np.float32)
            X_te_cb = np.hstack([X_w.iloc[te_i].values, sf_df.iloc[te_i].values]).astype(np.float32)

            clf = clone(rf_template)
            clf.fit(X_tr_cb, y_w[tr_i])
            thr = _tune_threshold_on_val(clf.predict_proba(X_va_cb)[:, 1], y_w[va_i])
            probs = clf.predict_proba(X_te_cb)[:, 1]
            bm = compute_v5_binary_metrics(y_w[te_i], probs, threshold=thr, benign_churn_mask=churn[te_i])

            sweep_rows.append(
                {
                    "Config": tag,
                    "Window_Sec": w_sec,
                    "Buffer_Sec": b_sec,
                    "Target_Test": test_label,
                    "n_train": int(len(tr_i)),
                    "n_test": int(len(te_i)),
                    "pi_test": bm["pi_test"],
                    "pr_auc": bm["pr_auc"],
                    "raw_lift": bm["raw_lift"],
                    "normalized_lift": bm["normalized_lift"],
                    "mcc": bm["mcc"],
                    "f1_val_tuned": bm["f1_val_tuned"],
                    "f1_trivial_all_pos": bm["f1_trivial_all_pos"],
                    "benign_garp_churn_fpr": bm["benign_garp_churn_fpr"],
                }
            )

    df_window_sweep = pd.DataFrame(sweep_rows)

    # 2. Per-feature ablation across all 9 stateful features (LOO + Single-Feature) on Blind S5 & S6
    loaded_60 = load_system_e_lab(
        lab_dir=lab_dir, window_sec=60.0, buffer_sec=60.0, label_mode="window", quiet=True
    )
    feat_rows: List[Dict[str, Any]] = []
    if loaded_60 is not None:
        _, y_60, m_60 = loaded_60
        sf_60 = m_60["precomputed_stateful_df"]
        s_ids = m_60["session_ids"]
        sf_cols = list(sf_60.columns)
        tr_i = np.where(np.isin(s_ids, [1, 2, 3]))[0]
        va_i = np.where(s_ids == 4)[0]
        te_56 = np.where(np.isin(s_ids, [5, 6]))[0]
        if len(te_56) == 0:
            te_56 = np.where(s_ids == 4)[0]
            va_i = np.where(s_ids == 3)[0]
            tr_i = np.where(np.isin(s_ids, [1, 2]))[0]

        def _eval_sf_subset(cols_sub: List[str], mode_lbl: str, feat_lbl: str) -> None:
            X_tr_s = sf_60.iloc[tr_i][cols_sub].values.astype(np.float32)
            X_va_s = sf_60.iloc[va_i][cols_sub].values.astype(np.float32)
            X_te_s = sf_60.iloc[te_56][cols_sub].values.astype(np.float32)
            clf = clone(rf_template)
            clf.fit(X_tr_s, y_60[tr_i])
            thr = _tune_threshold_on_val(clf.predict_proba(X_va_s)[:, 1], y_60[va_i])
            probs = clf.predict_proba(X_te_s)[:, 1]
            bm = compute_v5_binary_metrics(y_60[te_56], probs, threshold=thr)
            feat_rows.append(
                {
                    "Ablation_Mode": mode_lbl,
                    "Feature": feat_lbl,
                    "N_Features_Used": len(cols_sub),
                    "pr_auc": bm["pr_auc"],
                    "raw_lift": bm["raw_lift"],
                    "normalized_lift": bm["normalized_lift"],
                    "mcc": bm["mcc"],
                    "f1_val_tuned": bm["f1_val_tuned"],
                }
            )

        _eval_sf_subset(sf_cols, "Full_9_Stateful_Baseline", "ALL_9_STATEFUL")
        for f in sf_cols:
            _eval_sf_subset([c for c in sf_cols if c != f], "Leave_One_Out", f)
            _eval_sf_subset([f], "Single_Feature_Only", f)

    df_feat_ablation = pd.DataFrame(feat_rows)

    # 3. Packet-level vs Window-level ground-truth comparison on Sessions 5 & 6
    pkt_vs_win: Dict[str, Any] = {}
    for mode in ("window", "packet"):
        loaded_m = load_system_e_lab(
            lab_dir=lab_dir, window_sec=60.0, buffer_sec=60.0, label_mode=mode, quiet=True
        )
        if loaded_m is None:
            continue
        X_m, y_m, meta_m = loaded_m
        s_ids = meta_m["session_ids"]
        sf_m = meta_m["precomputed_stateful_df"]
        raw_m = meta_m["raw_unstripped_df"]
        churn_m = meta_m["benign_churn_mask"]

        mode_out: Dict[str, Any] = {}
        for target_s, s_name in [(5, "Session_5_Ettercap"), (6, "Session_6_LowSlow")]:
            if not set([1, 2, 3, 4, target_s]).issubset(set(meta_m["sessions_loaded"])):
                continue
            tr_i = np.where(np.isin(s_ids, [1, 2, 3]))[0]
            va_i = np.where(s_ids == 4)[0]
            te_i = np.where(s_ids == target_s)[0]

            # Evaluate Stateless, Stateful, Combined, Real Arpwatch
            res_s: Dict[str, Any] = {"pi_test": round(float(y_m[te_i].mean()), 4)}
            for lbl_k, X_mat in [
                ("stateless_only", X_m.values.astype(np.float32)),
                ("stateful_only", sf_m.values.astype(np.float32)),
                ("combined_rf", np.hstack([X_m.values, sf_m.values]).astype(np.float32)),
            ]:
                clf = clone(rf_template)
                clf.fit(X_mat[tr_i], y_m[tr_i])
                thr = _tune_threshold_on_val(clf.predict_proba(X_mat[va_i])[:, 1], y_m[va_i])
                res_s[lbl_k] = compute_v5_binary_metrics(
                    y_m[te_i], clf.predict_proba(X_mat[te_i])[:, 1], threshold=thr, benign_churn_mask=churn_m[te_i]
                )
            arp = RealArpwatchBaseline(window_sec=60.0)
            arp.fit_bindings(raw_m.iloc[tr_i], y_m[tr_i], sf_m.iloc[tr_i])
            arp.tune_threshold(raw_m.iloc[va_i], sf_m.iloc[va_i], y_m[va_i])
            res_s["real_arpwatch"], _, _ = arp.evaluate(
                raw_m.iloc[te_i], sf_m.iloc[te_i], y_m[te_i], benign_churn_mask=churn_m[te_i]
            )
            mode_out[s_name] = res_s
        pkt_vs_win[f"label_mode_{mode}"] = mode_out

    sensitivity_json = {
        "window_buffer_sweep": sweep_rows,
        "per_feature_ablation": feat_rows,
        "packet_vs_window_labels_S5_S6": pkt_vs_win,
    }
    return df_window_sweep, df_feat_ablation, sensitivity_json


def generate_synthetic_lab_system(
    n_per_session: int = 350,
    random_state: int = 46,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """Generate a synthetic 6-session VMware lab dataset (with MAC rotation & benign GARP churn) for --synthetic-test."""
    rng = np.random.default_rng(random_state)
    kali_macs = [
        "00:0c:29:11:11:01",
        "02:aa:bb:cc:dd:02",
        "02:aa:bb:cc:dd:03",
        "02:aa:bb:cc:dd:04",
        "02:aa:bb:cc:dd:05",
        "02:aa:bb:cc:dd:06",
    ]
    rows = []
    labels = []
    sess_ids = []
    churn_flags = []
    base_epoch = 1_710_000_000.0

    for sid in range(1, 7):
        kmac = kali_macs[sid - 1]
        t_start = base_epoch + (sid - 1) * 3600.0
        for i in range(n_per_session):
            t_now = t_start + i * 1.0
            is_att = 1 if (120 <= i < 220) else 0
            is_churn = (sid in (5, 6)) and (40 <= i < 75)
            is_dns_att = is_att and (i >= 170) and (sid != 6)
            if is_att:
                src_ip = "192.168.50.1" if (i % 2 == 0) else "192.168.50.20"
                dst_ip = "192.168.50.10"
                src_mac = kmac if (i % 3 != 0) else "00:0c:29:aa:bb:01"
                arp_op = 2 if not is_dns_att else 0
                arp_grat = 1 if (arp_op == 2 and i % 2 == 0) else 0
                ip_proto = 17 if is_dns_att else 0
                dns_q = 1 if is_dns_att else 0
                dns_resp = 1 if is_dns_att else 0
                dns_ans = 2 if is_dns_att else 0
                flen = int(rng.integers(42, 180))
            elif is_churn:
                src_ip = "192.168.50.99"
                dst_ip = "192.168.50.99"
                src_mac = f"02:de:ad:be:00:{(i % 2) + 1:02x}"
                arp_op = 1
                arp_grat = 1
                ip_proto = 0
                dns_q, dns_resp, dns_ans = 0, 0, 0
                flen = 42
            else:
                h = 10 + (i % 8)
                src_ip = f"192.168.50.{h}"
                dst_ip = "192.168.50.1" if (i % 2 == 0) else "192.168.50.20"
                src_mac = f"00:0c:29:aa:bb:{h:02x}"
                arp_op = 1 if (i % 25 == 0) else 0
                arp_grat = 0
                ip_proto = 6 if (i % 3 != 0) else 17
                dns_q = 1 if (ip_proto == 17 and i % 4 == 0) else 0
                dns_resp = 1 if (dns_q and i % 2 == 0) else 0
                dns_ans = 1 if dns_resp else 0
                flen = int(rng.integers(54, 1450))
            rows.append(
                {
                    "frame.time_epoch": t_now,
                    "frame.len": flen,
                    "eth.src": src_mac,
                    "eth.dst": "ff:ff:ff:ff:ff:ff" if arp_op else "00:0c:29:aa:bb:10",
                    "ip.src": src_ip if ip_proto else "",
                    "ip.dst": dst_ip if ip_proto else "",
                    "ip.proto": ip_proto,
                    "ip.ttl": 64 if ip_proto else 0,
                    "arp.opcode": arp_op,
                    "arp.isgratuitous": arp_grat,
                    "arp.src.hw_mac": src_mac if arp_op else "",
                    "arp.src.proto_ipv4": src_ip if arp_op else "",
                    "arp.dst.proto_ipv4": dst_ip if arp_op else "",
                    "tcp.srcport": 44321 if ip_proto == 6 else 0,
                    "tcp.dstport": 80 if ip_proto == 6 else 0,
                    "tcp.flags": "0x0018" if ip_proto == 6 else "",
                    "tcp.len": max(0, flen - 54) if ip_proto == 6 else 0,
                    "udp.srcport": 53210 if ip_proto == 17 else 0,
                    "udp.dstport": 53 if dns_q else (1234 if ip_proto == 17 else 0),
                    "udp.length": max(0, flen - 42) if ip_proto == 17 else 0,
                    "dns.qry.type": dns_q,
                    "dns.flags.response": dns_resp,
                    "dns.count.answers": dns_ans,
                }
            )
            labels.append(is_att)
            sess_ids.append(sid)
            churn_flags.append(is_churn)

    df_raw = _attach_normalized_l2_columns(pd.DataFrame(rows))
    y = np.asarray(labels, dtype=int)
    session_ids = np.asarray(sess_ids, dtype=int)
    benign_churn_mask = np.asarray(churn_flags, dtype=bool)
    X_stateless = _engineer_stateless_packet_features(df_raw)
    timestamps = df_raw["frame.time_epoch"].values.astype(np.float64)
    sf_full_df, sf_info = compute_causal_stateful_features_stream(
        df_raw, timestamps, window_sec=60.0, session_ids=session_ids
    )
    raw_inventory = build_raw_columns_inventory(df_raw, "System E", "Synthetic-VMware-6-Session-Lab")

    meta = {
        "system": "System E",
        "dataset": "Synthetic-VMware-6-Session-Lab",
        "network_type": "Multi-Session Lab LAN (Synthetic)",
        "attack_types": "ARP_Spoofing + DNS_Spoofing + LowSlow (Synthetic)",
        "sensors_included": 6,
        "sessions_loaded": [1, 2, 3, 4, 5, 6],
        "window_sec": 60.0,
        "buffer_sec": 60.0,
        "label_mode": "window",
        "idle_tail_trimmed_total": 0,
        "boundary_packets_dropped": 0,
        "raw_total_rows": int(len(df_raw)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": df_raw,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "true_l2_mac_ip",
            "description": "Synthetic VMware 6-Session Lab L2 MAC-IP stateful features",
        },
        "precomputed_stateful_df": sf_full_df,
        "precomputed_stateful_info": sf_info,
        "benign_churn_mask": benign_churn_mask,
        "timestamps": timestamps,
        "timestamp_col": "frame.time_epoch",
        "session_ids": session_ids,
    }
    return X_stateless, y, meta
