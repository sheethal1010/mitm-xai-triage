"""v6 Multi-session VMware lab loader (Sessions 1-7), Split_A/Split_B blind protocols, S7 regime TTD, 60s bootstrap, & non-circular packet ablation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .data_loader import build_raw_columns_inventory
from .preprocess import _fit_transform_on_indices, clean_and_coerce_features
from .stateful import (
    RealArpwatchBaseline,
    block_bootstrap_60s_compare,
    compute_causal_stateful_features_stream,
    compute_v5_binary_metrics,
    evaluate_rule_variants_for_system,
)


def _normalize_attack_type(sess_id: int, raw_type: str) -> str:
    """Rename Session 6's 3s paced Scapy attack consistently to Paced3s_Scapy."""
    if sess_id == 6 and raw_type.lower() in ("arp_spoofing_lowslow", "arp_spoofing", "scapy_low_and_slow"):
        return "Paced3s_Scapy"
    return raw_type


def _normalize_tool_name(sess_id: int, raw_tool: str) -> str:
    if sess_id == 6:
        return "Paced3s_Scapy"
    return raw_tool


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
    sess_id: int,
    df_trimmed: pd.DataFrame,
    truth: Dict[str, Any],
    churn_window_id_offset: int = 0,
    buffer_sec: float = 60.0,
    start_guard_sec: float = 5.0,
    label_mode: str = "window",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Return (keep_mask, labels, subtypes, benign_churn_mask, churn_window_ids, n_boundary_dropped, next_wid)."""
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
    is_attacker_pkt = (
        (eth_src == attacker_mac) | (arp_mac == attacker_mac)
        if attacker_mac
        else np.ones(len(df_trimmed), dtype=bool)
    )

    labels = np.zeros(len(df_trimmed), dtype=int)
    subtypes = np.full(len(df_trimmed), "Benign", dtype=object)
    benign_churn_mask = np.zeros(len(df_trimmed), dtype=bool)
    churn_window_ids = np.full(len(df_trimmed), -1, dtype=int)
    drop_mask = np.isnan(ts)

    next_wid = churn_window_id_offset
    for cw in churn_windows:
        c_start = float(cw["start"])
        c_end = float(cw["end"])
        in_c = (ts >= c_start) & (ts <= c_end)
        benign_churn_mask |= in_c
        churn_window_ids[in_c] = next_wid
        subtypes[in_c] = str(cw.get("type", "Benign_GARP_Churn"))
        next_wid += 1

    for w in windows:
        w_start = float(w.get("start", w.get("start_epoch")))
        w_end = float(w.get("end", w.get("end_epoch")))
        raw_w_type = str(w.get("type", w.get("attack_type", "MitM")))
        w_type = _normalize_attack_type(sess_id, raw_w_type)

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
    return keep_mask, labels, subtypes, benign_churn_mask, churn_window_ids, int(drop_mask.sum()), next_wid


def load_system_e_lab(
    lab_dir: Path = Path("data/lab_sessions"),
    window_sec: float = 60.0,
    buffer_sec: Optional[float] = None,
    tail_pad_sec: float = 180.0,
    label_mode: str = "window",
    quiet: bool = False,
) -> Optional[Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]]:
    """Load Sessions 1-7 (System E) with idle tail trimming, causal pre-drop stateful features, & churn window IDs."""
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
    churn_wid_chunks = []
    session_chunks = []
    per_session_breakdown: List[Dict[str, Any]] = []
    session_truth_map: Dict[int, Dict[str, Any]] = {}
    session_trimmed_streams: Dict[int, Dict[str, Any]] = {}

    dropped_boundary_total = 0
    trimmed_tail_total = 0
    sessions_loaded: List[int] = []
    sf_info_ref: Dict[str, Any] = {}
    next_churn_wid = 0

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
        session_truth_map[sess_id] = truth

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

        # 2. Compute CAUSAL streaming stateful features on the FULL trimmed session stream BEFORE dropping buffer rows
        df_trimmed_l2 = _attach_normalized_l2_columns(df_trimmed)
        ts_trim = pd.to_numeric(df_trimmed_l2["frame.time_epoch"], errors="coerce").fillna(0.0).values.astype(np.float64)
        sf_trim_df, info_s = compute_causal_stateful_features_stream(
            df_trimmed_l2, ts_trim, window_sec=window_sec
        )
        sf_info_ref = info_s

        # Retain Session 7 full trimmed stream for exact Time-to-Detect (TTD from first attack packet!)
        if sess_id == 7:
            session_trimmed_streams[7] = {
                "raw_df": df_trimmed_l2,
                "X_stateless": _engineer_stateless_packet_features(df_trimmed_l2),
                "sf_df": sf_trim_df,
                "timestamps": ts_trim,
                "truth": truth,
            }

        # 3. Apply causal transition buffer & labeling
        keep_mask, y_all_s, sub_all_s, churn_all_s, churn_wids_s, n_drop, next_churn_wid = _label_and_filter_session(
            sess_id=sess_id,
            df_trimmed=df_trimmed,
            truth=truth,
            churn_window_id_offset=next_churn_wid,
            buffer_sec=eff_buffer,
            start_guard_sec=5.0,
            label_mode=label_mode,
        )
        dropped_boundary_total += n_drop
        if not np.any(keep_mask):
            continue

        df_kept = df_trimmed_l2.loc[keep_mask].reset_index(drop=True)
        sf_kept = sf_trim_df.loc[keep_mask].reset_index(drop=True)
        y_kept = y_all_s[keep_mask]
        sub_kept = sub_all_s[keep_mask]
        churn_kept = churn_all_s[keep_mask]
        churn_wids_kept = churn_wids_s[keep_mask]

        sub_counts = pd.Series(sub_kept).value_counts().to_dict()
        per_session_breakdown.append(
            {
                "session_id": int(sess_id),
                "tool": _normalize_tool_name(sess_id, str(truth.get("tool", "dsniff"))),
                "attacker_mac": truth.get("attacker_mac", truth.get("kali_mac_address")),
                "benign_failover_macs": truth.get("benign_failover_macs", []),
                "raw_rows": int(len(df_s)),
                "idle_tail_trimmed": int(n_tail_trimmed),
                "boundary_buffer_dropped": int(n_drop),
                "kept_rows": int(len(df_kept)),
                "mitm_rows": int((y_kept == 1).sum()),
                "benign_rows": int((y_kept == 0).sum()),
                "benign_churn_rows": int(churn_kept.sum()),
                "benign_churn_windows_count": int(len(set(w for w in churn_wids_kept if w >= 0))),
                "subtype_counts": {str(k): int(v) for k, v in sub_counts.items()},
            }
        )

        raw_frames.append(df_kept)
        sf_frames.append(sf_kept)
        label_chunks.append(y_kept)
        subtype_chunks.append(sub_kept)
        churn_chunks.append(churn_kept)
        churn_wid_chunks.append(churn_wids_kept)
        session_chunks.append(np.full(len(df_kept), sess_id, dtype=int))
        sessions_loaded.append(sess_id)

    if not raw_frames:
        return None

    df_raw_all = pd.concat(raw_frames, ignore_index=True)
    sf_full_all = pd.concat(sf_frames, ignore_index=True)
    y_all = np.concatenate(label_chunks)
    subtypes_all = np.concatenate(subtype_chunks)
    benign_churn_mask = np.concatenate(churn_chunks)
    benign_churn_window_ids = np.concatenate(churn_wid_chunks)
    session_ids = np.concatenate(session_chunks)
    total_subtype_counts = {str(k): int(v) for k, v in pd.Series(subtypes_all).value_counts().items()}

    raw_inventory = build_raw_columns_inventory(df_raw_all, "System E", f"VMware {len(sessions_loaded)}-Session Lab Capture")
    X_stateless = _engineer_stateless_packet_features(df_raw_all)
    timestamps = pd.to_numeric(df_raw_all["frame.time_epoch"], errors="coerce").fillna(0.0).values.astype(np.float64)

    if not quiet:
        print(
            f"[LAB LOADER v6] Loaded {len(sessions_loaded)} sessions ({len(df_raw_all)} kept rows | "
            f"tail_trimmed={trimmed_tail_total} | buffer_dropped={dropped_boundary_total} | "
            f"W={window_sec}s, buffer={eff_buffer}s, mode={label_mode}) | Subtypes: {total_subtype_counts}",
            flush=True,
        )

    meta: Dict[str, Any] = {
        "system": "System E",
        "dataset": f"VMware {len(sessions_loaded)}-Session Lab Capture",
        "network_type": "Multi-Session Lab LAN (dsniff + Ettercap + Paced3s_Scapy + Slow15s/45s + ARP-Req op=1 + Benign Churn)",
        "attack_types": "ARP_Spoofing + DNS_Spoofing + Paced3s_Scapy + Slow15s/45s + ARP_Request_Poisoning",
        "sensors_included": len(sessions_loaded),
        "sessions_loaded": sessions_loaded,
        "window_sec": float(window_sec),
        "buffer_sec": float(eff_buffer),
        "label_mode": label_mode,
        "idle_tail_trimmed_total": int(trimmed_tail_total),
        "boundary_packets_dropped": int(dropped_boundary_total),
        "per_session_breakdown": per_session_breakdown,
        "attack_subtype_counts": total_subtype_counts,
        "attack_subtypes": subtypes_all,
        "session_truth_map": session_truth_map,
        "session_trimmed_streams": session_trimmed_streams,
        "raw_total_rows": int(len(df_raw_all)),
        "raw_mitm_rows": int((y_all == 1).sum()),
        "raw_benign_rows": int((y_all == 0).sum()),
        "raw_unstripped_df": df_raw_all,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "true_l2_mac_ip",
            "description": "VMware 7-Session Lab: true Layer-2 MAC-IP, ARP & DNS causal streaming stateful features",
        },
        "precomputed_stateful_df": sf_full_all,
        "precomputed_stateful_info": sf_info_ref,
        "benign_churn_mask": benign_churn_mask,
        "benign_churn_window_ids": benign_churn_window_ids,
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


def run_lab_cross_session_evaluation_v6(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    rf_template: RandomForestClassifier,
    n_bootstrap: int = 5000,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """v6 System E evaluation: separated Split_A / Split_B protocols, 3-variant Arpwatch, 60s block bootstrap, 7x7 matrix, & Session 7 per-regime TTD."""
    session_ids = np.asarray(meta["session_ids"], dtype=int)
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta["timestamps"]
    sf_all_df = meta["precomputed_stateful_df"]
    churn_all = meta["benign_churn_mask"]
    churn_wids_all = meta["benign_churn_window_ids"]
    subtypes_all = np.asarray(meta["attack_subtypes"], dtype=object)
    unique_sessions = sorted(int(s) for s in np.unique(session_ids))

    X_sf_all = sf_all_df.values.astype(np.float32)
    df_clean, num_cols, cat_cols = clean_and_coerce_features(X_df)

    def _eval_split(
        tr_idx: np.ndarray,
        va_idx: Optional[np.ndarray],
        te_idx: np.ndarray,
        run_bootstrap: bool = False,
        return_models: bool = False,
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
        churn_wids_te = churn_wids_all[te_idx] if churn_wids_all is not None else None

        def _fit_score(X_tr_m: np.ndarray, X_va_m: Optional[np.ndarray], X_te_m: np.ndarray):
            clf = clone(rf_template)
            clf.fit(X_tr_m, y[tr_idx])
            val_thr = 0.50
            if X_va_m is not None and len(np.unique(y[va_idx])) == 2:
                val_thr = _tune_threshold_on_val(clf.predict_proba(X_va_m)[:, 1], y[va_idx])
            te_probs = clf.predict_proba(X_te_m)[:, 1]
            te_preds = (te_probs >= val_thr).astype(int)
            m = compute_v5_binary_metrics(
                y[te_idx],
                te_probs,
                threshold=val_thr,
                preds_override=te_preds,
                benign_churn_mask=churn_te,
                benign_churn_window_ids=churn_wids_te,
            )
            return m, te_probs, te_preds, clf, val_thr

        m_sl, s_sl, p_sl, clf_sl, thr_sl = _fit_score(prep.X_train_raw, X_va_sl, prep.X_test_raw)
        m_sf, s_sf, p_sf, clf_sf, thr_sf = _fit_score(
            X_sf_all[tr_idx], X_sf_all[va_idx] if va_idx is not None else None, X_sf_all[te_idx]
        )
        X_cb_tr = np.hstack([prep.X_train_raw, X_sf_all[tr_idx]])
        X_cb_va = np.hstack([X_va_sl, X_sf_all[va_idx]]) if X_va_sl is not None else None
        X_cb_te = np.hstack([prep.X_test_raw, X_sf_all[te_idx]])
        m_cb, s_cb, p_cb, clf_cb, thr_cb = _fit_score(X_cb_tr, X_cb_va, X_cb_te)

        # Evaluate all 3 explicitly ablated Arpwatch variants (bindings from train, threshold from Val!)
        va_use = va_idx if (va_idx is not None and len(np.unique(y[va_idx])) == 2) else tr_idx
        rule_objs: Dict[str, RealArpwatchBaseline] = {}
        rule_metrics: Dict[str, Any] = {}
        rule_scores: Dict[str, np.ndarray] = {}
        rule_preds: Dict[str, np.ndarray] = {}

        for var_key, disp_name in [
            ("binding_only", "Arpwatch_BindingOnly"),
            ("binding_plus_garp", "Arpwatch_BindingPlusGARP"),
            ("full", "Arpwatch_Full"),
        ]:
            arp = RealArpwatchBaseline(window_sec=meta.get("window_sec", 60.0), variant=var_key)
            arp.fit_bindings(raw_df.iloc[tr_idx], y[tr_idx], sf_all_df.iloc[tr_idx])
            arp.tune_threshold(raw_df.iloc[va_use], sf_all_df.iloc[va_use], y[va_use])
            m_r, s_r, p_r = arp.evaluate(
                raw_df.iloc[te_idx],
                sf_all_df.iloc[te_idx],
                y[te_idx],
                benign_churn_mask=churn_te,
                benign_churn_window_ids=churn_wids_te,
            )
            rule_objs[disp_name] = arp
            rule_metrics[disp_name] = m_r
            rule_scores[disp_name] = s_r
            rule_preds[disp_name] = p_r

        out: Dict[str, Any] = {
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)) if va_idx is not None else 0,
            "n_test": int(len(te_idx)),
            "pi_train": round(float((y[tr_idx] == 1).mean()), 4),
            "pi_test": round(float((y[te_idx] == 1).mean()), 4),
            "stateless_only": m_sl,
            "stateful_only": m_sf,
            "combined_rf": m_cb,
            "arpwatch_variants": rule_metrics,
            "real_arpwatch": rule_metrics["Arpwatch_Full"],
        }

        if run_bootstrap and len(np.unique(y[te_idx])) == 2:
            out["block_bootstrap_60s_B5000"] = block_bootstrap_60s_compare(
                y_test=y[te_idx],
                timestamps_test=timestamps[te_idx],
                model_scores={
                    "Combined RF": s_cb,
                    "Stateful-Only RF": s_sf,
                    "Stateless-Only RF": s_sl,
                    "Arpwatch_BindingOnly": rule_scores["Arpwatch_BindingOnly"],
                    "Arpwatch_Full": rule_scores["Arpwatch_Full"],
                },
                model_preds={
                    "Combined RF": p_cb,
                    "Stateful-Only RF": p_sf,
                    "Stateless-Only RF": p_sl,
                    "Arpwatch_BindingOnly": rule_preds["Arpwatch_BindingOnly"],
                    "Arpwatch_Full": rule_preds["Arpwatch_Full"],
                },
                pairs=[
                    ("Combined RF", "Stateless-Only RF"),
                    ("Stateful-Only RF", "Stateless-Only RF"),
                    ("Combined RF", "Stateful-Only RF"),
                    ("Combined RF", "Arpwatch_BindingOnly"),
                    ("Combined RF", "Arpwatch_Full"),
                    ("Stateful-Only RF", "Arpwatch_BindingOnly"),
                    ("Stateful-Only RF", "Arpwatch_Full"),
                ],
                block_sec=60.0,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )

        if return_models:
            out["_artifacts"] = {
                "clf_sl": clf_sl, "thr_sl": thr_sl,
                "clf_sf": clf_sf, "thr_sf": thr_sf,
                "clf_cb": clf_cb, "thr_cb": thr_cb,
                "arp_binding_only": rule_objs["Arpwatch_BindingOnly"],
                "arp_full": rule_objs["Arpwatch_Full"],
                "scores_te": {
                    "Stateless-Only RF": s_sl,
                    "Stateful-Only RF": s_sf,
                    "Combined RF": s_cb,
                    "Arpwatch_BindingOnly": rule_scores["Arpwatch_BindingOnly"],
                    "Arpwatch_Full": rule_scores["Arpwatch_Full"],
                },
                "preds_te": {
                    "Stateless-Only RF": p_sl,
                    "Stateful-Only RF": p_sf,
                    "Combined RF": p_cb,
                    "Arpwatch_BindingOnly": rule_preds["Arpwatch_BindingOnly"],
                    "Arpwatch_Full": rule_preds["Arpwatch_Full"],
                },
                "feature_names_sl": list(prep.feature_names),
            }
        return out

    # =========================================================================
    # 1. SEPARATED BLIND PROTOCOLS: Split_A vs. Split_B
    # =========================================================================
    split_a: Dict[str, Any] = {}
    if set([1, 2, 3, 4]).issubset(set(unique_sessions)):
        s4_res = _eval_split(
            np.where(np.isin(session_ids, [1, 2]))[0],
            np.where(session_ids == 3)[0],
            np.where(session_ids == 4)[0],
            run_bootstrap=True,
        )
        s4_res["split_spec"] = "Split_A: Train=S1+S2, Val=S3, Blind Test=S4 (dsniff rotated MAC)"
        split_a = {
            "protocol": "Split_A (Train=S1+S2, Val=S3, Blind Test=S4)",
            "blind_S4_dsniff_rotated_mac": s4_res,
        }

    split_b: Dict[str, Any] = {
        "protocol": "Split_B (Train=S1+S2+S3, Val=S4, Blind Tests=S5, S6, S7 — S4 strictly Validation, never Blind here)",
    }
    session7_ttd_report: Dict[str, Any] = {}

    if set([1, 2, 3, 4, 5]).issubset(set(unique_sessions)):
        r5 = _eval_split(
            np.where(np.isin(session_ids, [1, 2, 3]))[0],
            np.where(session_ids == 4)[0],
            np.where(session_ids == 5)[0],
            run_bootstrap=True,
        )
        r5["split_spec"] = "Split_B: Train=S1+S2+S3, Val=S4, Blind Test=S5 (Ettercap + Benign GARP Churn)"
        split_b["blind_S5_ettercap_benign_churn"] = r5

    if set([1, 2, 3, 4, 6]).issubset(set(unique_sessions)):
        r6 = _eval_split(
            np.where(np.isin(session_ids, [1, 2, 3]))[0],
            np.where(session_ids == 4)[0],
            np.where(session_ids == 6)[0],
            run_bootstrap=True,
        )
        r6["split_spec"] = "Split_B: Train=S1+S2+S3, Val=S4, Blind Test=S6 (Paced3s_Scapy + Benign GARP Churn)"
        split_b["blind_S6_Paced3s_Scapy_benign_churn"] = r6

    if set([1, 2, 3, 4, 7]).issubset(set(unique_sessions)):
        te7_idx = np.where(session_ids == 7)[0]
        r7 = _eval_split(
            np.where(np.isin(session_ids, [1, 2, 3]))[0],
            np.where(session_ids == 4)[0],
            te7_idx,
            run_bootstrap=True,
            return_models=True,
        )
        art7 = r7.pop("_artifacts")
        r7["split_spec"] = (
            "Split_B: Train=S1+S2+S3, Val=S4, Blind Test=S7 "
            "(Slow15s + Slow45s + ARP_Request_Poisoning op=1 + Benign_Binding_Change_Churn)"
        )
        split_b["blind_S7_slow_arpreq_binding_churn"] = r7

        # =====================================================================
        # SESSION 7 PER-ATTACK-REGIME METRICS & TIME-TO-DETECT (TTD in seconds)
        # =====================================================================
        sub7 = subtypes_all[te7_idx]
        y7 = y[te7_idx]
        benign7_mask = (y7 == 0)
        churn7_mask = churn_all[te7_idx]
        churn7_wids = churn_wids_all[te7_idx]

        # Full trimmed Session 7 stream for exact Time-to-Detect from the VERY FIRST attack packet
        s7_trim = meta.get("session_trimmed_streams", {}).get(7)
        trim_preds: Dict[str, np.ndarray] = {}
        trim_ts = None
        truth7 = meta.get("session_truth_map", {}).get(7, {})

        if s7_trim is not None:
            trim_ts = s7_trim["timestamps"]
            X_sl_trim = s7_trim["X_stateless"][art7["feature_names_sl"]].values.astype(np.float32)
            X_sf_trim = s7_trim["sf_df"].values.astype(np.float32)
            X_cb_trim = np.hstack([X_sl_trim, X_sf_trim])

            trim_preds["Stateless-Only RF"] = (art7["clf_sl"].predict_proba(X_sl_trim)[:, 1] >= art7["thr_sl"]).astype(int)
            trim_preds["Stateful-Only RF"] = (art7["clf_sf"].predict_proba(X_sf_trim)[:, 1] >= art7["thr_sf"]).astype(int)
            trim_preds["Combined RF"] = (art7["clf_cb"].predict_proba(X_cb_trim)[:, 1] >= art7["thr_cb"]).astype(int)
            trim_preds["Arpwatch_BindingOnly"] = (
                art7["arp_binding_only"].score_stream(s7_trim["raw_df"], s7_trim["sf_df"])
                >= art7["arp_binding_only"].threshold
            ).astype(int)
            trim_preds["Arpwatch_Full"] = (
                art7["arp_full"].score_stream(s7_trim["raw_df"], s7_trim["sf_df"])
                >= art7["arp_full"].threshold
            ).astype(int)

        windows7_by_type = {str(w["type"]): w for w in (truth7.get("windows") or [])}
        per_regime: Dict[str, Any] = {}
        model_order = ["Stateless-Only RF", "Stateful-Only RF", "Combined RF", "Arpwatch_BindingOnly", "Arpwatch_Full"]

        for regime_name in ("ARP_Spoofing_Slow15s", "ARP_Spoofing_Slow45s", "ARP_Request_Poisoning"):
            reg_mask = (sub7 == regime_name)
            eval_mask = reg_mask | benign7_mask
            if not np.any(reg_mask):
                continue

            y_reg = (sub7[eval_mask] == regime_name).astype(int)
            reg_models_out: Dict[str, Any] = {}

            w_info = windows7_by_type.get(regime_name)
            for mname in model_order:
                sc_m = art7["scores_te"][mname][eval_mask]
                pr_m = art7["preds_te"][mname][eval_mask]
                thr_m = (
                    art7["thr_sl"] if mname == "Stateless-Only RF"
                    else art7["thr_sf"] if mname == "Stateful-Only RF"
                    else art7["thr_cb"] if mname == "Combined RF"
                    else art7["arp_binding_only"].threshold if mname == "Arpwatch_BindingOnly"
                    else art7["arp_full"].threshold
                )
                mm = compute_v5_binary_metrics(
                    y_reg,
                    sc_m,
                    threshold=thr_m,
                    preds_override=pr_m,
                    benign_churn_mask=churn7_mask[eval_mask],
                    benign_churn_window_ids=churn7_wids[eval_mask],
                )
                # Detection rate on this regime's kept attack packets
                mm["regime_attack_recall"] = round(float((art7["preds_te"][mname][reg_mask] == 1).mean()), 4)

                # Time-to-Detect (TTD in seconds from FIRST attack packet in ground-truth window to FIRST TP alert)
                ttd_block: Dict[str, Any] = {"detected": False, "ttd_sec": None}
                if w_info is not None and trim_ts is not None and mname in trim_preds:
                    w_start, w_end = float(w_info["start"]), float(w_info["end"])
                    in_w = (trim_ts >= w_start) & (trim_ts <= w_end)
                    if np.any(in_w):
                        ts_w = trim_ts[in_w]
                        pr_w = trim_preds[mname][in_w]
                        first_att_ts = float(ts_w[0])
                        tp_pos = np.where(pr_w == 1)[0]
                        ttd_block = {
                            "detected": bool(len(tp_pos) > 0),
                            "ttd_sec": round(float(ts_w[tp_pos[0]] - first_att_ts), 3) if len(tp_pos) > 0 else None,
                            "ttd_from_window_start_sec": round(float(ts_w[tp_pos[0]] - w_start), 3) if len(tp_pos) > 0 else None,
                            "window_duration_sec": round(w_end - w_start, 1),
                            "n_window_packets_total": int(in_w.sum()),
                            "n_window_packets_flagged": int(pr_w.sum()),
                            "window_packet_recall": round(float(pr_w.mean()), 4),
                        }
                mm["time_to_detect"] = ttd_block
                reg_models_out[mname] = mm

            per_regime[regime_name] = {
                "n_kept_regime_attack_rows": int(reg_mask.sum()),
                "n_kept_benign_rows": int(benign7_mask.sum()),
                "models": reg_models_out,
            }

        session7_ttd_report = {
            "protocol": "Split_B (Train=S1+S2+S3, Val=S4, Blind Test=S7)",
            "session_7_truth": truth7,
            "overall_session_7": r7,
            "per_attack_regime_and_ttd": per_regime,
        }

    # =========================================================================
    # 2. FULL 7x7 CROSS-SESSION GENERALIZATION MATRIX (42 off-diagonal pairs)
    # =========================================================================
    matrix_rows: List[Dict[str, Any]] = []
    for s_tr in unique_sessions:
        tr_i = np.where(session_ids == s_tr)[0]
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
                    "arpwatch_binding_only_pr_auc": r["arpwatch_variants"]["Arpwatch_BindingOnly"]["pr_auc"],
                    "arpwatch_binding_only_mcc": r["arpwatch_variants"]["Arpwatch_BindingOnly"]["mcc"],
                    "arpwatch_full_pr_auc": r["arpwatch_variants"]["Arpwatch_Full"]["pr_auc"],
                    "arpwatch_full_norm_lift": r["arpwatch_variants"]["Arpwatch_Full"]["normalized_lift"],
                    "arpwatch_full_mcc": r["arpwatch_variants"]["Arpwatch_Full"]["mcc"],
                    "arpwatch_full_f1": r["arpwatch_variants"]["Arpwatch_Full"]["f1_val_tuned"],
                }
            )

    off_diag = [row for row in matrix_rows if row["off_diagonal"]]
    off_diag_summary = {}
    if off_diag:
        for key in (
            "stateless_pr_auc", "stateless_norm_lift", "stateless_mcc",
            "stateful_pr_auc", "stateful_norm_lift", "stateful_mcc",
            "combined_pr_auc", "combined_norm_lift", "combined_mcc",
            "arpwatch_binding_only_pr_auc", "arpwatch_binding_only_mcc",
            "arpwatch_full_pr_auc", "arpwatch_full_norm_lift", "arpwatch_full_mcc",
        ):
            vals = [row[key] for row in off_diag if row[key] is not None]
            off_diag_summary[key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
            }

    cross_eval = {
        "sessions_loaded": unique_sessions,
        "n_off_diagonal_pairs": len(off_diag),
        "Split_A": split_a,
        "Split_B": split_b,
        "off_diagonal_summary": off_diag_summary,
        "cross_session_matrix_7x7": matrix_rows,
    }
    return cross_eval, session7_ttd_report


def run_system_e_sensitivity_and_ablations_v6(
    lab_dir: Path,
    rf_template: RandomForestClassifier,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """v6 System E sensitivity: window/buffer sweep (S5/S6/S7), 9-feature ablation, & packet-vs-window (+ non-circular MAC drop)."""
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
        churn_wids = m_w["benign_churn_window_ids"]

        for target_sess, test_label in [
            (5, "Blind_S5_Ettercap"),
            (6, "Blind_S6_Paced3s_Scapy"),
            (7, "Blind_S7_Slow_ArpReq"),
        ]:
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
            bm = compute_v5_binary_metrics(
                y_w[te_i], probs, threshold=thr,
                benign_churn_mask=churn[te_i],
                benign_churn_window_ids=churn_wids[te_i],
            )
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
                    "benign_churn_fp_packets": bm.get("benign_churn_fp_packets"),
                    "benign_churn_total_packets": bm.get("benign_churn_total_packets"),
                    "benign_churn_fpr": bm.get("benign_churn_fpr"),
                    "benign_churn_fp_windows": bm.get("benign_churn_fp_windows"),
                    "benign_churn_total_windows": bm.get("benign_churn_total_windows"),
                }
            )

    df_window_sweep = pd.DataFrame(sweep_rows)

    # 2. Per-feature ablation across all 9 stateful features (LOO + Single-Feature) on Blind S5+S6+S7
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
        te_567 = np.where(np.isin(s_ids, [5, 6, 7]))[0]
        if len(te_567) == 0:
            te_567 = np.where(s_ids == 4)[0]
            va_i = np.where(s_ids == 3)[0]
            tr_i = np.where(np.isin(s_ids, [1, 2]))[0]

        def _eval_sf_subset(cols_sub: List[str], mode_lbl: str, feat_lbl: str) -> None:
            X_tr_s = sf_60.iloc[tr_i][cols_sub].values.astype(np.float32)
            X_va_s = sf_60.iloc[va_i][cols_sub].values.astype(np.float32)
            X_te_s = sf_60.iloc[te_567][cols_sub].values.astype(np.float32)
            clf = clone(rf_template)
            clf.fit(X_tr_s, y_60[tr_i])
            thr = _tune_threshold_on_val(clf.predict_proba(X_va_s)[:, 1], y_60[va_i])
            probs = clf.predict_proba(X_te_s)[:, 1]
            bm = compute_v5_binary_metrics(y_60[te_567], probs, threshold=thr)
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

    # 3. Packet-level vs Window-level ground-truth comparison on S5, S6, AND S7
    #    PLUS non-circular ablation dropping per-source-MAC feature (`sf_unique_ips_per_src_mac`)!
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
        churn_wids_m = meta_m["benign_churn_window_ids"]

        sf_cols_all = list(sf_m.columns)
        sf_cols_noncirc = [c for c in sf_cols_all if c != "sf_unique_ips_per_src_mac"]

        mode_out: Dict[str, Any] = {}
        for target_s, s_name in [
            (5, "Session_5_Ettercap"),
            (6, "Session_6_Paced3s_Scapy"),
            (7, "Session_7_Slow_ArpReq"),
        ]:
            if not set([1, 2, 3, 4, target_s]).issubset(set(meta_m["sessions_loaded"])):
                continue
            tr_i = np.where(np.isin(s_ids, [1, 2, 3]))[0]
            va_i = np.where(s_ids == 4)[0]
            te_i = np.where(s_ids == target_s)[0]

            res_s: Dict[str, Any] = {"pi_test": round(float(y_m[te_i].mean()), 4)}
            specs = [
                ("stateless_only", X_m.values.astype(np.float32)),
                ("stateful_only_all9", sf_m[sf_cols_all].values.astype(np.float32)),
                ("combined_rf_all9", np.hstack([X_m.values, sf_m[sf_cols_all].values]).astype(np.float32)),
            ]
            if mode == "packet":
                # Non-circular ablation dropping per-source-MAC feature (`sf_unique_ips_per_src_mac`)
                specs.extend(
                    [
                        ("stateful_only_non_circular_no_src_mac_feat", sf_m[sf_cols_noncirc].values.astype(np.float32)),
                        ("combined_rf_non_circular_no_src_mac_feat", np.hstack([X_m.values, sf_m[sf_cols_noncirc].values]).astype(np.float32)),
                    ]
                )

            for lbl_k, X_mat in specs:
                clf = clone(rf_template)
                clf.fit(X_mat[tr_i], y_m[tr_i])
                thr = _tune_threshold_on_val(clf.predict_proba(X_mat[va_i])[:, 1], y_m[va_i])
                res_s[lbl_k] = compute_v5_binary_metrics(
                    y_m[te_i],
                    clf.predict_proba(X_mat[te_i])[:, 1],
                    threshold=thr,
                    benign_churn_mask=churn_m[te_i],
                    benign_churn_window_ids=churn_wids_m[te_i],
                )

            for var_k, disp_n in [("binding_only", "Arpwatch_BindingOnly"), ("full", "Arpwatch_Full")]:
                arp = RealArpwatchBaseline(window_sec=60.0, variant=var_k)
                arp.fit_bindings(raw_m.iloc[tr_i], y_m[tr_i], sf_m.iloc[tr_i])
                arp.tune_threshold(raw_m.iloc[va_i], sf_m.iloc[va_i], y_m[va_i])
                res_s[disp_n], _, _ = arp.evaluate(
                    raw_m.iloc[te_i], sf_m.iloc[te_i], y_m[te_i],
                    benign_churn_mask=churn_m[te_i],
                    benign_churn_window_ids=churn_wids_m[te_i],
                )
            mode_out[s_name] = res_s
        pkt_vs_win[f"label_mode_{mode}"] = mode_out

    sensitivity_json = {
        "window_buffer_sweep": sweep_rows,
        "per_feature_ablation": feat_rows,
        "packet_vs_window_labels_S5_S6_S7": pkt_vs_win,
    }
    return df_window_sweep, df_feat_ablation, sensitivity_json


def generate_synthetic_lab_system(
    n_per_session: int = 350,
    random_state: int = 46,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """Generate a synthetic 7-session VMware lab dataset (incl. S7 slow/ARP-req/binding churn) for --synthetic-test."""
    rng = np.random.default_rng(random_state)
    kali_macs = [
        "00:0c:29:11:11:01", "02:aa:bb:cc:dd:02", "02:aa:bb:cc:dd:03",
        "02:aa:bb:cc:dd:04", "02:aa:bb:cc:dd:05", "02:aa:bb:cc:dd:06", "02:aa:bb:cc:dd:07",
    ]
    rows, labels, subtypes, sess_ids, churn_flags, churn_wids = [], [], [], [], [], []
    base_epoch = 1_710_000_000.0
    truth_map: Dict[int, Dict[str, Any]] = {}
    wid_counter = 0

    for sid in range(1, 8):
        kmac = kali_macs[sid - 1]
        t_start = base_epoch + (sid - 1) * 3600.0
        cur_wid = wid_counter
        if sid in (5, 6, 7):
            wid_counter += 1
        truth_map[sid] = {
            "session_id": f"session_{sid}",
            "attacker_mac": kmac,
            "windows": (
                [
                    {"start": t_start + 120, "end": t_start + 160, "type": "ARP_Spoofing_Slow15s"},
                    {"start": t_start + 180, "end": t_start + 220, "type": "ARP_Spoofing_Slow45s"},
                    {"start": t_start + 240, "end": t_start + 280, "type": "ARP_Request_Poisoning"},
                ]
                if sid == 7
                else [{"start": t_start + 120, "end": t_start + 220, "type": "Paced3s_Scapy" if sid == 6 else "ARP_Spoofing"}]
            ),
        }
        for i in range(n_per_session):
            t_now = t_start + i * 1.0
            is_churn = (sid in (5, 6, 7)) and (40 <= i < 75)
            if sid == 7:
                if 120 <= i < 160:
                    is_att, stype, arp_op = 1, "ARP_Spoofing_Slow15s", 2 if (i % 5 == 0) else 0
                elif 180 <= i < 220:
                    is_att, stype, arp_op = 1, "ARP_Spoofing_Slow45s", 2 if (i % 10 == 0) else 0
                elif 240 <= i < 280:
                    is_att, stype, arp_op = 1, "ARP_Request_Poisoning", 1
                else:
                    is_att, stype, arp_op = 0, ("Benign_Binding_Change_Churn" if is_churn else "Benign"), (1 if is_churn else 0)
            else:
                is_att = 1 if (120 <= i < 220) else 0
                stype = ("Paced3s_Scapy" if sid == 6 else "ARP_Spoofing") if is_att else ("Benign_GARP_Churn" if is_churn else "Benign")
                arp_op = 2 if is_att else (1 if is_churn else 0)

            if is_att:
                src_ip, dst_ip = ("192.168.50.1" if i % 2 == 0 else "192.168.50.20"), "192.168.50.10"
                src_mac = kmac if (i % 3 != 0) else "00:0c:29:aa:bb:01"
                arp_grat = 1 if (arp_op == 2 and i % 2 == 0) else 0
                ip_proto, flen = (0 if arp_op else 6), int(rng.integers(42, 180))
            elif is_churn:
                src_ip = "192.168.50.99" if sid != 7 else "192.168.50.132"
                dst_ip = src_ip
                src_mac = f"02:aa:bb:cc:dd:{17 if (i % 2 == 0) else 27}"
                arp_grat, ip_proto, flen = 1, 0, 42
            else:
                h = 10 + (i % 8)
                src_ip, dst_ip = f"192.168.50.{h}", "192.168.50.1"
                src_mac = f"00:0c:29:aa:bb:{h:02x}"
                arp_grat, ip_proto, flen = 0, 6, int(rng.integers(54, 1450))

            rows.append(
                {
                    "frame.time_epoch": t_now, "frame.len": flen,
                    "eth.src": src_mac, "eth.dst": "ff:ff:ff:ff:ff:ff" if arp_op else "00:0c:29:aa:bb:10",
                    "ip.src": src_ip if ip_proto else "", "ip.dst": dst_ip if ip_proto else "",
                    "ip.proto": ip_proto, "ip.ttl": 64 if ip_proto else 0,
                    "arp.opcode": arp_op, "arp.isgratuitous": arp_grat,
                    "arp.src.hw_mac": src_mac if arp_op else "",
                    "arp.src.proto_ipv4": src_ip if arp_op else "", "arp.dst.proto_ipv4": dst_ip if arp_op else "",
                    "tcp.srcport": 44321 if ip_proto == 6 else 0, "tcp.dstport": 80 if ip_proto == 6 else 0,
                    "tcp.flags": "0x0018" if ip_proto == 6 else "", "tcp.len": max(0, flen - 54) if ip_proto == 6 else 0,
                    "udp.srcport": 0, "udp.dstport": 0, "udp.length": 0,
                    "dns.qry.type": 0, "dns.flags.response": 0, "dns.count.answers": 0,
                }
            )
            labels.append(is_att)
            subtypes.append(stype)
            sess_ids.append(sid)
            churn_flags.append(is_churn)
            churn_wids.append(cur_wid if is_churn else -1)

    df_raw = _attach_normalized_l2_columns(pd.DataFrame(rows))
    y = np.asarray(labels, dtype=int)
    session_ids = np.asarray(sess_ids, dtype=int)
    benign_churn_mask = np.asarray(churn_flags, dtype=bool)
    benign_churn_window_ids = np.asarray(churn_wids, dtype=int)
    X_stateless = _engineer_stateless_packet_features(df_raw)
    timestamps = df_raw["frame.time_epoch"].values.astype(np.float64)
    sf_full_df, sf_info = compute_causal_stateful_features_stream(
        df_raw, timestamps, window_sec=60.0, session_ids=session_ids
    )
    raw_inventory = build_raw_columns_inventory(df_raw, "System E", "Synthetic-VMware-7-Session-Lab")

    s7_mask = session_ids == 7
    meta = {
        "system": "System E",
        "dataset": "Synthetic-VMware-7-Session-Lab",
        "network_type": "Multi-Session Lab LAN (Synthetic)",
        "attack_types": "ARP_Spoofing + Paced3s_Scapy + Slow15s/45s + ARP_Request_Poisoning (Synthetic)",
        "sensors_included": 7,
        "sessions_loaded": [1, 2, 3, 4, 5, 6, 7],
        "window_sec": 60.0, "buffer_sec": 60.0, "label_mode": "window",
        "idle_tail_trimmed_total": 0, "boundary_packets_dropped": 0,
        "attack_subtypes": np.asarray(subtypes, dtype=object),
        "session_truth_map": truth_map,
        "session_trimmed_streams": {
            7: {
                "raw_df": df_raw.loc[s7_mask].reset_index(drop=True),
                "X_stateless": X_stateless.loc[s7_mask].reset_index(drop=True),
                "sf_df": sf_full_df.loc[s7_mask].reset_index(drop=True),
                "timestamps": timestamps[s7_mask],
                "truth": truth_map[7],
            }
        },
        "raw_total_rows": int(len(df_raw)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": df_raw,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "true_l2_mac_ip",
            "description": "Synthetic VMware 7-Session Lab L2 MAC-IP stateful features",
        },
        "precomputed_stateful_df": sf_full_df,
        "precomputed_stateful_info": sf_info,
        "benign_churn_mask": benign_churn_mask,
        "benign_churn_window_ids": benign_churn_window_ids,
        "timestamps": timestamps,
        "timestamp_col": "frame.time_epoch",
        "session_ids": session_ids,
    }
    return X_stateless, y, meta
