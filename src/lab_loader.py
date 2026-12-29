"""Track 1: Multi-session VMware lab dataset loader & true cross-session evaluator (System E)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .data_loader import build_raw_columns_inventory
from .preprocess import _fit_transform_on_indices, clean_and_coerce_features
from .retrieval import evaluate_retrieval
from .stateful import _eval_arpwatch_rule, compute_stateful_features_within_split


LAB_IDENTIFIER_COLS = [
    "frame.time_epoch",
    "eth.src",
    "eth.dst",
    "ip.src",
    "ip.dst",
    "arp.src.hw_mac",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport",
    "src_ip",
    "dst_ip",
    "src_mac",
    "dst_mac",
    "session_id",
]

LAB_SHORTCUT_RAW_COLS = {"tcp.flags", "arp.isgratuitous", "dns.flags.response"}
LAB_SHORTCUT_PREFIXES = ("tcp.flags",)


def _parse_hex_or_float(series: pd.Series) -> pd.Series:
    """Convert hex strings (e.g. '0x0010') or numeric strings into float32."""
    def _conv(v: Any) -> float:
        if pd.isna(v):
            return 0.0
        s = str(v).strip()
        if not s:
            return 0.0
        try:
            if s.lower().startswith("0x"):
                return float(int(s, 16))
            return float(s)
        except ValueError:
            return 0.0

    return series.map(_conv).astype(np.float32)


def _parse_bool_or_float(series: pd.Series) -> pd.Series:
    """Convert tshark boolean strings ('True'/'False'), bools, or numeric values to float32."""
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


def _label_session_with_cooldown(
    df: pd.DataFrame,
    truth: Dict[str, Any],
    cooldown_sec: float = 5.0,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Label packets from ground-truth windows, dropping +/- cooldown_sec around attack transitions.

    Supports both `truth["windows"]` (keys `start`, `end`, `type`) and
    `truth["attack_windows"]` (keys `start_epoch`, `end_epoch`, `attack_type`).
    """
    ts = pd.to_numeric(df["frame.time_epoch"], errors="coerce").values.astype(np.float64)
    windows = truth.get("windows") or truth.get("attack_windows") or []

    labels = np.zeros(len(df), dtype=int)
    subtypes = np.full(len(df), "Benign", dtype=object)
    drop_mask = np.isnan(ts)

    for w in windows:
        w_start = float(w.get("start", w.get("start_epoch")))
        w_end = float(w.get("end", w.get("end_epoch")))
        w_type = str(w.get("type", w.get("attack_type", "MitM")))
        # Drop +/- cooldown_sec around both start and end transitions
        near_start = np.abs(ts - w_start) <= cooldown_sec
        near_end = np.abs(ts - w_end) <= cooldown_sec
        drop_mask |= (near_start | near_end)
        # Strictly interior attack packets
        inside_clean = (ts > (w_start + cooldown_sec)) & (ts < (w_end - cooldown_sec))
        labels[inside_clean] = 1
        subtypes[inside_clean] = w_type

    keep_mask = ~drop_mask
    n_dropped = int(drop_mask.sum())
    return (
        df.loc[keep_mask].reset_index(drop=True),
        labels[keep_mask],
        subtypes[keep_mask],
        n_dropped,
    )


def _engineer_stateless_packet_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free stateless packet/protocol features (no raw IPs, MACs, ports, or timestamps)."""
    out = pd.DataFrame(index=df_raw.index)
    numeric_direct = [
        "frame.len",
        "ip.proto",
        "ip.ttl",
        "arp.opcode",
        "tcp.len",
        "udp.length",
        "dns.qry.type",
        "dns.count.answers",
    ]
    for col in numeric_direct:
        if col in df_raw.columns:
            out[col] = pd.to_numeric(df_raw[col], errors="coerce").fillna(0.0).astype(np.float32)

    for bcol in ("arp.isgratuitous", "dns.flags.response"):
        if bcol in df_raw.columns:
            out[bcol] = _parse_bool_or_float(df_raw[bcol])

    if "tcp.flags" in df_raw.columns:
        out["tcp.flags"] = _parse_hex_or_float(df_raw["tcp.flags"])

    # Stateless protocol-presence indicators (derived purely from single-packet header fields)
    out["is_arp_pkt"] = (out.get("arp.opcode", pd.Series(0.0, index=df_raw.index)) > 0).astype(np.float32)
    out["is_tcp_pkt"] = (out.get("ip.proto", pd.Series(0.0, index=df_raw.index)) == 6).astype(np.float32)
    out["is_udp_pkt"] = (out.get("ip.proto", pd.Series(0.0, index=df_raw.index)) == 17).astype(np.float32)
    out["is_dns_pkt"] = (
        (out.get("dns.qry.type", pd.Series(0.0, index=df_raw.index)) > 0)
        | (out.get("dns.flags.response", pd.Series(0.0, index=df_raw.index)) > 0)
    ).astype(np.float32)

    # Broadcast ethernet destination flag (layer-2 header property, NOT a host identity)
    if "eth.dst" in df_raw.columns:
        eth_dst = df_raw["eth.dst"].fillna("").astype(str).str.strip().str.lower()
        out["eth_dst_is_broadcast"] = (eth_dst == "ff:ff:ff:ff:ff:ff").astype(np.float32)

    # Well-known service port bucket indicators (not raw ephemeral ports)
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
    """Expose canonical src_ip, dst_ip, src_mac, dst_mac aliases on raw copy for stateful L2 engine."""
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
    return raw


def load_system_e_lab(
    lab_dir: Path = Path("data/lab_sessions"),
    cooldown_sec: float = 5.0,
) -> Optional[Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]]:
    """Load 4-session VMware lab capture (System E). Returns None gracefully if CSVs are absent."""
    if not lab_dir.exists():
        print(
            f"[INFO] System E lab directory '{lab_dir}' not found; skipping System E gracefully.",
            flush=True,
        )
        return None

    csv_files = sorted(lab_dir.glob("session_*_raw.csv"))
    if not csv_files:
        print(
            f"[INFO] No session_*_raw.csv files found under '{lab_dir}'; skipping System E gracefully.",
            flush=True,
        )
        return None

    raw_frames = []
    label_chunks = []
    subtype_chunks = []
    session_chunks = []
    per_session_breakdown: List[Dict[str, Any]] = []
    dropped_total = 0
    sessions_loaded: List[int] = []

    for csv_path in csv_files:
        stem = csv_path.stem  # session_1_raw
        parts = stem.split("_")
        try:
            sess_id = int(parts[1])
        except (IndexError, ValueError):
            sess_id = len(sessions_loaded) + 1

        truth_path = lab_dir / f"session_{sess_id}_truth.json"
        if not truth_path.exists():
            print(f"[WARNING] Missing truth JSON {truth_path} for {csv_path}; skipping session.", flush=True)
            continue

        df_s = pd.read_csv(csv_path, low_memory=False)
        df_s.columns = df_s.columns.str.strip()
        with open(truth_path, "r", encoding="utf-8") as f:
            truth = json.load(f)

        df_labeled, y_s, sub_s, n_drop = _label_session_with_cooldown(
            df_s, truth, cooldown_sec=cooldown_sec
        )
        dropped_total += n_drop
        if len(df_labeled) == 0:
            continue

        sub_counts = pd.Series(sub_s).value_counts().to_dict()
        per_session_breakdown.append(
            {
                "session_id": int(sess_id),
                "attacker_mac": truth.get("attacker_mac", truth.get("kali_mac_address")),
                "raw_rows": int(len(df_s)),
                "kept_rows": int(len(df_labeled)),
                "boundary_dropped": int(n_drop),
                "mitm_rows": int((y_s == 1).sum()),
                "benign_rows": int((y_s == 0).sum()),
                "subtype_counts": {str(k): int(v) for k, v in sub_counts.items()},
            }
        )

        raw_frames.append(df_labeled)
        label_chunks.append(y_s)
        subtype_chunks.append(sub_s)
        session_chunks.append(np.full(len(df_labeled), sess_id, dtype=int))
        sessions_loaded.append(sess_id)

    if not raw_frames:
        print(f"[WARNING] No valid labeled lab sessions loaded from '{lab_dir}'; skipping System E.", flush=True)
        return None

    df_raw_all = pd.concat(raw_frames, ignore_index=True)
    y_all = np.concatenate(label_chunks)
    subtypes_all = np.concatenate(subtype_chunks)
    session_ids = np.concatenate(session_chunks)
    total_subtype_counts = {str(k): int(v) for k, v in pd.Series(subtypes_all).value_counts().items()}

    raw_inventory = build_raw_columns_inventory(df_raw_all, "System E", "VMware 4-Session Lab Capture")
    raw_unstripped_l2 = _attach_normalized_l2_columns(df_raw_all)
    if "arp.isgratuitous" in raw_unstripped_l2.columns:
        raw_unstripped_l2["arp.isgratuitous"] = _parse_bool_or_float(raw_unstripped_l2["arp.isgratuitous"])
    X_stateless = _engineer_stateless_packet_features(df_raw_all)

    timestamps = (
        pd.to_numeric(df_raw_all["frame.time_epoch"], errors="coerce")
        .fillna(0.0)
        .values.astype(np.float64)
    )

    print(
        f"[LAB LOADER] Loaded {len(sessions_loaded)} sessions ({len(df_raw_all)} kept rows, "
        f"{dropped_total} boundary rows dropped) | Subtypes: {total_subtype_counts}",
        flush=True,
    )

    meta: Dict[str, Any] = {
        "system": "System E",
        "dataset": "VMware 4-Session Lab Capture",
        "network_type": "Multi-Session Lab LAN (ARP + DNS Spoofing, MAC Rotated)",
        "attack_types": "ARP_Spoofing + DNS_Spoofing (4 sessions, +-5s cooldown buffer)",
        "sensors_included": len(sessions_loaded),
        "sessions_loaded": sessions_loaded,
        "per_session_breakdown": per_session_breakdown,
        "attack_subtype_counts": total_subtype_counts,
        "boundary_packets_dropped": int(dropped_total),
        "raw_total_rows": int(len(df_raw_all)),
        "raw_mitm_rows": int((y_all == 1).sum()),
        "raw_benign_rows": int((y_all == 0).sum()),
        "raw_unstripped_df": raw_unstripped_l2,
        "raw_columns_inventory": raw_inventory,
        "timestamps": timestamps,
        "timestamp_col": "frame.time_epoch",
        "session_ids": session_ids,
    }
    return X_stateless, y_all, meta


def generate_synthetic_lab_system(
    n_per_session: int = 500,
    random_state: int = 46,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """Generate a realistic 4-session synthetic lab capture (MAC rotated on sessions 2..4) for --synthetic-test."""
    rng = np.random.default_rng(random_state)
    raw_frames = []
    y_chunks = []
    sess_chunks = []

    for sess_id in range(1, 5):
        n_s = n_per_session
        t0 = 1_735_000_000.0 + sess_id * 1000.0
        ts = np.sort(t0 + rng.uniform(0.0, 240.0, size=n_s))
        # Attack windows: [60, 120] (arpspoof) and [150, 210] (arpspoof+dnsspoof)
        y_s = (((ts > t0 + 65.0) & (ts < t0 + 115.0)) | ((ts > t0 + 155.0) & (ts < t0 + 205.0))).astype(int)
        kali_mac = f"02:42:0{sess_id}:aa:bb:cc"
        legit_gw_mac = "00:50:56:00:00:01"

        rows = []
        for i in range(n_s):
            is_att = int(y_s[i]) == 1
            if is_att:
                is_arp = rng.random() < 0.55
                src_ip = "192.168.56.103" if is_arp else "192.168.56.101"
                dst_ip = "192.168.56.101" if is_arp else "192.168.56.103"
                src_mac = kali_mac if (i % 2 == 0) else legit_gw_mac
                rows.append({
                    "frame.time_epoch": ts[i],
                    "frame.len": int(rng.normal(72 if is_arp else 140, 18)),
                    "eth.src": src_mac,
                    "eth.dst": "ff:ff:ff:ff:ff:ff" if is_arp else "00:50:56:00:00:02",
                    "ip.src": "" if is_arp else src_ip,
                    "ip.dst": "" if is_arp else dst_ip,
                    "ip.proto": 0 if is_arp else (17 if rng.random() < 0.6 else 6),
                    "ip.ttl": 0 if is_arp else int(rng.choice([63, 64])),
                    "arp.opcode": 2 if is_arp else 0,
                    "arp.isgratuitous": 1 if (is_arp and rng.random() < 0.65) else 0,
                    "arp.src.hw_mac": src_mac if is_arp else "",
                    "arp.src.proto_ipv4": src_ip if is_arp else "",
                    "arp.dst.proto_ipv4": src_ip if (is_arp and rng.random() < 0.5) else dst_ip,
                    "tcp.srcport": 0 if is_arp else int(rng.integers(1024, 65000)),
                    "tcp.dstport": 0 if is_arp else 80,
                    "tcp.flags": "0x0018" if not is_arp else "",
                    "tcp.len": 0 if is_arp else int(max(0, rng.normal(64, 20))),
                    "udp.srcport": 53 if (not is_arp and rng.random() < 0.5) else 0,
                    "udp.dstport": 53 if (not is_arp and rng.random() < 0.5) else 0,
                    "udp.length": int(max(0, rng.normal(90, 20))) if not is_arp else 0,
                    "dns.qry.type": 1 if (not is_arp and rng.random() < 0.5) else 0,
                    "dns.flags.response": 1 if (not is_arp and rng.random() < 0.45) else 0,
                    "dns.count.answers": 2 if (not is_arp and rng.random() < 0.45) else 0,
                })
            else:
                host_n = 10 + (i % 15)
                src_ip = f"192.168.56.{host_n}"
                src_mac = f"00:50:56:11:22:{host_n:02x}"
                rows.append({
                    "frame.time_epoch": ts[i],
                    "frame.len": int(max(42, rng.normal(120, 35))),
                    "eth.src": src_mac,
                    "eth.dst": legit_gw_mac,
                    "ip.src": src_ip,
                    "ip.dst": "192.168.56.103",
                    "ip.proto": int(rng.choice([6, 17, 1], p=[0.6, 0.3, 0.1])),
                    "ip.ttl": 64,
                    "arp.opcode": 1 if rng.random() < 0.05 else 0,
                    "arp.isgratuitous": 0,
                    "arp.src.hw_mac": src_mac if rng.random() < 0.05 else "",
                    "arp.src.proto_ipv4": src_ip if rng.random() < 0.05 else "",
                    "arp.dst.proto_ipv4": "192.168.56.103" if rng.random() < 0.05 else "",
                    "tcp.srcport": int(rng.integers(1024, 65000)),
                    "tcp.dstport": 80,
                    "tcp.flags": "0x0010",
                    "tcp.len": int(max(0, rng.normal(52, 25))),
                    "udp.srcport": int(rng.integers(1024, 65000)),
                    "udp.dstport": 53,
                    "udp.length": int(max(0, rng.normal(68, 15))),
                    "dns.qry.type": 1 if rng.random() < 0.25 else 0,
                    "dns.flags.response": 0,
                    "dns.count.answers": 1 if rng.random() < 0.2 else 0,
                })

        raw_frames.append(pd.DataFrame(rows))
        y_chunks.append(y_s)
        sess_chunks.append(np.full(n_s, sess_id, dtype=int))

    df_raw_all = pd.concat(raw_frames, ignore_index=True)
    y_all = np.concatenate(y_chunks)
    session_ids = np.concatenate(sess_chunks)
    raw_inventory = build_raw_columns_inventory(df_raw_all, "System E", "Synthetic-VMware-4Session-Lab")
    raw_unstripped_l2 = _attach_normalized_l2_columns(df_raw_all)
    X_stateless = _engineer_stateless_packet_features(df_raw_all)
    timestamps = df_raw_all["frame.time_epoch"].values.astype(np.float64)

    meta: Dict[str, Any] = {
        "system": "System E",
        "dataset": "Synthetic-VMware-4Session-Lab",
        "network_type": "Multi-Session Lab LAN (ARP + DNS Spoofing, MAC Rotated)",
        "attack_types": "arpspoof + dnsspoof (4 sessions, 5s cooldown buffer)",
        "sensors_included": 4,
        "sessions_loaded": [1, 2, 3, 4],
        "boundary_packets_dropped": 0,
        "raw_total_rows": int(len(df_raw_all)),
        "raw_mitm_rows": int((y_all == 1).sum()),
        "raw_benign_rows": int((y_all == 0).sum()),
        "raw_unstripped_df": raw_unstripped_l2,
        "raw_columns_inventory": raw_inventory,
        "timestamps": timestamps,
        "timestamp_col": "frame.time_epoch",
        "session_ids": session_ids,
    }
    return X_stateless, y_all, meta


def _tune_threshold_on_val(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 181)
    best_t, best_f1 = 0.50, -1.0
    for thr in grid:
        f1_v = float(f1_score(y_val, (val_probs >= thr).astype(int), zero_division=0))
        if f1_v > best_f1 + 1e-12 or (abs(f1_v - best_f1) <= 1e-12 and abs(thr - 0.5) < abs(best_t - 0.5)):
            best_f1 = f1_v
            best_t = float(thr)
    return round(best_t, 4)


def run_lab_cross_session_evaluation(
    X_df: pd.DataFrame,
    y: np.ndarray,
    meta: Dict[str, Any],
    rf_template: RandomForestClassifier,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Enforce TRUE cross-session evaluation: Train=S1+S2, Val=S3, Blind Test=S4 + full S_i -> S_j matrix."""
    session_ids = np.asarray(meta["session_ids"], dtype=int)
    raw_df = meta["raw_unstripped_df"]
    timestamps = meta["timestamps"]
    unique_sessions = sorted(int(s) for s in np.unique(session_ids))

    # Compute stateful features strictly independently WITHIN each session (zero cross-session leakage!)
    sf_per_row = pd.DataFrame(index=raw_df.index)
    sf_info_ref: Dict[str, Any] = {}
    sf_chunks = []
    for s_id in unique_sessions:
        idx_s = np.where(session_ids == s_id)[0]
        sf_s, info_s = compute_stateful_features_within_split(
            raw_df.iloc[idx_s].reset_index(drop=True), timestamps[idx_s]
        )
        sf_s.index = idx_s
        sf_chunks.append(sf_s)
        sf_info_ref = info_s
    sf_all_df = pd.concat(sf_chunks).sort_index()
    X_sf_all = sf_all_df.values.astype(np.float32)

    df_clean, num_cols, cat_cols = clean_and_coerce_features(X_df)

    def _eval_split(tr_idx: np.ndarray, va_idx: Optional[np.ndarray], te_idx: np.ndarray) -> Dict[str, Any]:
        prep = _fit_transform_on_indices(
            df_clean=df_clean,
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            y=y,
            train_idx=tr_idx,
            test_idx=te_idx,
            groups=session_ids,
            n_pca=16,
            random_state=random_state,
            split_mode="cross_session",
        )
        # Also transform validation split if present using train-fitted pipeline
        X_va_stateless = None
        if va_idx is not None and len(va_idx) > 0:
            prep_va = _fit_transform_on_indices(
                df_clean=df_clean,
                numeric_cols=num_cols,
                categorical_cols=cat_cols,
                y=y,
                train_idx=tr_idx,
                test_idx=va_idx,
                groups=session_ids,
                n_pca=16,
                random_state=random_state,
                split_mode="cross_session_val",
            )
            X_va_stateless = prep_va.X_test_raw

        def _fit_score(X_tr_m: np.ndarray, X_va_m: Optional[np.ndarray], X_te_m: np.ndarray) -> Dict[str, Any]:
            clf = clone(rf_template)
            clf.fit(X_tr_m, y[tr_idx])
            val_thr = 0.50
            if X_va_m is not None and len(np.unique(y[va_idx])) == 2:
                val_probs = clf.predict_proba(X_va_m)[:, 1]
                val_thr = _tune_threshold_on_val(val_probs, y[va_idx])
            te_probs = clf.predict_proba(X_te_m)[:, 1]
            te_preds_05 = clf.predict(X_te_m)
            te_preds_vt = (te_probs >= val_thr).astype(int)
            test_prev = float((y[te_idx] == 1).mean())
            pr = float(average_precision_score(y[te_idx], te_probs)) if len(np.unique(y[te_idx])) == 2 else float("nan")
            roc = float(roc_auc_score(y[te_idx], te_probs)) if len(np.unique(y[te_idx])) == 2 else float("nan")
            return {
                "rf_f1_default05": round(float(f1_score(y[te_idx], te_preds_05, zero_division=0)), 4),
                "rf_f1_val_tuned": round(float(f1_score(y[te_idx], te_preds_vt, zero_division=0)), 4),
                "val_threshold": val_thr,
                "pr_auc": round(pr, 4),
                "roc_auc": round(roc, 4),
                "pr_auc_lift_over_chance": round(pr - test_prev, 4),
            }

        res_stateless = _fit_score(prep.X_train_raw, X_va_stateless, prep.X_test_raw)
        res_stateful = _fit_score(
            X_sf_all[tr_idx], X_sf_all[va_idx] if va_idx is not None else None, X_sf_all[te_idx]
        )
        X_comb_tr = np.hstack([prep.X_train_raw, X_sf_all[tr_idx]])
        X_comb_va = np.hstack([X_va_stateless, X_sf_all[va_idx]]) if X_va_stateless is not None else None
        X_comb_te = np.hstack([prep.X_test_raw, X_sf_all[te_idx]])
        res_combined = _fit_score(X_comb_tr, X_comb_va, X_comb_te)
        res_rule = _eval_arpwatch_rule(sf_all_df.iloc[te_idx], y[te_idx], sf_info_ref)

        return {
            "train_rows": int(len(tr_idx)),
            "val_rows": int(len(va_idx)) if va_idx is not None else 0,
            "test_rows": int(len(te_idx)),
            "train_mitm_pct": round(float((y[tr_idx] == 1).mean()), 4),
            "test_mitm_pct": round(float((y[te_idx] == 1).mean()), 4),
            "stateless_only": res_stateless,
            "stateful_only": res_stateful,
            "stateless_plus_stateful": res_combined,
            "arpwatch_rule_baseline": res_rule,
        }

    # 1. Primary True Cross-Session Split: Train = S1+S2, Val = S3, Blind Held-Out Test = S4
    primary_out: Dict[str, Any] = {}
    if set([1, 2, 3, 4]).issubset(set(unique_sessions)):
        tr_idx = np.where(np.isin(session_ids, [1, 2]))[0]
        va_idx = np.where(session_ids == 3)[0]
        te_idx = np.where(session_ids == 4)[0]
        primary_out = _eval_split(tr_idx, va_idx, te_idx)
        primary_out["split_spec"] = "Train=Sessions 1+2, Val(threshold)=Session 3, Blind Test=Session 4"
    elif len(unique_sessions) >= 2:
        tr_idx = np.where(np.isin(session_ids, unique_sessions[:-1]))[0]
        te_idx = np.where(session_ids == unique_sessions[-1])[0]
        primary_out = _eval_split(tr_idx, None, te_idx)
        primary_out["split_spec"] = f"Train=Sessions {unique_sessions[:-1]}, Blind Test=Session {unique_sessions[-1]}"

    # 2. Full Cross-Session Generalization Matrix (Train on Session i, Test on Session j)
    matrix_rows: List[Dict[str, Any]] = []
    for s_tr in unique_sessions:
        tr_i = np.where(session_ids == s_tr)[0]
        for s_te in unique_sessions:
            te_j = np.where(session_ids == s_te)[0]
            if len(np.unique(y[tr_i])) < 2 or len(np.unique(y[te_j])) < 2:
                continue
            r = _eval_split(tr_i, None, te_j)
            matrix_rows.append(
                {
                    "train_session": int(s_tr),
                    "test_session": int(s_te),
                    "same_session": bool(s_tr == s_te),
                    "stateless_f1": r["stateless_only"]["rf_f1_default05"],
                    "stateless_pr_auc": r["stateless_only"]["pr_auc"],
                    "combined_f1": r["stateless_plus_stateful"]["rf_f1_default05"],
                    "combined_pr_auc": r["stateless_plus_stateful"]["pr_auc"],
                    "arpwatch_f1": r["arpwatch_rule_baseline"]["rf_f1_default05"],
                }
            )

    return {
        "sessions_loaded": unique_sessions,
        "primary_cross_session_split": primary_out,
        "cross_session_matrix": matrix_rows,
    }
