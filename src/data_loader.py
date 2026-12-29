"""Dataset loaders for Systems A (Edge-IIoTset), B (CIC MitM), C (CICIoT2023), and D (ToN-IoT)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


EDGE_IIOT_LABEL_COLS = ["Attack_label", "Attack_type"]
EDGE_IIOT_IDENTIFIER_COLS = [
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "http.file_data",
    "http.request.full_uri",
    "icmp.transmit_timestamp",
    "http.request.uri.query",
    "tcp.options",
    "tcp.payload",
    "tcp.srcport",
    "tcp.dstport",
    "udp.port",
    "mqtt.msg",
]
EDGE_IIOT_DROP_COLS = EDGE_IIOT_IDENTIFIER_COLS + EDGE_IIOT_LABEL_COLS

CIC_MITM_LABEL_COLS = ["Label"]
CIC_MITM_IDENTIFIER_COLS = [
    "id",
    "expiration_id",
    "src_ip",
    "dst_ip",
    "src_mac",
    "dst_mac",
    "src_oui",
    "dst_oui",
    "src_port",
    "dst_port",
    "bidirectional_first_seen_ms",
    "bidirectional_last_seen_ms",
    "src2dst_first_seen_ms",
    "src2dst_last_seen_ms",
    "dst2src_first_seen_ms",
    "dst2src_last_seen_ms",
    "requested_server_name",
    "client_fingerprint",
    "server_fingerprint",
    "user_agent",
    "content_type",
]
CIC_MITM_DROP_COLS = CIC_MITM_IDENTIFIER_COLS + CIC_MITM_LABEL_COLS

CICIOT2023_IDENTIFIER_COLS = [
    "flow_id",
    "src_ip",
    "dst_ip",
    "src_mac",
    "dst_mac",
    "src_port",
    "dst_port",
    "timestamp",
    "Timestamp",
]

TONIOT_LABEL_COLS = ["label", "type"]
TONIOT_IDENTIFIER_COLS = [
    "ts",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "http_uri",
    "http_user_agent",
    "dns_query",
    "ssl_subject",
    "ssl_issuer",
]
TONIOT_DROP_COLS = TONIOT_IDENTIFIER_COLS + TONIOT_LABEL_COLS

# Stage 5 indirect-shortcut ablation target sets per system
SYSTEM_A_SHORTCUT_PREFIXES = ("tcp.flags", "tcp.checksum")
SYSTEM_A_SHORTCUT_RAW_COLS = {"tcp.flags", "tcp.checksum"}
SYSTEM_B_SHORTCUT_RAW_COLS = {
    "requested_server_name",
    "user_agent",
    "client_fingerprint",
    "server_fingerprint",
    "content_type",
    "application_name",
    "application_category_name",
}
SYSTEM_C_SHORTCUT_RAW_COLS = {
    "arp",
    "dns",
    "http",
    "https",
    "llc",
    "ipv",
    "protocol type",
    "header_length",
}
SYSTEM_D_SHORTCUT_RAW_COLS = {
    "service",
    "http_user_agent",
    "http_uri",
    "dns_query",
    "ssl_subject",
    "ssl_issuer",
    "weird_name",
    "weird_addl",
    "weird_notice",
    "http_orig_mime_types",
    "http_resp_mime_types",
}
SYSTEM_E_SHORTCUT_RAW_COLS = {
    "tcp.flags",
    "arp.isgratuitous",
    "dns.flags.response",
}


def get_shortcut_spec(system_name: str) -> Tuple[set[str], Tuple[str, ...]]:
    """Return (raw_drop_cols, ohe_drop_prefixes) for Stage 5 indirect-shortcut ablation."""
    if system_name == "System A":
        return SYSTEM_A_SHORTCUT_RAW_COLS, SYSTEM_A_SHORTCUT_PREFIXES
    if system_name == "System B":
        return SYSTEM_B_SHORTCUT_RAW_COLS, tuple(SYSTEM_B_SHORTCUT_RAW_COLS)
    if system_name == "System C":
        return SYSTEM_C_SHORTCUT_RAW_COLS, tuple(SYSTEM_C_SHORTCUT_RAW_COLS)
    if system_name == "System D":
        return SYSTEM_D_SHORTCUT_RAW_COLS, tuple(SYSTEM_D_SHORTCUT_RAW_COLS)
    return SYSTEM_E_SHORTCUT_RAW_COLS, ("tcp.flags",)


def build_raw_columns_inventory(df: pd.DataFrame, system_name: str, dataset_name: str) -> Dict[str, Any]:
    """Record complete raw CSV column inventory before any stripping."""
    cols = [str(c) for c in df.columns]
    cols_lower = {c.lower(): c for c in cols}
    detected_ip = [c for c in cols if "ip" in c.lower() or "ipv4" in c.lower()]
    detected_mac = [c for c in cols if "mac" in c.lower() or "oui" in c.lower() or c.lower() in ("eth.src", "eth.dst")]
    detected_arp = [c for c in cols if "arp" in c.lower()]
    detected_time = [
        c for c in cols if any(tok in c.lower() for tok in ("time", "seen_ms", "timestamp")) or c.lower() == "ts"
    ]
    return {
        "system": system_name,
        "dataset": dataset_name,
        "n_raw_columns": len(cols),
        "raw_columns": cols,
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "detected_identifier_or_l2_columns": {
            "ip_columns": detected_ip,
            "mac_or_oui_columns": detected_mac,
            "arp_columns": detected_arp,
            "timestamp_columns": detected_time,
        },
        "has_src_mac_and_src_ip": (
            ("src_mac" in cols_lower and "src_ip" in cols_lower)
            or ("eth.src" in cols_lower and ("ip.src" in cols_lower or "arp.src.proto_ipv4" in cols_lower))
        ),
    }


def _extract_timestamps_from_df(df: pd.DataFrame) -> Tuple[np.ndarray | None, str | None]:
    """Extract numeric timestamp vector (ms or epoch seconds) for chronological/rolling sorting."""
    for cand in (
        "bidirectional_first_seen_ms",
        "src2dst_first_seen_ms",
        "bidirectional_last_seen_ms",
        "frame.time_epoch",
        "frame.time",
        "ts",
        "Timestamp",
        "timestamp",
    ):
        if cand in df.columns:
            ts_num = pd.to_numeric(df[cand], errors="coerce")
            if ts_num.notna().mean() >= 0.80:
                med = float(ts_num.median()) if ts_num.notna().any() else 0.0
                return ts_num.fillna(med).values.astype(np.float64), cand
            parsed = pd.to_datetime(df[cand], errors="coerce")
            if parsed.notna().mean() >= 0.80:
                epoch_ms = (parsed.astype("int64") / 1e6).astype(np.float64)
                valid_mask = parsed.notna().values
                med = float(np.median(epoch_ms[valid_mask])) if valid_mask.any() else 0.0
                epoch_ms = np.where(valid_mask, epoch_ms, med)
                return epoch_ms, cand
    return None, None


def _download_first_available_kaggle(slugs: Tuple[str, ...]) -> Tuple[Path, str]:
    """Download from the first available Kaggle dataset slug."""
    import kagglehub

    last_err: Exception | None = None
    for slug in slugs:
        try:
            root = Path(kagglehub.dataset_download(slug))
            return root, slug
        except Exception as exc:
            last_err = exc
            print(f"[INFO] Kaggle slug '{slug}' unavailable ({exc}); trying fallback...", flush=True)
    raise RuntimeError(f"All Kaggle dataset slugs failed: {slugs}. Last error: {last_err}")


def load_system_a_edge_iiot(
    normal_per_file: int = 1200,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Load Edge-IIoTset MitM traffic + stratified normal traffic across ALL sensor CSVs."""
    import kagglehub

    dataset_root = Path(
        kagglehub.dataset_download(
            "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot"
        )
    )

    mitm_matches = list(dataset_root.rglob("MITM_attack.csv"))
    if not mitm_matches:
        raise FileNotFoundError(f"MITM_attack.csv not found under {dataset_root}")
    df_mitm = pd.read_csv(mitm_matches[0], low_memory=False)
    df_mitm.columns = df_mitm.columns.str.strip()
    df_mitm["Attack_label"] = 1

    normal_root = mitm_matches[0].parent.parent / "Normal traffic"
    normal_csvs = sorted(normal_root.rglob("*.csv"))
    if not normal_csvs:
        raise FileNotFoundError(f"No Normal traffic CSVs found under {normal_root}")

    normal_frames = []
    sensors_loaded = []
    for csv_path in normal_csvs:
        df_sensor = pd.read_csv(csv_path, low_memory=False)
        df_sensor.columns = df_sensor.columns.str.strip()
        n_take = min(normal_per_file, len(df_sensor))
        df_sampled = df_sensor.sample(n=n_take, random_state=random_state)
        df_sampled["Attack_label"] = 0
        normal_frames.append(df_sampled)
        sensors_loaded.append(csv_path.stem)

    df_normal = pd.concat(normal_frames, ignore_index=True)
    df_all = pd.concat([df_mitm, df_normal], ignore_index=True)

    raw_inventory = build_raw_columns_inventory(df_all, "System A", "Edge-IIoTset")
    y = df_all["Attack_label"].astype(int).values
    timestamps, ts_col = _extract_timestamps_from_df(df_all)

    drop_labels = [c for c in EDGE_IIOT_LABEL_COLS if c in df_all.columns]
    raw_unstripped_df = df_all.drop(columns=drop_labels)

    drop_existing = [c for c in EDGE_IIOT_DROP_COLS if c in df_all.columns]
    X_df = df_all.drop(columns=drop_existing)

    meta = {
        "system": "System A",
        "dataset": "Edge-IIoTset",
        "network_type": "IoT/IIoT (MQTT, Modbus, Sensors)",
        "attack_types": "DNS + ARP Spoofing (MitM)",
        "sensors_included": len(sensors_loaded),
        "raw_total_rows": int(len(df_all)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": raw_unstripped_df,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "capture_level_arp_protocol",
            "description": "Edge-IIoTset: capture-level ARP/protocol & host IP rolling features (no L2 MAC column)",
        },
        "timestamps": timestamps,
        "timestamp_col": ts_col,
    }
    return X_df, y, meta


def load_system_b_cic_mitm(
    max_rows: int | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Load CIC MitM ARP Spoofing smart-home IoT LAN (UNSW/CIC MitM) dataset with identifier leakage removed."""
    import kagglehub

    dataset_root = Path(
        kagglehub.dataset_download(
            "mizanunswcyber/arp-spoofing-based-mitm-attack-dataset"
        )
    )
    csv_matches = list(dataset_root.rglob("CIC_MITM_ArpSpoofing_All_Labelled.csv"))
    if not csv_matches:
        csv_matches = list(dataset_root.rglob("*.csv"))
    if not csv_matches:
        raise FileNotFoundError(f"CIC MitM CSV not found under {dataset_root}")

    df = pd.read_csv(csv_matches[0], low_memory=False)
    df.columns = df.columns.str.strip()

    raw_inventory = build_raw_columns_inventory(df, "System B", "CIC MitM ARP Spoofing")

    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    raw_labels = df[label_col].astype(str).str.strip().str.lower()
    is_benign = raw_labels.isin({"0", "benign", "normal", "false"})
    y = (~is_benign).astype(int).values

    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(df), size=max_rows, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
        y = y[idx]

    timestamps, ts_col = _extract_timestamps_from_df(df)
    raw_unstripped_df = df.drop(columns=[label_col]) if label_col in df.columns else df.copy()

    drop_existing = [c for c in CIC_MITM_DROP_COLS if c in df.columns]
    if label_col not in drop_existing and label_col in df.columns:
        drop_existing.append(label_col)
    X_df = df.drop(columns=drop_existing)

    meta = {
        "system": "System B",
        "dataset": "CIC MitM ARP Spoofing",
        "network_type": "Smart-Home IoT LAN (UNSW/CIC MitM)",
        "attack_types": "ARP Spoofing (MitM)",
        "sensors_included": 1,
        "raw_total_rows": int(len(df)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": raw_unstripped_df,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "true_l2_mac_ip",
            "description": "Smart-Home IoT LAN (UNSW/CIC MitM): true Layer-2 MAC-IP causal streaming stateful features",
        },
        "timestamps": timestamps,
        "timestamp_col": ts_col,
    }
    return X_df, y, meta


def load_system_c_ciciot2023(
    max_mitm: int = 25_000,
    max_benign: int = 25_000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Load CICIoT2023 MITM-ArpSpoofing + DNS_Spoofing vs. stratified BenignTraffic (capped 25k/25k)."""
    override = os.environ.get("CICIOT2023_KAGGLE_SLUG")
    slugs = (
        (override,)
        if override
        else (
            "madhavmalhotra/unb-cic-iot-dataset",
            "agungpambudi/ciciot2023",
            "subhajournal/iotintrusion",
            "nikitamanaenkov/large-scale-attacks-in-iot-environment",
        )
    )
    dataset_root, used_slug = _download_first_available_kaggle(slugs)
    csv_files = sorted(dataset_root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {dataset_root} (slug={used_slug})")

    # Stream CSVs deterministically to cap memory & CPU runtime on Colab
    rng = np.random.default_rng(random_state)
    file_order = list(csv_files)
    if len(file_order) > 1:
        rng.shuffle(file_order)

    mitm_chunks: List[pd.DataFrame] = []
    benign_chunks: List[pd.DataFrame] = []
    mitm_collected = 0
    benign_collected = 0
    label_col_found: str | None = None
    raw_inventory: Dict[str, Any] | None = None

    for csv_path in file_order:
        if mitm_collected >= max_mitm and benign_collected >= max_benign:
            break
        try:
            for chunk in pd.read_csv(csv_path, chunksize=100_000, low_memory=False):
                chunk.columns = chunk.columns.str.strip()
                if label_col_found is None:
                    for cand in ("label", "Label", "Attack_type", "attack_cat"):
                        if cand in chunk.columns:
                            label_col_found = cand
                            break
                    if label_col_found is None:
                        label_col_found = chunk.columns[-1]
                    raw_inventory = build_raw_columns_inventory(chunk, "System C", f"CICIoT2023 ({used_slug})")

                lbl = chunk[label_col_found].astype(str).str.strip().str.lower()
                mitm_mask = lbl.str.contains("mitm|arpspoof|arp_spoof|dns_spoof|dnsspoof", regex=True)
                benign_mask = lbl.str.contains("benign|normal", regex=True) & (~mitm_mask)

                if mitm_collected < max_mitm and mitm_mask.any():
                    sub_m = chunk.loc[mitm_mask]
                    need = max_mitm - mitm_collected
                    if len(sub_m) > need:
                        sub_m = sub_m.sample(n=need, random_state=random_state)
                    mitm_chunks.append(sub_m)
                    mitm_collected += len(sub_m)

                if benign_collected < max_benign and benign_mask.any():
                    sub_b = chunk.loc[benign_mask]
                    need = max_benign - benign_collected
                    if len(sub_b) > need:
                        sub_b = sub_b.sample(n=need, random_state=random_state)
                    benign_chunks.append(sub_b)
                    benign_collected += len(sub_b)

                if mitm_collected >= max_mitm and benign_collected >= max_benign:
                    break
        except Exception as exc:
            print(f"[WARNING] Skipping unreadable CICIoT2023 file {csv_path.name}: {exc}", flush=True)

    if not mitm_chunks or not benign_chunks:
        raise RuntimeError(
            f"CICIoT2023 loader found mitm={mitm_collected}, benign={benign_collected} under {dataset_root}"
        )

    df_m = pd.concat(mitm_chunks, ignore_index=True)
    df_b = pd.concat(benign_chunks, ignore_index=True)
    if len(df_m) > max_mitm:
        df_m = df_m.sample(n=max_mitm, random_state=random_state).reset_index(drop=True)
    if len(df_b) > max_benign:
        df_b = df_b.sample(n=max_benign, random_state=random_state).reset_index(drop=True)

    df_all = pd.concat([df_m, df_b], ignore_index=True)
    y = np.array([1] * len(df_m) + [0] * len(df_b), dtype=int)

    if raw_inventory is None:
        raw_inventory = build_raw_columns_inventory(df_all, "System C", f"CICIoT2023 ({used_slug})")

    timestamps, ts_col = _extract_timestamps_from_df(df_all)
    drop_labels = [label_col_found] if (label_col_found and label_col_found in df_all.columns) else []
    raw_unstripped_df = df_all.drop(columns=drop_labels)

    drop_ids = [c for c in CICIOT2023_IDENTIFIER_COLS if c in raw_unstripped_df.columns]
    X_df = raw_unstripped_df.drop(columns=drop_ids)

    meta = {
        "system": "System C",
        "dataset": "CICIoT2023 (MitM)",
        "kaggle_slug": used_slug,
        "network_type": "IoT Testbed (105 Real IoT Devices)",
        "attack_types": "MITM-ArpSpoofing + DNS_Spoofing",
        "sensors_included": 105,
        "raw_total_rows": int(len(df_all)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": raw_unstripped_df,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "identifier_free",
            "description": "CICIoT2023: identifier-free aggregated flow statistics (no raw IP/MAC/timestamp columns)",
        },
        "timestamps": timestamps,
        "timestamp_col": ts_col,
    }
    return X_df, y, meta


def load_system_d_ton_iot(
    max_mitm: int = 25_000,
    max_normal: int = 25_000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Load ToN-IoT Network MitM vs. stratified Normal flows (capped 25k/25k)."""
    override = os.environ.get("TONIOT_KAGGLE_SLUG")
    slugs = (
        (override,)
        if override
        else (
            "arnobbhowmik/ton-iot-network-dataset",
            "dhoogla/toniot",
            "siddhant/train-test-network-csv",
        )
    )
    dataset_root, used_slug = _download_first_available_kaggle(slugs)

    # Prefer train_test_network.csv, then any network CSV
    csv_matches = list(dataset_root.rglob("train_test_network.csv"))
    if not csv_matches:
        csv_matches = sorted(dataset_root.rglob("*network*.csv")) or sorted(dataset_root.rglob("*.csv"))
    if not csv_matches:
        raise FileNotFoundError(f"No ToN-IoT CSV found under {dataset_root} (slug={used_slug})")

    df = pd.read_csv(csv_matches[0], low_memory=False)
    df.columns = df.columns.str.strip()
    raw_inventory = build_raw_columns_inventory(df, "System D", f"ToN-IoT Network ({used_slug})")

    # Identify attack-type column ('type' in standard ToN-IoT)
    type_col = None
    for cand in ("type", "Type", "attack_cat", "Attack_type", "Label"):
        if cand in df.columns:
            type_col = cand
            break
    if type_col is None:
        raise ValueError(f"Could not find attack type column in ToN-IoT CSV columns: {list(df.columns)}")

    t_vals = df[type_col].astype(str).str.strip().str.lower()
    df_mitm = df.loc[t_vals.str.contains("mitm", regex=False)].copy()
    df_norm = df.loc[t_vals.isin({"normal", "benign", "0"})].copy()

    if len(df_mitm) == 0 or len(df_norm) == 0:
        raise RuntimeError(f"ToN-IoT found mitm={len(df_mitm)}, normal={len(df_norm)} in {csv_matches[0].name}")

    if len(df_mitm) > max_mitm:
        df_mitm = df_mitm.sample(n=max_mitm, random_state=random_state)
    if len(df_norm) > max_normal:
        df_norm = df_norm.sample(n=max_normal, random_state=random_state)

    df_all = pd.concat([df_mitm, df_norm], ignore_index=True)
    y = np.array([1] * len(df_mitm) + [0] * len(df_norm), dtype=int)

    timestamps, ts_col = _extract_timestamps_from_df(df_all)
    drop_labels = [c for c in TONIOT_LABEL_COLS if c in df_all.columns]
    if type_col not in drop_labels:
        drop_labels.append(type_col)
    raw_unstripped_df = df_all.drop(columns=drop_labels)

    drop_existing = [c for c in TONIOT_DROP_COLS if c in df_all.columns]
    if type_col not in drop_existing:
        drop_existing.append(type_col)
    X_df = df_all.drop(columns=drop_existing)

    meta = {
        "system": "System D",
        "dataset": "ToN-IoT Network (MitM)",
        "kaggle_slug": used_slug,
        "network_type": "UNSW Cyber Range IoT/IIoT Network",
        "attack_types": "MitM (Network Telemetry)",
        "sensors_included": 1,
        "raw_total_rows": int(len(df_all)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": raw_unstripped_df,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": {
            "category": "host_ip_fanin_fanout",
            "description": "ToN-IoT: host-level IP burst & fan-in/fan-out causal streaming stateful features (no L2 MAC)",
        },
        "timestamps": timestamps,
        "timestamp_col": ts_col,
    }
    return X_df, y, meta


def generate_synthetic_system(
    system_name: str,
    n_samples: int = 2400,
    mitm_ratio: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Generate realistic synthetic tabular traffic for Systems A/B/C/D in offline --synthetic-test."""
    rng = np.random.default_rng(random_state)
    n_mitm = int(n_samples * mitm_ratio)
    n_norm = n_samples - n_mitm
    y = np.array([0] * n_norm + [1] * n_mitm, dtype=int)

    if system_name == "System A":
        num_cols = [
            "arp.opcode", "arp.hw.size", "tcp.ack", "tcp.ack_raw",
            "tcp.connection.rst", "tcp.connection.syn", "tcp.flags.ack",
            "tcp.len", "tcp.seq", "udp.stream", "udp.time_delta",
            "dns.qry.type", "dns.retransmission", "mqtt.len",
            "mqtt.msgtype", "mqtt.topic_len", "mqtt.ver", "mbtcp.len",
        ]
        cat_cols = ["mqtt.protoname", "http.request.method", "tcp.flags", "tcp.checksum"]
        cat_vals = [
            ["MQTT", "NONE", "MODBUS"],
            ["GET", "POST", "NONE"],
            ["0", "0x0010", "0x0018"],
            ["0", "0x1a2b", "0x3c4d"],
        ]
    elif system_name == "System C":
        num_cols = [
            "flow_duration", "Header_Length", "Protocol Type", "Duration",
            "Rate", "Srate", "Drate", "syn_flag_number", "ack_flag_number",
            "psh_flag_number", "rst_flag_number", "ARP", "DNS", "HTTP",
            "Tot sum", "Min", "Max", "AVG", "Std", "IAT", "Magnitude",
        ]
        cat_cols = []
        cat_vals = []
    elif system_name == "System D":
        num_cols = [
            "duration", "src_bytes", "dst_bytes", "missed_bytes",
            "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
            "dns_qclass", "dns_qtype", "dns_rcode", "http_request_body_len",
            "http_response_body_len", "http_status_code",
        ]
        cat_cols = ["proto", "service", "conn_state"]
        cat_vals = [["tcp", "udp", "icmp"], ["-", "dns", "http", "ssl"], ["SF", "S0", "REJ", "RSTO"]]
    else:
        num_cols = [
            "bidirectional_duration_ms", "bidirectional_packets", "bidirectional_bytes",
            "src2dst_packets", "src2dst_bytes", "dst2src_packets", "dst2src_bytes",
            "bidirectional_mean_ps", "bidirectional_stddev_ps", "bidirectional_mean_piat_ms",
            "bidirectional_syn_packets", "bidirectional_ack_packets",
            "bidirectional_psh_packets", "bidirectional_rst_packets",
            "bidirectional_fin_packets", "bidirectional_urg_packets",
            "bidirectional_ece_packets", "bidirectional_cwr_packets",
        ]
        cat_cols = ["application_name", "application_category_name"]
        cat_vals = [["TLS", "HTTP", "DNS", "ARP"], ["Web", "Network", "System"]]

    data = {}
    for j, col in enumerate(num_cols):
        shift = 0.8 if j < 5 else 0.15
        vals_norm = rng.normal(loc=0.0, scale=1.0, size=n_norm)
        vals_mitm = rng.normal(loc=shift, scale=1.1, size=n_mitm)
        vals = np.concatenate([vals_norm, vals_mitm])
        if j == 0:
            data[col] = ["0" if v < 0 else f"{v:.2f}" for v in vals]
        else:
            data[col] = vals

    for col, choices in zip(cat_cols, cat_vals):
        p_norm = np.ones(len(choices)) / len(choices)
        p_mitm = np.linspace(0.55, 0.08, len(choices))
        p_mitm = p_mitm / p_mitm.sum()
        c0 = rng.choice(choices, size=n_norm, p=p_norm)
        c1 = rng.choice(choices, size=n_mitm, p=p_mitm)
        data[col] = np.concatenate([c0, c1])

    df = pd.DataFrame(data)
    dup_idx = rng.choice(len(df), size=min(120, len(df) // 10), replace=False)
    df_dup = df.iloc[dup_idx].copy()
    y_dup = y[dup_idx].copy()

    near_idx = rng.choice(len(df), size=min(120, len(df) // 10), replace=False)
    df_near = df.iloc[near_idx].copy()
    for col in num_cols[1:]:
        df_near[col] = df_near[col].astype(float) + rng.normal(0.0, 1e-4, size=len(df_near))
    y_near = y[near_idx].copy()

    df = pd.concat([df, df_dup, df_near], ignore_index=True)
    y = np.concatenate([y, y_dup, y_near])

    raw_unstripped_df = df.copy()
    n_tot = len(df)
    base_ts = np.linspace(1_700_000_000_000.0, 1_700_003_600_000.0, n_tot)
    ts_arr = base_ts[rng.permutation(n_tot)]
    timestamp_col = None

    if system_name == "System A":
        raw_unstripped_df["frame.time"] = ts_arr
        raw_unstripped_df["ip.src_host"] = [
            f"192.168.1.{10 + (i % 4)}" if lbl == 1 else f"192.168.0.{20 + (i % 25)}"
            for i, lbl in enumerate(y)
        ]
        raw_unstripped_df["ip.dst_host"] = [
            f"192.168.1.{1 + (i % 12)}" if lbl == 1 else f"192.168.0.{1 + (i % 5)}"
            for i, lbl in enumerate(y)
        ]
        raw_unstripped_df["arp.src.proto_ipv4"] = ["192.168.1.1" if lbl == 1 else "0" for lbl in y]
        raw_unstripped_df["arp.dst.proto_ipv4"] = [
            "192.168.1.1" if (lbl == 1 and i % 2 == 0) else "0" for i, lbl in enumerate(y)
        ]
        timestamp_col = "frame.time"
    elif system_name == "System B":
        raw_unstripped_df["bidirectional_first_seen_ms"] = ts_arr
        src_ips, dst_ips, src_macs, dst_macs = [], [], [], []
        for i, lbl in enumerate(y):
            if lbl == 1:
                src_ips.append(f"10.0.0.{1 + (i % 3)}")
                src_macs.append("aa:bb:cc:dd:ee:01" if (i % 2 == 0) else "de:ad:be:ef:00:99")
                dst_ips.append(f"10.0.0.{10 + (i % 20)}")
            else:
                h = 20 + (i % 30)
                src_ips.append(f"10.0.0.{h}")
                src_macs.append(f"00:11:22:33:44:{h:02x}")
                dst_ips.append(f"10.0.0.{1 + (i % 5)}")
            dst_macs.append("ff:ff:ff:ff:ff:ff" if lbl == 1 else "00:11:22:33:44:01")
        raw_unstripped_df["src_ip"] = src_ips
        raw_unstripped_df["dst_ip"] = dst_ips
        raw_unstripped_df["src_mac"] = src_macs
        raw_unstripped_df["dst_mac"] = dst_macs
        timestamp_col = "bidirectional_first_seen_ms"
    elif system_name == "System D":
        raw_unstripped_df["ts"] = ts_arr / 1000.0
        raw_unstripped_df["src_ip"] = [
            f"172.16.1.{1 + (i % 3)}" if lbl == 1 else f"172.16.0.{20 + (i % 30)}"
            for i, lbl in enumerate(y)
        ]
        raw_unstripped_df["dst_ip"] = [
            f"172.16.1.{10 + (i % 18)}" if lbl == 1 else f"172.16.0.{1 + (i % 4)}"
            for i, lbl in enumerate(y)
        ]
        timestamp_col = "ts"
    else:
        # System C (CICIoT2023): pure stateless aggregated flow features (no raw IP/MAC/timestamp)
        ts_arr = None
        timestamp_col = None

    raw_inventory = build_raw_columns_inventory(
        raw_unstripped_df, system_name, f"Synthetic-{system_name}"
    )

    net_map = {
        "System A": ("IoT/IIoT", "DNS + ARP (Synthetic)"),
        "System B": ("Smart-Home IoT LAN (UNSW/CIC MitM)", "ARP (Synthetic)"),
        "System C": ("IoT Testbed (CICIoT2023)", "ARP + DNS Spoofing (Synthetic)"),
        "System D": ("UNSW Cyber Range (ToN-IoT)", "MitM (Synthetic)"),
    }
    prov_map = {
        "System A": {"category": "capture_level_arp_protocol", "description": "Synthetic Edge-IIoTset ARP/IP stateful"},
        "System B": {"category": "true_l2_mac_ip", "description": "Synthetic Smart-Home IoT LAN (UNSW/CIC MitM) L2 MAC-IP stateful"},
        "System C": {"category": "identifier_free", "description": "Synthetic CICIoT2023 identifier-free"},
        "System D": {"category": "host_ip_fanin_fanout", "description": "Synthetic ToN-IoT host IP fan-in/fan-out stateful"},
    }
    net_t, att_t = net_map.get(system_name, ("Network", "MitM (Synthetic)"))

    meta = {
        "system": system_name,
        "dataset": f"Synthetic-{system_name}",
        "network_type": net_t,
        "attack_types": att_t,
        "sensors_included": 5 if system_name == "System A" else 1,
        "raw_total_rows": int(len(df)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
        "raw_unstripped_df": raw_unstripped_df,
        "raw_columns_inventory": raw_inventory,
        "stateful_provenance": prov_map.get(system_name, {"category": "unknown", "description": "Synthetic"}),
        "timestamps": ts_arr,
        "timestamp_col": timestamp_col,
    }
    return df, y, meta
