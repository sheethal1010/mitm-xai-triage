"""Dataset loaders for System A (Edge-IIoTset) and System B (CIC MitM ARP Spoofing)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


EDGE_IIOT_DROP_COLS = [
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
    "Attack_label",
    "Attack_type",
]

CIC_MITM_DROP_COLS = [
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
    "Label",
]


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

    y = df_all["Attack_label"].astype(int).values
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
    }
    return X_df, y, meta


def load_system_b_cic_mitm(
    max_rows: int | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Load CIC MitM ARP Spoofing enterprise dataset with identifier leakage removed."""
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

    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    raw_labels = df[label_col].astype(str).str.strip().str.lower()
    # Map benign/normal -> 0, attack/spoofing/mitm -> 1
    is_benign = raw_labels.isin({"0", "benign", "normal", "false"})
    y = (~is_benign).astype(int).values

    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(df), size=max_rows, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
        y = y[idx]

    drop_existing = [c for c in CIC_MITM_DROP_COLS if c in df.columns]
    if label_col not in drop_existing and label_col in df.columns:
        drop_existing.append(label_col)
    X_df = df.drop(columns=drop_existing)

    meta = {
        "system": "System B",
        "dataset": "CIC MitM ARP Spoofing",
        "network_type": "Enterprise LAN (TCP/IP, ARP)",
        "attack_types": "ARP Spoofing (MitM)",
        "sensors_included": 1,
        "raw_total_rows": int(len(df)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
    }
    return X_df, y, meta


def generate_synthetic_system(
    system_name: str,
    n_samples: int = 2400,
    mitm_ratio: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Generate realistic synthetic tabular traffic for offline CI/smoke testing."""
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
        cat_cols = ["mqtt.protoname", "http.request.method"]
        cat_vals = [["MQTT", "NONE", "MODBUS"], ["GET", "POST", "NONE"]]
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
        # Deliberately test string-vs-float robustness on first column
        if j == 0:
            data[col] = ["0" if v < 0 else f"{v:.2f}" for v in vals]
        else:
            data[col] = vals

    for col, choices in zip(cat_cols, cat_vals):
        p_norm = np.ones(len(choices)) / len(choices)
        p_mitm = np.linspace(0.5, 0.1, len(choices))
        p_mitm = p_mitm / p_mitm.sum()
        c0 = rng.choice(choices, size=n_norm, p=p_norm)
        c1 = rng.choice(choices, size=n_mitm, p=p_mitm)
        data[col] = np.concatenate([c0, c1])

    df = pd.DataFrame(data)
    # Add realistic duplicates to verify GroupShuffleSplit prevents leakage
    dup_idx = rng.choice(len(df), size=120, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    y = np.concatenate([y, y[dup_idx]])

    meta = {
        "system": system_name,
        "dataset": f"Synthetic-{system_name}",
        "network_type": "IoT/IIoT" if system_name == "System A" else "Enterprise LAN",
        "attack_types": "DNS + ARP (Synthetic)" if system_name == "System A" else "ARP (Synthetic)",
        "sensors_included": 5 if system_name == "System A" else 1,
        "raw_total_rows": int(len(df)),
        "raw_mitm_rows": int((y == 1).sum()),
        "raw_benign_rows": int((y == 0).sum()),
    }
    return df, y, meta
