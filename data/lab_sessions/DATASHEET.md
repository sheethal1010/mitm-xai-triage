# Datasheet: Multi-Session VMware MitM Lab Capture (System E, Sessions 1–6)

## 1. Motivation & Experimental Purpose
This 6-session local lab dataset (**System E**) was captured to test **true cross-session and cross-tool generalization** of Man-in-the-Middle (ARP and DNS spoofing) detectors under realistic confounding conditions absent from public static CSV benchmarks:
- **Per-session MAC rotation** across all 6 sessions (preventing host/MAC identity memorization).
- **Multiple independent attack tools & cadences**: `dsniff` (`arpspoof` + `dnsspoof`), `ettercap`, and custom `scapy` low-and-slow ARP spoofing.
- **Explicit benign ARP churn stress windows** (`Benign_GARP_Churn` in Sessions 5 & 6) to measure false-positive rates (FPR) of stateful Layer-2 ML models and stateful binding-table Arpwatch baselines under legitimate gratuitous ARP / failover activity.

---

## 2. Testbed Topology
Three isolated VMware virtual machines on a shared host-only Layer-2 LAN (`192.168.152.0/24`, interface `eth0`):
- **Victim & Capture Sensor (Ubuntu)**: `192.168.152.131` (runs `tcpdump` + mixed benign HTTP `curl`, ICMP `ping`, and DNS `dig` traffic).
- **Target / Gateway Peer (Metasploitable)**: `192.168.152.132`.
- **Attacker (Kali Linux)**: rotates Ethernet MAC on every session (`session_1` through `session_6`) and executes timed MitM windows while logging exact UTC Unix timestamps to `session_{i}_truth.json`.

---

## 3. Session Inventory & Provenance

| Session | Tool / Regime | Attacker MAC | Raw Rows | Idle Tail Trimmed (`> max_end + 180s`) | Attack Windows (Duration) | Benign GARP Churn Windows |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **1** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:15` | 2,839 | 469 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **2** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:22` | 2,882 | 0 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **3** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:33` | 10,820 | 0 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **4** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:44` | 11,060 | 0 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **5** | `ettercap` + Benign GARP Churn | `02:aa:bb:cc:dd:05` | 13,987 | 5,730 | `ARP_Spoofing` (93s), `DNS_Spoofing` (93s) | 2 windows (87s + 18s; 954 rows) |
| **6** | `scapy_low_and_slow` + Benign GARP Churn | `02:aa:bb:cc:dd:06` | 52,959 | 48,052 | `ARP_Spoofing_LowSlow` (124s) | 1 window (86s; 756 rows) |

### Raw PCAP Cryptographic Integrity (SHA-256)
Raw `.pcap` files are excluded from Git via `.gitignore` to keep the repository lightweight; their SHA-256 digests are logged below for archival verification:
- `session_5.pcap` (`2,320,695` bytes): `3356259c09165930235b4e4e55e6008b687a691df237a929c376c37feeb771f6`
- `session_6.pcap` (`8,695,335` bytes): `7339c45063e3185b7c774ffdec3afbc5fc96d98c7c78397414cda2d2a8ba0386`

---

## 4. Capture & Export Commands
Sessions 1–4 were orchestrated with [`scripts/capture_lab_ssh.py`](../../scripts/capture_lab_ssh.py); Sessions 5 and 6 used the same victim capture (`tcpdump -i eth0 -w session_{i}.pcap -U`) with `ettercap` (Session 5) and low-and-slow `scapy` ARP injection (Session 6) alongside benign gratuitous ARP churn bursts. All PCAPs were exported identically via `tshark`:

```bash
tshark -r session_i.pcap -T fields -E header=y -E separator=, -E quote=d -E occurrence=f \
  -e frame.time_epoch -e frame.len -e eth.src -e eth.dst \
  -e ip.src -e ip.dst -e ip.proto -e ip.ttl \
  -e arp.opcode -e arp.isgratuitous -e arp.src.hw_mac -e arp.src.proto_ipv4 -e arp.dst.proto_ipv4 \
  -e tcp.srcport -e tcp.dstport -e tcp.flags -e tcp.len \
  -e udp.srcport -e udp.dstport -e udp.length \
  -e dns.qry.type -e dns.flags.response -e dns.count.answers > session_i_raw.csv
```

---

## 5. CSV & Ground-Truth Schema

### `session_{1..6}_raw.csv` (23 Columns)
- **Timing & Frame**: `frame.time_epoch`, `frame.len`
- **Ethernet Layer-2**: `eth.src`, `eth.dst`
- **IP Layer-3**: `ip.src`, `ip.dst`, `ip.proto`, `ip.ttl`
- **ARP Layer-2/3**: `arp.opcode` (`1`=request, `2`=reply), `arp.isgratuitous` (`True`/empty), `arp.src.hw_mac`, `arp.src.proto_ipv4`, `arp.dst.proto_ipv4`
- **Transport (TCP/UDP)**: `tcp.srcport`, `tcp.dstport`, `tcp.flags` (hex), `tcp.len`, `udp.srcport`, `udp.dstport`, `udp.length`
- **DNS**: `dns.qry.type`, `dns.flags.response` (`True`/`False`), `dns.count.answers`

### `session_{1..6}_truth.json`
- `session` / `session_id`: session identifier
- `tool`: attack tool (`dsniff` default for S1–S4, `ettercap` for S5, `scapy_low_and_slow` for S6)
- `attacker_mac`: Kali MAC address active during that session
- `windows`: list of `{"type": ..., "start": <epoch>, "end": <epoch>}` attack intervals
- `benign_churn_windows` (Sessions 5–6): list of `{"type": "Benign_GARP_Churn", "start": <epoch>, "end": <epoch>}` intervals

---

## 6. Labeling & Leakage-Prevention Rules (`src/lab_loader.py`)
1. **Idle Tail Trimming**: Packets with `frame.time_epoch > max(all_event_ends) + 180.0` are trimmed so Session 6's ~3-hour idle tail (`48,052` rows) does not distort class prevalence.
2. **Causal Streaming Stateful Computation**: Rolling-window Layer-2 features are computed strictly causally on the full time-ordered session stream `(t - W, t]` **before** dropping transition rows or splitting, eliminating thinned-split density distortion.
3. **Causal Transition Buffer (`buffer_sec`, default `= W = 60s`)**: Drops a `±5s` jitter guard around attack `start` (`[start - 5, start + 5]`) and a post-attack cooldown buffer `[end - 5, end + buffer_sec]` so zero lingering attack state in `(t - W, t]` leaks into subsequent benign rows (including `Benign_GARP_Churn` windows).
4. **Dual Labeling Modes**:
   - `label_mode="window"`: victim exposure during active attack window (`y = 1` for all packets inside clean attack window interior).
   - `label_mode="packet"`: strict packet-level ground truth (`y = 1` iff inside active attack window AND `(eth.src == attacker_mac OR arp.src.hw_mac == attacker_mac)`).
5. **Identifier Stripping**: All raw IPs, MACs, ports, and timestamps are dropped before ML training.
