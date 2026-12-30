# Datasheet: Multi-Session VMware MitM Lab Capture (System E, Sessions 1–7)

## 1. Motivation & Experimental Purpose
This 7-session local lab dataset (**System E**) was captured to test **true cross-session and cross-tool generalization** of Man-in-the-Middle (ARP and DNS spoofing) detectors under realistic confounding conditions absent from public static CSV benchmarks:
- **Per-session MAC rotation** across all 7 sessions (preventing host/MAC identity memorization).
- **Multiple independent attack tools, cadences, & non-reply techniques**: `dsniff` (`arpspoof` + `dnsspoof`), `ettercap`, `scapy` paced 3s spoofing (`Paced3s_Scapy`, Session 6), true low-and-slow `scapy` sweeps at **15s and 45s intervals** (`ARP_Spoofing_Slow15s`, `ARP_Spoofing_Slow45s`, Session 7), and **non-reply ARP Request (`op=1`) poisoning** (`ARP_Request_Poisoning`, Session 7).
- **Explicit benign ARP churn stress windows**: gratuitous ARP bursts (`Benign_GARP_Churn` in Sessions 5 & 6) AND **real benign MAC-IP binding-change failover churn** (`Benign_Binding_Change_Churn` in Session 7 using `benign_failover_macs`) to measure both packet-level and event-level false positives across ML models and ablated Arpwatch rule variants.

---

## 2. Testbed Topology
Three isolated VMware virtual machines on a shared host-only Layer-2 LAN (`192.168.152.0/24`, interface `eth0`):
- **Victim & Capture Sensor (Ubuntu)**: `192.168.152.131` (runs `tcpdump` + mixed benign HTTP `curl`, ICMP `ping`, and DNS `dig` traffic).
- **Target / Gateway Peer (Metasploitable)**: `192.168.152.132`.
- **Attacker (Kali Linux)**: rotates Ethernet MAC on every session (`session_1` through `session_7`) and executes timed MitM windows while logging exact UTC Unix timestamps to `session_{i}_truth.json`.

---

## 3. Session Inventory & Provenance

| Session | Tool / Regime | Attacker MAC | Raw Rows | Idle Tail Trimmed (`> max_end + 180s`) | Attack Windows (Duration) | Benign Churn Windows |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **1** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:15` | 2,839 | 469 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **2** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:22` | 2,882 | 0 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **3** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:33` | 10,820 | 0 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **4** | `dsniff` (`arpspoof` + `dnsspoof`) | `00:0c:29:fb:28:44` | 11,060 | 0 | `ARP_Spoofing` (120s), `DNS_Spoofing` (120s) | None |
| **5** | `ettercap` + Benign GARP Churn | `02:aa:bb:cc:dd:05` | 13,987 | 5,730 | `ARP_Spoofing` (93s), `DNS_Spoofing` (93s) | `Benign_GARP_Churn`: 2 windows (87s + 18s; 954 rows) |
| **6** | `Paced3s_Scapy` (3s paced ARP) + Benign GARP Churn | `02:aa:bb:cc:dd:06` | 52,959 | 48,052 | `Paced3s_Scapy` (124s) | `Benign_GARP_Churn`: 1 window (86s; 756 rows) |
| **7** | `scapy_slow_and_arpreq` + Benign Binding-Change Churn | `02:aa:bb:cc:dd:07` | 4,400 | 1,800 | `ARP_Spoofing_Slow15s` (123s), `ARP_Spoofing_Slow45s` (181s), `ARP_Request_Poisoning` (`op=1`, 91s) | `Benign_Binding_Change_Churn`: 1 window (77s; 358 rows; failover MACs `02:aa:bb:cc:dd:17`, `02:aa:bb:cc:dd:27`) |

### Raw PCAP Cryptographic Integrity (SHA-256)
Raw `.pcap` files are excluded from Git via `.gitignore` to keep the repository lightweight; their SHA-256 digests are logged below for archival verification:
- `session_5.pcap` (`2,320,695` bytes): `3356259c09165930235b4e4e55e6008b687a691df237a929c376c37feeb771f6`
- `session_6.pcap` (`8,695,335` bytes): `7339c45063e3185b7c774ffdec3afbc5fc96d98c7c78397414cda2d2a8ba0386`
- `session_7.pcap` (`385,891` bytes): `516d4d07267c2d3e41cd52eea4f24c4f17d966be4370909f7b89fb92c187534c`

---

## 4. Capture & Export Commands
Sessions 1–4 were orchestrated with [`scripts/capture_lab_ssh.py`](../../scripts/capture_lab_ssh.py); Sessions 5–7 used the same victim capture (`tcpdump -i eth0 -w session_{i}.pcap -U`) with `ettercap` (S5), 3s paced `scapy` spoofing (`Paced3s_Scapy`, S6), and true 15s/45s low-and-slow `scapy` spoofing + non-reply ARP Request (`op=1`) poisoning + benign failover MAC binding churn (S7). All PCAPs were exported identically via `tshark`:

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

### `session_{1..7}_raw.csv` (23 Columns)
- **Timing & Frame**: `frame.time_epoch`, `frame.len`
- **Ethernet Layer-2**: `eth.src`, `eth.dst`
- **IP Layer-3**: `ip.src`, `ip.dst`, `ip.proto`, `ip.ttl`
- **ARP Layer-2/3**: `arp.opcode` (`1`=request, `2`=reply), `arp.isgratuitous` (`True`/empty), `arp.src.hw_mac`, `arp.src.proto_ipv4`, `arp.dst.proto_ipv4`
- **Transport (TCP/UDP)**: `tcp.srcport`, `tcp.dstport`, `tcp.flags` (hex), `tcp.len`, `udp.srcport`, `udp.dstport`, `udp.length`
- **DNS**: `dns.qry.type`, `dns.flags.response` (`True`/`False`), `dns.count.answers`

### `session_{1..7}_truth.json`
- `session` / `session_id`: session identifier
- `tool`: attack tool (`dsniff` S1–S4, `ettercap` S5, `Paced3s_Scapy` S6, `scapy_slow_and_arpreq` S7)
- `attacker_mac`: Kali MAC address active during that session
- `benign_failover_macs` (Session 7): list of benign failover MACs used during `Benign_Binding_Change_Churn`
- `windows`: list of `{"type": ..., "start": <epoch>, "end": <epoch>}` attack intervals
- `benign_churn_windows` (Sessions 5–7): list of `{"type": ..., "start": <epoch>, "end": <epoch>}` intervals

---

## 6. Labeling, Splitting & Leakage-Prevention Rules (`src/lab_loader.py`)
1. **Idle Tail Trimming**: Packets with `frame.time_epoch > max(all_event_ends) + 180.0` are trimmed so post-session idle periods (S1: 469, S5: 5,730, S6: 48,052, S7: 1,800 rows) do not distort class prevalence.
2. **Causal Streaming Stateful Computation**: Rolling-window Layer-2 features are computed strictly causally on the full time-ordered session stream `(t - W, t]` **before** dropping transition rows or splitting, eliminating thinned-split density distortion.
3. **Causal Transition Buffer (`buffer_sec`, default `= W = 60s`)**: Drops a `±5s` jitter guard around attack `start` (`[start - 5, start + 5]`) and a post-attack cooldown buffer `[end - 5, end + buffer_sec]` so zero lingering attack state in `(t - W, t]` leaks into subsequent benign rows (including benign churn windows).
4. **Separated Blind Protocols**:
   - `Split_A`: `Train=S1+S2, Val=S3, Blind Test=S4 (dsniff)`
   - `Split_B`: `Train=S1+S2+S3, Val=S4, Blind Test=S5 (Ettercap), S6 (Paced3s_Scapy), S7 (Slow-15s + Slow-45s + ARP-Request op=1 + Benign Binding-Change Churn)`
5. **Dual Labeling Modes + Non-Circular Packet Ablation**:
   - `label_mode="window"`: victim exposure during active attack window (`y = 1` inside clean attack window interior).
   - `label_mode="packet"`: strict packet-level ground truth (`y = 1` iff inside active attack window AND `(eth.src == attacker_mac OR arp.src.hw_mac == attacker_mac)`), evaluated BOTH with all 9 stateful features AND with a **non-circular ablation** dropping `sf_unique_ips_per_src_mac`.
6. **Identifier Stripping**: All raw IPs, MACs, ports, and timestamps are dropped before ML training.
