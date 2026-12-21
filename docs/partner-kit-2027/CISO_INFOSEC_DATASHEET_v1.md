# Hospital CISO & Information Security Datasheet: Zero-Egress Offline ECG Validation Kit (`v1.0`)

> **RESEARCH-ONLY RETROSPECTIVE BENCHMARK ARTIFACT — NOT AN FDA/CE/MFDS-CLEARED MEDICAL DEVICE OR LIVE CLINICAL DECISION SUPPORT TOOL**

**Security Review Scope:** Hospital-Hosted Air-Gapped Retrospective 500-Hz 12-Lead ECG Validation (`kits/b03-ecg-utility-audit/partner_offline_kit/`)  
**Pre-Seal Git Commit:** `4f4df31a92281a28e3e8fdddc0b512d45e5b279b` | **Canonical Stage B Receipt SHA-256:** `52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369`  
**Software License:** Permissive `MIT` (`USD 0` fee, `0` proprietary binaries in smoke harness, `0` telemetry/callbacks) | **Date:** `2026-12-21`

---

## 1. Data-Flow Boundary & Dual-Layer Zero-Egress Architecture

The GALENOS offline evaluation package executes **100% inside hospital-owned, hospital-administered compute**. RISCON Labs requires zero VPN access, zero cloud credentials, zero inbound/outbound firewall openings, and zero row-level data transfers.

| Data Asset / Artifact Class | Custody Location | Permitted Network Egress | Technical Enforcement Control |
| :--- | :--- | :---: | :--- |
| **Raw 500-Hz 12-Lead Waveforms (`.hea`/`.dat`)** | Hospital enclave (`ro` bind mount) | **`0 bytes`** | Mounted read-only (`:ro`); never serialized into receipts or logs. |
| **Patient Identifiers, Timestamps & Outcomes** | Hospital enclave (`ro` bind mount) | **`0 bytes`** | De-identified prior to container mount; row-level IDs never leave memory. |
| **Intermediate Neural Embeddings & Row Scores** | Ephemeral RAM / `tmpfs` (`/tmp`) | **`0 bytes`** | Stored strictly in volatile `tmpfs` (`noexec,nosuid,nodev`); wiped on exit. |
| **Aggregate Validation Receipt (`JSON`)** | Hospital-reviewed local output | **Optional P7-masked aggregate only** | Automated P7 small-cell (`< 10`) & complementary suppression + Hospital Privacy Officer sign-off prior to manuscript inclusion. |

**Defense-in-Depth Outbound Network Blocking (Two Independent Layers):**
1. **Kernel Network Namespace Isolation (Layer 1):** Container runs under `--network=none`. The `Dockerfile.offline` entrypoint inspects `/proc/net/route` and `ip route show` prior to Python startup and aborts immediately (`exit 12`/`13`) if any non-loopback network interface or route is attached.
2. **Hard Runtime Python Socket Guard (Layer 2):** At module import time, `offline_wfdb_smoke_validator.py` monkeypatches `socket.socket.connect`, `socket.socket.connect_ex`, `socket.socket.sendto`, `socket.socket.sendmsg`, `socket.create_connection`, and `socket.getaddrinfo` to raise `ZeroEgressViolationError`. Every run executes a 4-probe live self-test (RFC 5737 `198.51.100.1:443`, `198.51.100.1:80`, loopback `127.0.0.1:8080`, and DNS resolution) verifying that all four fail closed.

---

## 2. Container Hardening Specification (`Dockerfile.offline`)

| Security Control | Hardened Runtime Configuration | Threat Mitigated |
| :--- | :--- | :--- |
| **Unprivileged User Execution** | `USER 10001:10001` (`galenos`, `/usr/sbin/nologin`, `--no-create-home`); entrypoint verifies `uid == 10001` and `gid == 10001` | Prevents root privilege escalation inside container namespace. |
| **Immutable Read-Only RootFS** | `--read-only` root filesystem + `--tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m`; code copied with `0:0` ownership (`0555`/`0444`) | Blocks runtime binary tampering, persistence, and executable drop in `/tmp`. |
| **Linux Capability & Privilege Drop** | `--cap-drop=ALL --security-opt=no-new-privileges:true` | Eliminates raw packet sockets (`CAP_NET_RAW`), `setuid` transitions, and kernel module/mount calls. |
| **Resource & Fork-Bomb Quotas** | `--pids-limit=64 --memory=512m` (smoke suite uses `< 45 MB` RAM) | Prevents host CPU/RAM exhaustion or denial-of-service on clinical research VMs. |
| **Deterministic Air-Gapped Env** | `GALENOS_ZERO_EGRESS=1`, `PIP_NO_INDEX=1`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`, `TZ=UTC` | Disables package-index lookups, `.pyc` writes, and hash-seed non-determinism. |

---

## 3. International Privacy & Regulatory Framework Alignment

| Regulatory Framework | Statutory / Policy Reference | Technical Alignment in Partner Offline Kit |
| :--- | :--- | :--- |
| **US HIPAA Privacy Rule** | `45 CFR § 164.514(a)–(c)` (De-Identification Standard) | Raw/Limited Data Set stays inside covered entity's enclave (`0` BAA data egress). Any optional manuscript aggregate table suppresses counts `< 10` and contains zero `§ 164.514(c)` re-identification linkage tokens. |
| **EU / UK GDPR** | `Article 89(1)` (Scientific Research Safeguards) & `Recital 26` (Anonymization) | Hospital remains sole Data Controller; zero personal or pseudonymized health data cross institutional borders (no GDPR Chapter V transfer triggered). Aggregate P7-masked statistics prevent subject singling-out. |
| **Republic of Korea PIPA** | `개인정보 보호법` Art. 28-2 & Healthcare Data Guidelines | 100% on-premise execution inside hospital security boundary; two-dimensional P7 small-cell (`< 10`) and complementary subtraction masking prevents statistical differencing attacks. |
| **Automated P7 Disclosure Gate** | CMS / PhysioNet / NHS Small-Cell Standard (`count < 10`) | Recursive pre-emission JSON validator blocks output creation if any integer human/record count in `1..9` appears directly or can be reconstructed by subtracting remaining cells from cohort totals. |

---

## 4. Software Bill of Materials (`SBOM.cdx.json`) & Supply-Chain Audit

A machine-readable **CycloneDX `1.5` JSON SBOM** (`kits/b03-ecg-utility-audit/partner_offline_kit/SBOM.cdx.json`) accompanies the kit:
- **Zero-Dependency CISO Smoke Harness (`required` scope):** `offline_wfdb_smoke_validator.py` uses **100% Python 3 Standard Library** (`argparse`, `hashlib`, `json`, `math`, `pathlib`, `random`, `socket`, `statistics`, `struct`, `sys` under `PSF-2.0` / `MIT`), requiring **zero third-party PyPI wheels** for security and physics verification.
- **Week-3 Frozen Inference Runtime (`optional` scope, air-gapped mirror):** `numpy 1.26.4` (`BSD-3-Clause`), `scipy 1.13.1` (`BSD-3-Clause`), `scikit-learn 1.5.1` (`BSD-3-Clause`), `torch 2.4.1` (`BSD-3-Clause`, `torch.inference_mode()` only), `lightgbm 4.5.0` (`MIT`), and `catboost 1.2.7` (`Apache-2.0`). Zero GPL/AGPL copyleft packages and zero cloud-SDK dependencies.

---

## 5. One-Command Hospital IT Verification Procedure (`< 3 Seconds`)

Hospital IT Security can audit every line of source code (`< 350` lines of pure Python + `< 95` lines of Bash) and run the deterministic smoke suite on an air-gapped workstation or container host:

```bash
# Option A: Direct Air-Gapped Host Verification (Zero Third-Party Python Packages Required)
cd kits/b03-ecg-utility-audit/partner_offline_kit
shasum -a 256 -c MANIFEST.sha256 && bash run_offline_smoke.sh

# Option B: Hardened Zero-Network Read-Only Container Verification
docker build -f Dockerfile.offline -t galenos-ecg-offline-audit:1.0.0 .
docker run --rm --network=none --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  --cap-drop=ALL --security-opt=no-new-privileges:true --pids-limit=64 --memory=512m \
  --user 10001:10001 galenos-ecg-offline-audit:1.0.0
```

| Automated Verification Gate | Test Fixture (`12` Synthetic 500-Hz WFDB Records, `seed=20261221`, `0` Real PHI) | Expected Pass Criterion |
| :--- | :--- | :--- |
| **`zero_egress_socket_block`** | 4 live outbound TCP/loopback/DNS socket probes | `4/4` blocked with `ZeroEgressViolationError` (`PASS`) |
| **`avf_avl_auto_remap`** | `2` PTB-XL-order records (`I,II,III,AVR,AVL,AVF,V1..V6`, `1000/mV`) vs naive index | Dynamic remap `100%` pass (`0.0002 mV`); naive positional indexing fails (`0.278 mV >> 0.02 mV`) (`PASS`) |
| **`einthoven_goldberger_gate`** | `8` clean MIMIC-order + `1` corrupted limb geometry + `1` flatline/`16.0 mV` rail clip | Clean `8/8` `< 0.02 mV`; corrupted flagged `EG_FAIL`; `>15 mV` rail clip flagged `SIGNAL_HOLD` (`PASS`) |
| **`p7_small_cell_masking`** | Aggregate QC summary over single-record fault scenarios (`count = 1 < 10`) | Fault cells masked `"<10"` and complement masked `"MASKED_P7_COMPLEMENT"` (`PASS`) |
| **`byte_identical_2x_determinism`** | Two independent executions into separate ephemeral `/tmp` directories | Byte-identical `partner_smoke_receipt.json` (`SHA-256: 508781e132995ecd35ecfc8aa7fab890dd0a8268649c85614de02f8f3815032d`, payload `63c269224c6c4a14b5f9c455ee34dddbedda5c0008f963be9b986c68f2323069`, `EXIT=0`) |
