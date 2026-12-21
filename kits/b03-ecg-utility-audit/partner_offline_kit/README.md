# GALENOS B03 Partner Offline Zero-Egress Validation Kit (`v1.0.0`)

**RESEARCH-ONLY RETROSPECTIVE BENCHMARK ARTIFACT — NOT AN FDA/CE/MFDS-CLEARED MEDICAL DEVICE OR LIVE CLINICAL DECISION SUPPORT TOOL**

- **Pre-Seal Git Commit:** `4f4df31a92281a28e3e8fdddc0b512d45e5b279b` (`RISCON-Labs/galenos-public`)
- **Canonical Stage B Receipt Output Hash (SHA-256):** `52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369`
- **Network Requirement:** `0` outbound packets (`--network=none` + runtime Python `socket` monkeypatch guard)
- **Third-Party Smoke Dependencies:** `0` (uses 100% Python 3 Standard Library)

## 1-Command Hospital CISO / IT Security Smoke Verification (`< 2 seconds`)

```bash
shasum -a 256 -c MANIFEST.sha256 && bash run_offline_smoke.sh
```

### Hardened Air-Gapped Container Execution

```bash
docker build -f Dockerfile.offline -t galenos-ecg-offline-audit:1.0.0 .
docker run --rm \
  --network=none \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --pids-limit=64 \
  --memory=512m \
  --user 10001:10001 \
  galenos-ecg-offline-audit:1.0.0
```

## Five Automated Security, Physics & Privacy Gates Verified

1. **`zero_egress_socket_block`:** Monkeypatches `socket.socket.connect`, `connect_ex`, `sendto`, `sendmsg`, `socket.create_connection`, and `socket.getaddrinfo` at import time and verifies 4 live outbound/loopback/DNS probes raise `ZeroEgressViolationError`.
2. **`avf_avl_auto_remap`:** Generates synthetic 500-Hz 12-lead format-16 WFDB records (`120,000` bytes each) in PTB-XL storage order (`I, II, III, AVR, AVL, AVF, V1..V6`, `1000/mV`), verifying dynamic header parsing remaps `AVF/AVL` to canonical MIMIC order with `100%` Einthoven-Goldberger compliance while naive positional indexing fails closed.
3. **`einthoven_goldberger_gate`:** Verifies clean 8-record MIMIC-order synthetic ECGs pass (`< 0.02 mV`), corrupted limb-lead geometry (`Scenario C`) triggers `EG_FAIL`, and flatline / `>15 mV` amplifier-rail clipping (`Scenario D`) triggers `SIGNAL_HOLD`.
4. **`p7_small_cell_masking`:** Confirms every non-zero aggregate cell `< 10` is masked as `"<10"` alongside complementary subtraction masking (`"MASKED_P7_COMPLEMENT"`).
5. **`byte_identical_2x_determinism`:** Executes the entire synthetic WFDB generation, disk decoding, QC, and P7 masking pipeline twice in isolated temporary directories and asserts byte-identical `partner_smoke_receipt.json` SHA-256 digests.
