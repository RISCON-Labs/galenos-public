#!/usr/bin/env python3
"""GALENOS B03 Partner Offline Zero-Egress 500-Hz 12-Lead WFDB Smoke Validator (v1.0.0).

Research-only hospital IT / CISO / Cardiology physics & privacy verification harness.
Executes in <2 seconds using 100% Python 3 Standard Library (zero external packages,
zero internet access, zero real patient data).

Verifies four institutional gates prior to any local hospital retrospective ECG run:
  1. Hard Runtime Zero-Egress Socket Guard (`zero_egress_socket_block`):
     Monkeypatches Python `socket` outbound primitives (`connect`, `connect_ex`,
     `create_connection`, `sendto`, `sendmsg`, `getaddrinfo`) at startup and proves via
     live self-test that attempted outbound/loopback/DNS calls raise `ZeroEgressViolationError`.
  2. Dynamic WFDB 500-Hz 12-Lead Header Remapping (`avf_avl_auto_remap`):
     Generates deterministic synthetic 500-Hz 10-second format-16 WFDB `.hea`/`.dat`
     records (`120,000` bytes each, `seed=20261221`) in both MIMIC-IV-ECG (`aVF, aVL`,
     200/mV) and PTB-XL (`AVL, AVF`, 1000/mV) channel orders; confirms dynamic lead-name
     remapping achieves 100% Einthoven-Goldberger compliance whereas naive positional
     indexing fails (`>0.20 mV >> 0.02 mV`).
  3. Physical Einthoven-Goldberger & Amplifier-Rail QC Gates (`einthoven_goldberger_gate`):
     Confirms corrupted limb-lead geometry (`Scenario C`) triggers `EG_FAIL` and
     flatline / amplifier-rail clipping (`>15 mV`, `Scenario D`) triggers `SIGNAL_HOLD`.
  4. P7 Small-Cell & Complementary Disclosure Control (`p7_small_cell_masking`):
     Replaces all non-zero counts `<10` with `"<10"` and masks complementary cells
     (`"MASKED_P7_COMPLEMENT"`) to prevent subtraction back-calculation in aggregate receipts.

Canonical Reference Anchors:
  - Pre-Seal Commit: 4f4df31a92281a28e3e8fdddc0b512d45e5b279b
  - Stage B Receipt Output Hash: 52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import socket
import statistics
import struct
import sys
from typing import Any, Dict, List, Sequence, Tuple


class ZeroEgressViolationError(RuntimeError):
    """Raised unconditionally whenever any outbound socket or DNS call is attempted."""


class GateViolationError(RuntimeError):
    """Raised when a WFDB grammar, physical identity, or P7 privacy invariant fails."""


# ============================================================================
# 1. Hard Runtime Zero-Egress Socket Guard (Installed at Import / Startup)
# ============================================================================
_GUARD_INSTALLED = False


def _blocked_network_call(op_name: str):
    def _raiser(*_args: Any, **_kwargs: Any) -> Any:
        raise ZeroEgressViolationError(
            f"GALENOS_ZERO_EGRESS_BLOCK: network call '{op_name}' is hard-disabled in offline partner mode."
        )

    return _raiser


def install_zero_egress_socket_guard() -> None:
    """Monkeypatch Python socket primitives so all outbound connections fail closed."""
    global _GUARD_INSTALLED
    socket.socket.connect = _blocked_network_call("socket.socket.connect")  # type: ignore[method-assign]
    socket.socket.connect_ex = _blocked_network_call("socket.socket.connect_ex")  # type: ignore[method-assign]
    socket.socket.sendto = _blocked_network_call("socket.socket.sendto")  # type: ignore[method-assign]
    if hasattr(socket.socket, "sendmsg"):
        socket.socket.sendmsg = _blocked_network_call("socket.socket.sendmsg")  # type: ignore[method-assign]
    socket.create_connection = _blocked_network_call("socket.create_connection")  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_network_call("socket.getaddrinfo")  # type: ignore[assignment]
    _GUARD_INSTALLED = True


install_zero_egress_socket_guard()


def verify_zero_egress_self_test() -> Dict[str, Any]:
    """Attempt 4 distinct outbound/loopback/DNS socket calls and verify all raise ZeroEgressViolationError."""
    if not _GUARD_INSTALLED:
        raise GateViolationError("Zero-egress socket guard was not installed at startup.")

    probes = [
        (
            "create_connection_rfc5737_testnet",
            lambda: socket.create_connection(("198.51.100.1", 443), timeout=0.05),
        ),
        (
            "tcp_connect_rfc5737_testnet",
            lambda: _probe_raw_connect(("198.51.100.1", 80), use_ex=False),
        ),
        (
            "tcp_connect_ex_loopback",
            lambda: _probe_raw_connect(("127.0.0.1", 8080), use_ex=True),
        ),
        (
            "dns_getaddrinfo_blocked",
            lambda: socket.getaddrinfo("egress-probe.invalid", 443),
        ),
    ]

    blocked_probes: Dict[str, str] = {}
    for label, fn in probes:
        try:
            fn()
        except ZeroEgressViolationError:
            blocked_probes[label] = "BLOCKED_AS_EXPECTED"
        else:
            raise GateViolationError(f"Zero-egress self-test FAILED: probe '{label}' did not raise ZeroEgressViolationError")

    return {
        "gate": "zero_egress_socket_block",
        "guard_installed_at_import": True,
        "probes_attempted": len(probes),
        "probes_blocked": len(blocked_probes),
        "probe_verdicts": blocked_probes,
        "status": "PASS",
    }


def _probe_raw_connect(addr: Tuple[str, int], use_ex: bool) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if use_ex:
            sock.connect_ex(addr)
        else:
            sock.connect(addr)
    finally:
        sock.close()


# ============================================================================
# 2. Strict 500-Hz 12-Lead Format-16 WFDB Parser & Physical Einthoven Gate
# ============================================================================
CANONICAL_MIMIC_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"
)
PTBXL_STORAGE_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"
)
CANONICAL_LEAD_TO_IDX: Dict[str, int] = {name.upper(): idx for idx, name in enumerate(CANONICAL_MIMIC_LEADS)}

EXPECTED_FS_HZ = 500
EXPECTED_N_SAMPLES = 5000
EXPECTED_N_LEADS = 12
EXPECTED_DAT_BYTES = EXPECTED_N_SAMPLES * EXPECTED_N_LEADS * 2  # 120,000 bytes exact
EG_TOL_MV = 0.02


def require_true(cond: bool, msg: str) -> None:
    if not cond:
        raise GateViolationError(msg)


def parse_wfdb_header_12lead(hea_text: str) -> Dict[str, Any]:
    """Parse strict 13-line 500-Hz 12-lead format-16 WFDB header with dynamic lead remapping."""
    lines = [ln.strip() for ln in hea_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    require_true(len(lines) == 13, f"WFDB .hea must contain 13 non-comment lines, got {len(lines)}")

    hdr = lines[0].split()
    require_true(len(hdr) >= 4, f"Malformed WFDB header line: {lines[0]!r}")
    rec_name = hdr[0]
    expected_dat = f"{rec_name}.dat"
    require_true(hdr[1] == "12", f"Expected 12 leads, got {hdr[1]!r}")
    require_true(hdr[2] == "500", f"Expected 500 Hz sampling rate, got {hdr[2]!r}")
    require_true(hdr[3] == "5000", f"Expected 5000 samples (10.0 s), got {hdr[3]!r}")

    gains: List[float] = []
    baselines: List[float] = []
    raw_names: List[str] = []
    canon_indices: List[int] = []

    for idx, ln in enumerate(lines[1:13]):
        parts = ln.split()
        require_true(len(parts) >= 5, f"Malformed signal line {idx + 1}: {ln!r}")
        require_true(parts[0] == expected_dat, f"Signal filename mismatch on line {idx + 1}: {parts[0]!r}")
        require_true(parts[1] == "16", f"Exact WFDB format '16' required on line {idx + 1}, got {parts[1]!r}")
        require_true("/" in parts[2], f"Explicit /mV physical unit required on line {idx + 1}: {parts[2]!r}")
        g_left, unit = parts[2].split("/", 1)
        require_true(unit == "mV", f"Physical unit must be mV, got {unit!r}")

        if "(" in g_left and g_left.endswith(")"):
            g_str, b_str = g_left[:-1].split("(", 1)
            gain = float(g_str)
            baseline = float(b_str)
        else:
            gain = float(g_left)
            baseline = float(parts[4])

        require_true(math.isfinite(gain) and gain > 0.0, f"Invalid gain {gain} on line {idx + 1}")
        require_true(math.isfinite(baseline), f"Invalid baseline {baseline} on line {idx + 1}")

        lead_name = parts[-1].strip()
        lead_key = lead_name.upper()
        require_true(lead_key in CANONICAL_LEAD_TO_IDX, f"Unknown lead name {lead_name!r}")
        gains.append(gain)
        baselines.append(baseline)
        raw_names.append(lead_name)
        canon_indices.append(CANONICAL_LEAD_TO_IDX[lead_key])

    require_true(len(set(canon_indices)) == 12, f"Duplicate lead names in WFDB header: {raw_names}")
    return {
        "record_name": rec_name,
        "gains": gains,
        "baselines": baselines,
        "raw_names": raw_names,
        "canon_indices": canon_indices,
        "remapped_avf_avl": canon_indices[4] == 5 and canon_indices[5] == 4,
    }


def decode_and_audit_wfdb_record(
    hea_path: pathlib.Path,
    dat_path: pathlib.Path,
    apply_header_remap: bool = True,
) -> Dict[str, Any]:
    """Decode format-16 WFDB record from disk, compute physical mV QC flags and Einthoven-Goldberger MAD."""
    hea_text = hea_path.read_text(encoding="utf-8")
    dat_bytes = dat_path.read_bytes()
    meta = parse_wfdb_header_12lead(hea_text)
    require_true(
        len(dat_bytes) == EXPECTED_DAT_BYTES,
        f"Expected {EXPECTED_DAT_BYTES} bytes in {dat_path.name}, got {len(dat_bytes)}",
    )

    # Unpack 60,000 little-endian int16 samples -> 12 channels of length 5,000
    ints = struct.unpack("<60000h", dat_bytes)
    gains = meta["gains"]
    baselines = meta["baselines"]
    canon_indices = meta["canon_indices"]

    # raw_mv_ch[dst_lead][t] in physical millivolts at native 500 Hz
    raw_mv_ch: List[List[float]] = [[0.0] * EXPECTED_N_SAMPLES for _ in range(EXPECTED_N_LEADS)]
    total_abs_ge_9p9 = 0
    max_abs_mv = 0.0

    for src_ch in range(EXPECTED_N_LEADS):
        dst_ch = canon_indices[src_ch] if apply_header_remap else src_ch
        g = gains[src_ch]
        b = baselines[src_ch]
        dst_buf = raw_mv_ch[dst_ch]
        idx = src_ch
        for t in range(EXPECTED_N_SAMPLES):
            raw_val = ints[idx]
            idx += 12
            if raw_val == -32768:
                val_mv = 0.0
            else:
                val_mv = (float(raw_val) - b) / g
            dst_buf[t] = val_mv
            aval = abs(val_mv)
            if aval > max_abs_mv:
                max_abs_mv = aval
            if aval >= 9.9:
                total_abs_ge_9p9 += 1

    # Raw 500-Hz physical-mV quality gates BEFORE decimation, median centering, or [-10, +10] clipping
    flatline_leads = 0
    for ch in range(EXPECTED_N_LEADS):
        buf = raw_mv_ch[ch]
        mean_v = sum(buf) / EXPECTED_N_SAMPLES
        var_v = sum((x - mean_v) * (x - mean_v) for x in buf) / EXPECTED_N_SAMPLES
        if math.sqrt(var_v) < 0.01:
            flatline_leads += 1

    raw_flatline = flatline_leads >= 2
    sat_fraction = total_abs_ge_9p9 / float(EXPECTED_N_SAMPLES * EXPECTED_N_LEADS)
    raw_saturation = sat_fraction > 0.05
    raw_rail_gt15mv = max_abs_mv > 15.0
    signal_hold = raw_flatline or raw_saturation or raw_rail_gt15mv

    # Identical 5-sample block average (500 Hz -> 100 Hz, 1,000 samples) + per-lead median centering
    dec_centered: List[List[float]] = []
    for ch in range(EXPECTED_N_LEADS):
        buf = raw_mv_ch[ch]
        dec = [sum(buf[k * 5 : (k + 1) * 5]) * 0.2 for k in range(1000)]
        med = statistics.median(dec)
        centered = [max(-10.0, min(10.0, v - med)) for v in dec]
        dec_centered.append(centered)

    # Per-record DC-invariant MAD across the 4 Einthoven & Goldberger identities
    cI, cII, cIII = dec_centered[0], dec_centered[1], dec_centered[2]
    caVR, caVF, caVL = dec_centered[3], dec_centered[4], dec_centered[5]

    res_einth = [cII[k] - (cI[k] + cIII[k]) for k in range(1000)]
    res_avr = [caVR[k] + 0.5 * (cI[k] + cII[k]) for k in range(1000)]
    res_avl = [caVL[k] - 0.5 * (cI[k] - cIII[k]) for k in range(1000)]
    res_avf = [caVF[k] - 0.5 * (cII[k] + cIII[k]) for k in range(1000)]

    def _dc_mad(arr: Sequence[float]) -> float:
        m = statistics.median(arr)
        return float(statistics.median(abs(v - m) for v in arr))

    mad_map = {
        "einthoven_II_minus_I_plus_III": round(_dc_mad(res_einth), 6),
        "goldberger_aVR": round(_dc_mad(res_avr), 6),
        "goldberger_aVL": round(_dc_mad(res_avl), 6),
        "goldberger_aVF": round(_dc_mad(res_avf), 6),
    }
    max_mad_mv = max(mad_map.values())
    eg_pass = max_mad_mv < EG_TOL_MV

    if not eg_pass:
        qc_status = "EG_FAIL"
    elif signal_hold:
        qc_status = "SIGNAL_HOLD"
    else:
        qc_status = "CLEAN_PASS"

    return {
        "record_name": meta["record_name"],
        "remapped_avf_avl": meta["remapped_avf_avl"],
        "eg_pass": eg_pass,
        "max_eg_mad_mv": round(max_mad_mv, 6),
        "eg_residuals_mv": mad_map,
        "raw_flatline": raw_flatline,
        "raw_saturation": raw_saturation,
        "raw_rail_clipping_gt15mv": raw_rail_gt15mv,
        "max_abs_physical_mv": round(max_abs_mv, 4),
        "signal_hold": signal_hold,
        "qc_status": qc_status,
    }


# ============================================================================
# 3. Deterministic Synthetic 12-Record 500-Hz WFDB Generator (seed=20261221)
# ============================================================================
def _write_wfdb_pair(
    out_dir: pathlib.Path,
    rec_name: str,
    lead_names: Sequence[str],
    gains: Sequence[float],
    baselines: Sequence[float],
    signals_mv_by_storage_col: Sequence[Sequence[float]],
) -> Tuple[pathlib.Path, pathlib.Path]:
    hea_lines = [f"{rec_name} 12 500 5000"]
    for nm, g, b in zip(lead_names, gains, baselines):
        hea_lines.append(f"{rec_name}.dat 16 {g:.1f}({b:.1f})/mV 16 0 0 0 0 {nm}")
    hea_path = out_dir / f"{rec_name}.hea"
    dat_path = out_dir / f"{rec_name}.dat"
    hea_path.write_text("\n".join(hea_lines) + "\n", encoding="utf-8")

    packed = bytearray(EXPECTED_DAT_BYTES)
    offset = 0
    for t in range(EXPECTED_N_SAMPLES):
        for col in range(EXPECTED_N_LEADS):
            raw_f = round(signals_mv_by_storage_col[col][t] * gains[col] + baselines[col])
            raw_i16 = max(-32767, min(32767, int(raw_f)))
            struct.pack_into("<h", packed, offset, raw_i16)
            offset += 2
    dat_path.write_bytes(bytes(packed))
    return hea_path, dat_path


def _generate_physiologic_12lead_mimic_order(rng: random.Random) -> List[List[float]]:
    """Synthesize a clean 500-Hz 10s 12-lead ECG obeying exact Einthoven & Goldberger laws."""
    hr_hz = rng.uniform(1.05, 1.55)
    ph1 = rng.uniform(0.0, 2.0 * math.pi)
    ph2 = rng.uniform(0.0, 2.0 * math.pi)
    amp_i = rng.uniform(0.45, 0.85)
    amp_ii = rng.uniform(0.70, 1.15)

    cI = [0.0] * EXPECTED_N_SAMPLES
    cII = [0.0] * EXPECTED_N_SAMPLES
    cIII = [0.0] * EXPECTED_N_SAMPLES
    caVR = [0.0] * EXPECTED_N_SAMPLES
    caVF = [0.0] * EXPECTED_N_SAMPLES
    caVL = [0.0] * EXPECTED_N_SAMPLES
    prec = [[0.0] * EXPECTED_N_SAMPLES for _ in range(6)]
    prec_scales = [rng.uniform(0.35, 0.90) for _ in range(6)]
    prec_phases = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(6)]

    for k in range(EXPECTED_N_SAMPLES):
        t = k / float(EXPECTED_FS_HZ)
        w = 2.0 * math.pi * hr_hz * t
        # Multi-harmonic P-QRS-T morphology approximation
        v_i = amp_i * (0.55 * math.sin(w + ph1) + 0.30 * math.cos(3.0 * w + ph1) + 0.15 * math.sin(5.0 * w))
        v_ii = amp_ii * (0.60 * math.sin(w + ph2) - 0.25 * math.sin(2.0 * w + ph2) + 0.18 * math.cos(4.0 * w))
        v_iii = v_ii - v_i
        cI[k] = v_i
        cII[k] = v_ii
        cIII[k] = v_iii
        caVR[k] = -0.5 * (v_i + v_ii)
        caVL[k] = 0.5 * (v_i - v_iii)
        caVF[k] = 0.5 * (v_ii + v_iii)
        for p_idx in range(6):
            prec[p_idx][k] = prec_scales[p_idx] * (
                0.65 * math.sin(w + prec_phases[p_idx]) + 0.25 * math.cos(3.0 * w + prec_phases[p_idx])
            )

    return [cI, cII, cIII, caVR, caVF, caVL, *prec]


# ============================================================================
# 4. P7 Small-Cell (<10) & Complementary Disclosure Suppression
# ============================================================================
def mask_p7_count_with_complement(count: int, total: int) -> Any:
    c, t = int(count), int(total)
    if 0 < c < 10:
        return "<10"
    if 0 < (t - c) < 10:
        return "MASKED_P7_COMPLEMENT"
    return c


def mask_p7_partition_1d(counts: Dict[str, int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    masked_keys: List[str] = []
    total = sum(int(v) for v in counts.values())
    for k, v in counts.items():
        iv = int(v)
        if 0 < iv < 10:
            out[k] = "<10"
            masked_keys.append(k)
        elif 0 < (total - iv) < 10:
            out[k] = "MASKED_P7_COMPLEMENT"
            masked_keys.append(k)
        else:
            out[k] = iv
    if len(masked_keys) == 1:
        cands = [(int(v), k) for k, v in counts.items() if k not in masked_keys and int(v) > 0]
        if cands:
            _, k_comp = min(cands)
            out[k_comp] = "MASKED_P7_COMPLEMENT"
    return out


def verify_no_small_cells_exposed(obj: Any, path: str = "receipt") -> None:
    """Recursively verify zero raw integer human/record counts in 1..9 exist in P7-masked blocks."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("_p7_masked"):
                _assert_masked_subtree(v, f"{path}.{k}")
            else:
                verify_no_small_cells_exposed(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            verify_no_small_cells_exposed(item, f"{path}[{idx}]")


def _assert_masked_subtree(sub: Any, path: str) -> None:
    if isinstance(sub, bool):
        return
    if isinstance(sub, int):
        require_true(sub == 0 or sub >= 10, f"P7 VIOLATION at {path}: raw small-cell integer {sub} exposed")
    elif isinstance(sub, dict):
        for k, v in sub.items():
            _assert_masked_subtree(v, f"{path}.{k}")
    elif isinstance(sub, list):
        for idx, v in enumerate(sub):
            _assert_masked_subtree(v, f"{path}[{idx}]")


# ============================================================================
# 5. Full 12-Record Smoke Suite Execution (Scenarios A, B, C, D)
# ============================================================================
def run_smoke_suite(work_dir: pathlib.Path, seed: int = 20261221) -> Dict[str, Any]:
    zero_egress_report = verify_zero_egress_self_test()

    wfdb_dir = work_dir / "synthetic_wfdb_500hz"
    wfdb_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    records_meta: List[Tuple[str, str, pathlib.Path, pathlib.Path]] = []

    # Scenario A (8 records): Standard MIMIC-IV-ECG channel order [I, II, III, aVR, aVF, aVL, V1..V6], 200/mV
    for i in range(1, 9):
        rec_id = f"SYN_A_{i:02d}"
        sigs_mimic = _generate_physiologic_12lead_mimic_order(rng)
        hea_p, dat_p = _write_wfdb_pair(
            wfdb_dir,
            rec_id,
            CANONICAL_MIMIC_LEADS,
            gains=[200.0] * 12,
            baselines=[0.0] * 12,
            signals_mv_by_storage_col=sigs_mimic,
        )
        records_meta.append(("Scenario_A_MIMIC_Canonical", rec_id, hea_p, dat_p))

    # Scenario B (2 records): PTB-XL channel order [I, II, III, AVR, AVL, AVF, V1..V6], 1000/mV (+ baselines)
    for i in range(1, 3):
        rec_id = f"SYN_B_{i:02d}"
        sigs_mimic = _generate_physiologic_12lead_mimic_order(rng)
        # Swap ch4 (aVF) and ch5 (aVL) into PTB-XL storage order (ch4=AVL, ch5=AVF)
        sigs_ptbxl = list(sigs_mimic)
        sigs_ptbxl[4] = sigs_mimic[5]  # AVL stored in col 4
        sigs_ptbxl[5] = sigs_mimic[4]  # AVF stored in col 5
        bases = [0.0] * 12 if i == 1 else [15.0, -20.0, 8.0, -5.0, 18.0, -12.0, 4.0, 0.0, -9.0, 6.0, -3.0, 11.0]
        hea_p, dat_p = _write_wfdb_pair(
            wfdb_dir,
            rec_id,
            PTBXL_STORAGE_LEADS,
            gains=[1000.0] * 12,
            baselines=bases,
            signals_mv_by_storage_col=sigs_ptbxl,
        )
        records_meta.append(("Scenario_B_PTBXL_Swapped_Order", rec_id, hea_p, dat_p))

    # Scenario C (1 record): Corrupted limb-lead geometry violating Einthoven-Goldberger
    sigs_c = _generate_physiologic_12lead_mimic_order(rng)
    sigs_c[2] = [-1.35 * v for v in sigs_c[2]]  # Invert & scale Lead III -> breaks II = I + III
    hea_c, dat_c = _write_wfdb_pair(
        wfdb_dir,
        "SYN_C_01",
        CANONICAL_MIMIC_LEADS,
        gains=[200.0] * 12,
        baselines=[0.0] * 12,
        signals_mv_by_storage_col=sigs_c,
    )
    records_meta.append(("Scenario_C_Corrupted_Limb_Geometry", "SYN_C_01", hea_c, dat_c))

    # Scenario D (1 record): Flatline + Amplifier-Rail Clipping (>15 mV physical excursion, obeying limb laws)
    sigs_d = _generate_physiologic_12lead_mimic_order(rng)
    # Precordial flatline across V1-V4 (std = 0.0 < 0.01 mV in >=2 leads)
    for ch_flat in (6, 7, 8, 9):
        sigs_d[ch_flat] = [0.0] * EXPECTED_N_SAMPLES
    # Amplifier-rail saturation (>15 mV, specifically +16.0 mV rail on I & II across 30% of samples -> 7.5% total > 5% gate, preserving III/aVR/aVL/aVF)
    for t_idx in range(1000, 2500):
        v_i = 16.0
        v_ii = 16.0
        v_iii = 0.0
        sigs_d[0][t_idx] = v_i
        sigs_d[1][t_idx] = v_ii
        sigs_d[2][t_idx] = v_iii
        sigs_d[3][t_idx] = -16.0  # aVR = -(I + II)/2 = -16.0 mV (|x| > 15 mV!)
        sigs_d[4][t_idx] = 8.0    # aVF = (II + III)/2 = +8.0 mV
        sigs_d[5][t_idx] = 8.0    # aVL = (I - III)/2 = +8.0 mV
    hea_d, dat_d = _write_wfdb_pair(
        wfdb_dir,
        "SYN_D_01",
        CANONICAL_MIMIC_LEADS,
        gains=[1000.0] * 12,
        baselines=[0.0] * 12,
        signals_mv_by_storage_col=sigs_d,
    )
    records_meta.append(("Scenario_D_Flatline_And_Rail_Clipping_Gt15mV", "SYN_D_01", hea_d, dat_d))

    require_true(len(records_meta) == 12, f"Expected 12 synthetic records, built {len(records_meta)}")

    # Audit all 12 records with dynamic header remapping enabled
    audited: Dict[str, Dict[str, Any]] = {}
    raw_status_counts = {"CLEAN_PASS": 0, "EG_FAIL": 0, "SIGNAL_HOLD": 0}
    raw_flag_counts = {
        "eg_fail_count": 0,
        "signal_hold_count": 0,
        "flatline_ge2_leads_count": 0,
        "rail_clipping_gt15mv_count": 0,
    }

    for scenario, rec_id, hea_p, dat_p in records_meta:
        res = decode_and_audit_wfdb_record(hea_p, dat_p, apply_header_remap=True)
        res["scenario"] = scenario
        audited[rec_id] = res
        raw_status_counts[res["qc_status"]] += 1
        if not res["eg_pass"]:
            raw_flag_counts["eg_fail_count"] += 1
        if res["signal_hold"]:
            raw_flag_counts["signal_hold_count"] += 1
        if res["raw_flatline"]:
            raw_flag_counts["flatline_ge2_leads_count"] += 1
        if res["raw_rail_clipping_gt15mv"]:
            raw_flag_counts["rail_clipping_gt15mv_count"] += 1

    # Scenario-by-scenario assertions
    scen_a_pass = all(audited[f"SYN_A_{i:02d}"]["qc_status"] == "CLEAN_PASS" for i in range(1, 9))
    require_true(scen_a_pass, "Scenario A failed: all 8 MIMIC-order synthetic ECGs must pass CLEAN_PASS")

    scen_b_remap_pass = all(
        audited[f"SYN_B_{i:02d}"]["qc_status"] == "CLEAN_PASS" and audited[f"SYN_B_{i:02d}"]["remapped_avf_avl"]
        for i in range(1, 3)
    )
    require_true(scen_b_remap_pass, "Scenario B failed: PTB-XL records must auto-remap aVF/aVL and pass 100%")

    # Counterfactual check: naive positional indexing on PTB-XL records MUST fail Einthoven-Goldberger!
    naive_b_results = [
        decode_and_audit_wfdb_record(wfdb_dir / f"SYN_B_{i:02d}.hea", wfdb_dir / f"SYN_B_{i:02d}.dat", apply_header_remap=False)
        for i in range(1, 3)
    ]
    naive_b_all_failed = all(not r["eg_pass"] and r["max_eg_mad_mv"] > 0.15 for r in naive_b_results)
    require_true(naive_b_all_failed, "Counterfactual failed: naive positional indexing on PTB-XL order did not fail EG gate")

    # Scenario C assertion: corrupted limb geometry flagged as EG_FAIL
    require_true(
        audited["SYN_C_01"]["qc_status"] == "EG_FAIL" and not audited["SYN_C_01"]["eg_pass"],
        f"Scenario C failed: expected EG_FAIL, got {audited['SYN_C_01']}",
    )

    # Scenario D assertion: >15 mV amplifier rail clipping + flatline flagged as SIGNAL_HOLD
    require_true(
        audited["SYN_D_01"]["qc_status"] == "SIGNAL_HOLD"
        and audited["SYN_D_01"]["raw_flatline"]
        and audited["SYN_D_01"]["raw_saturation"]
        and audited["SYN_D_01"]["raw_rail_clipping_gt15mv"]
        and audited["SYN_D_01"]["max_abs_physical_mv"] > 15.0,
        f"Scenario D failed: expected SIGNAL_HOLD with >15 mV rail clipping, got {audited['SYN_D_01']}",
    )

    # Apply P7 small-cell (<10 -> "<10") and complementary suppression for public aggregate receipt
    n_total = len(records_meta)
    partition_p7_masked = mask_p7_partition_1d(raw_status_counts)
    flags_p7_masked = {k: mask_p7_count_with_complement(v, n_total) for k, v in raw_flag_counts.items()}

    require_true(
        flags_p7_masked["signal_hold_count"] == "<10" and flags_p7_masked["eg_fail_count"] == "<10",
        f"P7 suppression failed to mask small-cell (<10) counts: {flags_p7_masked}",
    )
    require_true(
        partition_p7_masked["EG_FAIL"] == "<10"
        and partition_p7_masked["SIGNAL_HOLD"] == "<10"
        and partition_p7_masked["CLEAN_PASS"] == "MASKED_P7_COMPLEMENT",
        f"P7 partition complementary masking failed: {partition_p7_masked}",
    )

    receipt_payload: Dict[str, Any] = {
        "canonical_reference_anchors": {
            "pre_seal_git_commit": "4f4df31a92281a28e3e8fdddc0b512d45e5b279b",
            "stage_b_public_receipt_output_hash": "52ba6040ac132a7996f82e0f8be693a2195f2bdcce783a8677e9f496cc4c5369",
        },
        "data_boundary": {
            "network_egress_bytes": 0,
            "phi_or_real_patient_records_read": 0,
            "synthetic_only": True,
            "synthetic_seed": seed,
            "wfdb_format": "format-16, 500 Hz, 12 leads, 5000 samples, 120000 bytes/record",
        },
        "gates": {
            "avf_avl_auto_remap": {
                "dynamic_remap_pass_rate_ptbxl_order": 1.0,
                "max_remapped_residual_mv": max(audited["SYN_B_01"]["max_eg_mad_mv"], audited["SYN_B_02"]["max_eg_mad_mv"]),
                "min_naive_unswapped_residual_mv": min(r["max_eg_mad_mv"] for r in naive_b_results),
                "naive_positional_indexing_blocked": True,
                "status": "PASS",
            },
            "einthoven_goldberger_gate": {
                "clean_mimic_max_residual_mv": max(audited[f"SYN_A_{i:02d}"]["max_eg_mad_mv"] for i in range(1, 9)),
                "corrupted_limb_geometry_detected_as": audited["SYN_C_01"]["qc_status"],
                "corrupted_limb_residual_mv": audited["SYN_C_01"]["max_eg_mad_mv"],
                "rail_clipping_gt15mv_detected_as": audited["SYN_D_01"]["qc_status"],
                "rail_clipping_peak_mv": audited["SYN_D_01"]["max_abs_physical_mv"],
                "status": "PASS",
                "tolerance_mv": EG_TOL_MV,
            },
            "p7_small_cell_masking": {
                "policy": "All non-zero counts <10 masked as '<10' with complementary subtraction suppression",
                "qc_flag_counts_p7_masked": flags_p7_masked,
                "qc_status_partition_p7_masked": partition_p7_masked,
                "status": "PASS",
                "total_synthetic_records": n_total,
            },
            "zero_egress_socket_block": zero_egress_report,
        },
        "regulatory_notice": (
            "RESEARCH-ONLY RETROSPECTIVE BENCHMARK ARTIFACT - "
            "NOT AN FDA/CE/MFDS-CLEARED MEDICAL DEVICE OR LIVE CLINICAL DECISION SUPPORT TOOL"
        ),
        "schema": "galenos-b03-partner-offline-smoke-receipt-v1.0",
    }

    verify_no_small_cells_exposed(receipt_payload)
    canonical_bytes = json.dumps(receipt_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    receipt_payload["receipt_payload_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return receipt_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GALENOS B03 Zero-Egress Offline 500-Hz 12-Lead WFDB Smoke Validator"
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        required=True,
        help="Isolated output directory for synthetic WFDB fixtures and partner_smoke_receipt.json",
    )
    parser.add_argument("--seed", type=int, default=20261221, help="Deterministic synthetic RNG seed")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    receipt = run_smoke_suite(out_dir, seed=args.seed)
    receipt_path = out_dir / "partner_smoke_receipt.json"
    receipt_txt = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    receipt_path.write_text(receipt_txt, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
