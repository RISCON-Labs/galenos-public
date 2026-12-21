#!/usr/bin/env python3
"""GALENOS B03 (Paper 3) Two-Stage Confirmatory ECG Pipeline (v3.8 — Hardened Pre-Seal).

Implements PROTOCOL_v3_preseal.md v3.8 verbatim (remediating all cross-model static audit findings):
  1. `--stage stage-a`: Strictly DEV-only (`ECG_DEV` exact 60,000 = 48,000 DEV_TRAIN + 12,000 DEV_VAL).
       - Splits DEV_TRAIN (48,000) deterministically into DEV_FIT (7/8) and DEV_ES (1/8) with verified
         subject & rel_path isolation so DEV_VAL (12,000) is 100% UNSEEN by all 11 neural backbones,
         2 WaveBio GBDTs, and demographic comparators (D1/D0/D1b).
       - Fits temperature scalers, stacking weights, D3_RawECG_Plus_AgeSex, and tau_epi_90 strictly on
         unseen DEV_VAL (12,000), verifying optimizer convergence and finite parameters.
       - Serializes frozen checkpoints (.pt loaded strictly with weights_only=True, .txt, .cbm, JSON)
         and writes `SHA256SUMS_STAGE_A_FROZEN.txt`.
  2. `--stage dry-run-dev`: Verifies `SHA256SUMS_STAGE_A_FROZEN.txt`, executes the full Stage B metric
       engine on authenticated DEV_VAL + a synthetic 500 Hz PTB-XL-ordered cohort (120,000 bytes/rec),
       runs M1-M5 counterfactuals, and writes `dryrun_stage_a_receipt.json` (0 held-out access).
  3. `--stage stage-b`: Atomic single-shot unseal on untouched reserve `ECG_SEALED_B` (11,987 unique MIMIC
       subjects, parity % 2 == 1, native 500 Hz) and external human-validated `PTB-XL Fold 10` (2,198
       records, 1,904 unique patients, native 500 Hz). Pins canonical lock/burn/receipt paths inside
       `--work-dir`, validates all config & Stage A manifests BEFORE acquiring O_CREAT|O_EXCL joint lock,
       validates B metadata BEFORE waveform reads, persists an irreversible `METRICS_STARTED.burn`
       marker BEFORE computing the first held-out metric, enforces strict 500 Hz grammar, strict H1c
       open-interval bounds, global cross-table P7 suppression, and atomic fsync+os.replace commit.
"""
from __future__ import annotations

import argparse
import ast
import copy
import datetime
import gc
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_DIR = SCRIPT_DIR / "lib"
for _p in (str(SCRIPT_DIR), str(LIB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import galenos_3track_gates as gates  # noqa: E402
import phase2_integrity as integ  # noqa: E402
import run_stage1c2_ecg as v40  # noqa: E402
import run_stage1c2_ecg_v41 as v41  # noqa: E402
import run_stage1c2_ecg_v42 as v42  # noqa: E402
import test_ptbxl_lead_swap as lswap  # noqa: E402

SEED = 20261215
BOOT_SEED = 20261221
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DCA_GRID = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
PT_HOLD = 0.10
FIXED_RISK_BANDS = ((0.0, 0.05, "[0.00, 0.05)"), (0.05, 0.15, "[0.05, 0.15)"), (0.15, 1.000001, "[0.15, 1.00]"))

EXPECTED_PATHOLOGY_COLS = ["y_afib", "y_stach", "y_sbrady", "y_rbbb", "y_lbbb", "y_lvh", "y_longqt", "y_mi", "y_abnormal"]
EXPECTED_PTBXL10_POS = [157, 82, 64, 166, 62, 177, 11, 415, 1244]

NEURAL_12L_GAL_NAMES = [
    "12L_MultiScaleSE",
    "12L_ConvNeXt1DSE",
    "12L_BiGRUAtt",
    "12L_InceptionSE",
    "12L_MortBiGRU_Spec",
    "12L_MortSpectro2D_Spec",
]
NEURAL_1L_GAL_NAMES = [
    "1L_MultiScaleSE",
    "1L_BiGRUAtt",
    "1L_InceptionSE",
]
ALL_NEURAL_NAMES = ["12L_B1_XResNet1D"] + NEURAL_12L_GAL_NAMES + ["1L_B1_XResNet1D"] + NEURAL_1L_GAL_NAMES

REQUIRED_CODE_RELS = [
    "PROTOCOL_v3_preseal.md",
    "test_ptbxl_lead_swap.py",
    "phase3_ecg_confirmatory_v3.py",
    "lib/galenos_3track_gates.py",
    "lib/phase2_integrity.py",
    "lib/run_stage1c2_ecg.py",
    "lib/run_stage1c2_ecg_v41.py",
    "lib/run_stage1c2_ecg_v42.py",
]


def _set_standby_timeout(minutes: int) -> None:
    if platform.system().lower() == "windows":
        subprocess.run(["powercfg", "/change", "standby-timeout-ac", str(minutes)], check=False)


def _assert_finite_probs(p: np.ndarray, label: str) -> None:
    a = np.asarray(p, dtype=np.float64)
    integ.require_true(bool(np.all(np.isfinite(a))), f"M3 BLOCK: non-finite probabilities in {label}")
    integ.require_true(bool(np.all((a >= 0.0) & (a <= 1.0))), f"M3 BLOCK: out-of-range probabilities in {label}")


def make_neural_model(name: str) -> nn.Module:
    if name == "12L_B1_XResNet1D":
        return v40.XResNet1D(12, 10)
    if name == "12L_MultiScaleSE":
        return v40.MultiScaleSEResNet1D(12, 10)
    if name == "12L_ConvNeXt1DSE":
        return v40.ConvNeXt1DSE(12, 10)
    if name == "12L_BiGRUAtt":
        return v41.BiGRUAttResNet1D(12, 10)
    if name == "12L_InceptionSE":
        return v41.InceptionTime1DSE(12, 10)
    if name == "12L_MortBiGRU_Spec":
        return v41.BiGRUAttResNet1D(12, 10)
    if name == "12L_MortSpectro2D_Spec":
        return v42.DualBranchSpectroResNet1D(12, 10)
    if name == "1L_B1_XResNet1D":
        return v40.XResNet1D(1, 10)
    if name == "1L_MultiScaleSE":
        return v40.MultiScaleSEResNet1D(1, 10)
    if name == "1L_BiGRUAtt":
        return v41.BiGRUAttResNet1D(1, 10)
    if name == "1L_InceptionSE":
        return v41.InceptionTime1DSE(1, 10)
    raise gates.GateViolation(f"Unknown neural model name: {name}")


def load_validated_mimic_csv(meta_csv: pathlib.Path) -> Tuple[pd.DataFrame, str]:
    """Read & hash the SAME immutable CSV byte snapshot without silent pandas NA coercion (closes P1-01, P1-03, P1-04)."""
    raw_bytes = meta_csv.read_bytes()
    csv_sha = hashlib.sha256(raw_bytes).hexdigest()
    df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False)
    integ.require_true("subject_id" not in df.columns, f"M1 BLOCK: raw subject_id in {meta_csv}")
    for req_col in ("rel_path", "subject_hmac", "split", "gender", "anchor_age", "mort_1yr"):
        integ.require_true(req_col in df.columns, f"M1 BLOCK: missing column {req_col} in {meta_csv}")
    df["subject_hmac"] = df["subject_hmac"].astype(str).str.strip().str.lower()
    df["rel_path"] = df["rel_path"].astype(str).str.strip()
    integ.require_true(df["subject_hmac"].nunique() == len(df), "M5 BLOCK: ECG CSV must be 1 unique patient per row")
    integ.require_true(df["rel_path"].nunique() == len(df), f"M1 BLOCK: duplicate rel_path in {meta_csv}")
    return df, csv_sha


def extract_mimic_targets(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Validate strict binary {0, 1} diagnostic labels and {0, 1, ''} mort_1yr (closes P1-04, P1-09)."""
    integ.require_true(list(v40.PATHOLOGY_COLS) == EXPECTED_PATHOLOGY_COLS, f"L1 BLOCK: PATHOLOGY_COLS mismatch {v40.PATHOLOGY_COLS}")
    Y = np.zeros((len(df), 10), dtype=np.float32)
    M = np.ones((len(df), 10), dtype=np.float32)
    for j, c in enumerate(EXPECTED_PATHOLOGY_COLS):
        integ.require_true(c in df.columns, f"M1 BLOCK: missing target column {c}")
        vals_s = df[c].astype(str).str.strip()
        bad = ~vals_s.isin(["0", "1", "0.0", "1.0"])
        integ.require_true(not bool(bad.any()), f"M1 BLOCK: invalid/blank diagnostic values in {c}: {vals_s[bad].unique()[:5].tolist()}")
        Y[:, j] = vals_s.astype(np.float32).values

    raw_m = df["mort_1yr"].astype(str).str.strip()
    valid_m = raw_m.isin(["", "0", "1", "0.0", "1.0"])
    integ.require_true(bool(valid_m.all()), f"M1 BLOCK: invalid non-blank mort_1yr tokens: {raw_m[~valid_m].unique()[:5].tolist()}")
    non_blank = raw_m != ""
    M[:, 9] = non_blank.astype(np.float32).values
    Y[non_blank, 9] = raw_m[non_blank].astype(np.float32).values
    return Y, M


def decode_mimic_ecg_tars(
    df: pd.DataFrame,
    csv_sha: str,
    tar_dir: pathlib.Path,
    npy_cache: pathlib.Path,
    allow_npy_reuse: bool,
    cohort_label: str,
    unlink_tars_after_decode: bool = True,
    expected_npy_sha256: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Decode validated MIMIC-IV-ECG DataFrame without second CSV read; authenticates cache (closes P0-05, P0-06)."""
    decoder_sha = integ.sha256_file(SCRIPT_DIR / "test_ptbxl_lead_swap.py")
    prov_path = npy_cache.with_suffix(".prov.json")
    qual_path = npy_cache.with_suffix(".qual.npz")

    if allow_npy_reuse and npy_cache.exists() and prov_path.exists() and qual_path.exists():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        act_npy_sha = integ.sha256_file(npy_cache)
        if expected_npy_sha256 is not None:
            integ.require_true(act_npy_sha == expected_npy_sha256, f"M4 BLOCK: cached NPY SHA mismatch vs frozen anchor ({act_npy_sha} != {expected_npy_sha256})")
        if (
            prov.get("csv_sha256") == csv_sha
            and prov.get("decoder_sha256") == decoder_sha
            and prov.get("n_rows") == len(df)
            and prov.get("dtype") == "float16"
            and prov.get("npy_sha256") == act_npy_sha
            and prov.get("qual_npz_sha256") == integ.sha256_file(qual_path)
        ):
            X = np.array(np.load(npy_cache, mmap_mode="r"), dtype=np.float16)
            integ.require_true(X.shape == (len(df), 12, 1000) and X.dtype == np.float16, f"M4 BLOCK: cached NPY shape/dtype mismatch {X.shape}")
            qz = np.load(qual_path)
            raw_flat = qz["raw_flatline"].astype(bool)
            raw_sat = qz["raw_saturation"].astype(bool)
            integ.require_true(len(raw_flat) == len(df) and len(raw_sat) == len(df), "M4 BLOCK: cached qual_npz length mismatch")
            eg = lswap.verify_einthoven_goldberger_array(X, tol_mv=0.02, min_pass_fraction=0.99, cohort_label=cohort_label)
            return X, raw_flat, raw_sat, {**prov["decode_summary"], "cache_reused_authenticated": True, "einthoven_goldberger": eg}
        raise gates.GateViolation(f"M4 BLOCK: stale or unauthenticated waveform cache at {npy_cache}; delete cache to rebuild")

    N = len(df)
    path_to_idx = {str(p): i for i, p in enumerate(df["rel_path"].astype(str))}
    X = np.zeros((N, 12, 1000), dtype=np.float16)
    seen = np.zeros(N, dtype=bool)
    raw_flat = np.zeros(N, dtype=bool)
    raw_sat = np.zeros(N, dtype=bool)
    pre_eg_4 = np.zeros((N, 4), dtype=np.float32)  # [einthoven, aVR, aVL, aVF]
    tars = sorted(tar_dir.glob("*.tar"))
    integ.require_true(len(tars) > 0, f"M1 BLOCK: no .tar files found in {tar_dir}")
    t0 = time.time()

    for tar_p in tars:
        buf_dat: Dict[str, bytes] = {}
        buf_hea: Dict[str, str] = {}
        with tarfile.open(tar_p, "r:") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                if name.endswith(".dat"):
                    stem = name[:-4]
                    integ.require_true(stem in path_to_idx, f"M1 BLOCK: unauthorized ECG {stem} in {tar_p.name}")
                    integ.require_true(stem not in buf_dat and not seen[path_to_idx[stem]], f"M1 BLOCK: duplicate .dat member {stem} in {tar_p.name}")
                    buf_dat[stem] = fobj.read()
                elif name.endswith(".hea"):
                    stem = name[:-4]
                    integ.require_true(stem in path_to_idx, f"M1 BLOCK: unauthorized ECG header {stem} in {tar_p.name}")
                    integ.require_true(stem not in buf_hea and not seen[path_to_idx[stem]], f"M1 BLOCK: duplicate .hea member {stem} in {tar_p.name}")
                    buf_hea[stem] = fobj.read().decode("utf-8", errors="strict")
        for stem, db in buf_dat.items():
            integ.require_true(stem in buf_hea and bool(buf_hea[stem].strip()), f"M1 BLOCK: missing .hea for {stem}")
            idx = path_to_idx[stem]
            dec, meta = lswap.parse_wfdb_canonical_12lead_to_100hz(db, buf_hea[stem])
            integ.require_true(meta["record_name"] == pathlib.Path(stem).name, f"L1 BLOCK: header record_name {meta['record_name']!r} != stem {pathlib.Path(stem).name!r}")
            integ.require_true(meta["raw_names"][0].upper() == "I", f"L1 BLOCK: ch0 != I in {stem}")
            X[idx] = dec
            raw_flat[idx] = meta["raw_flatline"]
            raw_sat[idx] = meta["raw_saturation"]
            peg = meta["pre_median_einthoven_goldberger_mv"]
            pre_eg_4[idx] = [peg["einthoven"], peg["aVR"], peg["aVL"], peg["aVF"]]
            seen[idx] = True
        if unlink_tars_after_decode:
            tar_p.unlink(missing_ok=True)
        print(f"  [ECG decode {cohort_label}] {tar_p.name} -> {int(seen.sum())}/{N} ({time.time()-t0:.1f}s)", flush=True)

    integ.require_true(int(seen.sum()) == N, f"M1 BLOCK: missing {N - int(seen.sum())}/{N} ECG waveforms in {cohort_label}")
    eg = lswap.verify_einthoven_goldberger_array(X, tol_mv=0.02, min_pass_fraction=0.99, cohort_label=cohort_label)
    pre_max = pre_eg_4.max(axis=1)
    decode_summary = {
        "n_records": N,
        "pre_median_physical_mv_pass_fraction_lt002": round(float((pre_max < 0.02).mean()), 6),
        "pre_median_physical_mv_p99": round(float(np.quantile(pre_max, 0.99)), 6),
        "pre_median_per_law_median_mv": {
            "einthoven": round(float(np.median(pre_eg_4[:, 0])), 6),
            "aVR": round(float(np.median(pre_eg_4[:, 1])), 6),
            "aVL": round(float(np.median(pre_eg_4[:, 2])), 6),
            "aVF": round(float(np.median(pre_eg_4[:, 3])), 6),
        },
        "einthoven_goldberger": eg,
        "cache_reused_authenticated": False,
    }
    npy_cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_cache, X)
    act_npy_sha = integ.sha256_file(npy_cache)
    if expected_npy_sha256 is not None:
        integ.require_true(act_npy_sha == expected_npy_sha256, f"M4 BLOCK: freshly decoded NPY SHA mismatch vs frozen anchor ({act_npy_sha} != {expected_npy_sha256})")
    np.savez_compressed(qual_path, raw_flatline=raw_flat, raw_saturation=raw_sat, pre_median_eg_4=pre_eg_4)
    prov_obj = {
        "cohort": cohort_label,
        "csv_sha256": csv_sha,
        "decoder_sha256": decoder_sha,
        "n_rows": N,
        "dtype": "float16",
        "npy_sha256": act_npy_sha,
        "qual_npz_sha256": integ.sha256_file(qual_path),
        "decode_summary": decode_summary,
    }
    prov_path.write_text(json.dumps(prov_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    decode_summary["qual_npz_sha256"] = prov_obj["qual_npz_sha256"]
    return X, raw_flat, raw_sat, decode_summary


def _decode_ptbxl_folder(
    ptbxl_dir: pathlib.Path,
    diag_out_npz: pathlib.Path,
    expected_n: int,
    expected_pats: int,
    expected_second_op: Optional[int],
    expected_pos: Optional[List[int]],
    cohort_label: str,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Shared strict 500 Hz PTB-XL CSV+SCP+WFDB loader used by BOTH Stage B Fold 10 and dry-run-dev (closes P1-04, P1-06)."""
    integ.require_true(list(v40.PATHOLOGY_COLS) == EXPECTED_PATHOLOGY_COLS, "L1 BLOCK: PATHOLOGY_COLS order mismatch")
    db_csv = ptbxl_dir / "ptbxl_database.csv"
    scp_csv = ptbxl_dir / "scp_statements.csv"
    integ.require_true(db_csv.exists() and scp_csv.exists(), f"M1 BLOCK: missing PTB-XL CSVs in {ptbxl_dir}")

    scp_df = pd.read_csv(scp_csv, index_col=0)
    mi_codes = set(scp_df.index[scp_df["diagnostic_class"] == "MI"].astype(str).tolist())
    integ.require_true(len(mi_codes) >= 1, f"L1 BLOCK: unexpected MI SCP code count {len(mi_codes)}")

    df_all = pd.read_csv(db_csv)
    df10 = df_all[df_all["strat_fold"] == 10].reset_index(drop=True)
    integ.require_true(len(df10) == expected_n, f"L1 BLOCK: expected {expected_n} PTB-XL Fold 10 records, got {len(df10)}")
    integ.require_true(bool(df10["patient_id"].notna().all()), "L1 BLOCK: missing patient_id in PTB-XL Fold 10")
    integ.require_true(df10["filename_hr"].astype(str).nunique() == expected_n, "L1 BLOCK: duplicate filename_hr in PTB-XL Fold 10")
    n_pats = int(df10["patient_id"].nunique())
    integ.require_true(n_pats == expected_pats, f"L1 BLOCK: expected {expected_pats} unique PTB-XL patients, got {n_pats}")
    integ.require_true(bool((df10["validated_by_human"] == True).all()), "L1 BLOCK: Fold 10 not 100% validated_by_human")  # noqa: E712
    n_second_op = int((df10["second_opinion"] == True).sum())  # noqa: E712
    if expected_second_op is not None:
        integ.require_true(n_second_op == expected_second_op, f"L1 BLOCK: expected second_opinion == {expected_second_op}, got {n_second_op}")

    rec_root = ptbxl_dir / "records500_fold10"
    if not rec_root.exists():
        rec_root = ptbxl_dir

    N = len(df10)
    X = np.zeros((N, 12, 1000), dtype=np.float16)
    Y9 = np.zeros((N, 9), dtype=np.float32)
    pre_eg_4 = np.zeros((N, 4), dtype=np.float32)
    h_manifest = hashlib.sha256()
    seen = 0
    lead0_names, raw_lead4_names, raw_lead5_names = set(), set(), set()

    for i, row in df10.iterrows():
        rel = str(row["filename_hr"]).strip()
        hea_p = rec_root / (rel + ".hea")
        dat_p = rec_root / (rel + ".dat")
        integ.require_true(hea_p.exists() and dat_p.exists(), f"L1 BLOCK: missing PTB-XL 500Hz waveform {rel} under {rec_root}")
        hea_bytes = hea_p.read_bytes()
        dat_bytes = dat_p.read_bytes()
        h_manifest.update(rel.encode("utf-8"))
        h_manifest.update(hashlib.sha256(hea_bytes).digest())
        h_manifest.update(hashlib.sha256(dat_bytes).digest())

        dec, meta = lswap.parse_wfdb_canonical_12lead_to_100hz(dat_bytes, hea_bytes.decode("utf-8", errors="strict"))
        integ.require_true(meta["record_name"] == pathlib.Path(rel).name, f"L1 BLOCK: PTB-XL record_name {meta['record_name']!r} != {pathlib.Path(rel).name!r}")
        integ.require_true(meta["raw_names"][0].upper() == "I", f"L1 BLOCK: PTB-XL ch0 != I in {rel}")
        peg = meta["pre_median_einthoven_goldberger_mv"]
        pre_eg_4[i] = [peg["einthoven"], peg["aVR"], peg["aVL"], peg["aVF"]]
        lead0_names.add(meta["raw_names"][0])
        raw_lead4_names.add(meta["raw_names"][4])
        raw_lead5_names.add(meta["raw_names"][5])
        X[i] = dec
        seen += 1

        sc = ast.literal_eval(str(row["scp_codes"]))
        Y9[i, 0] = 1.0 if ("AFIB" in sc or "AFLT" in sc) else 0.0
        Y9[i, 1] = 1.0 if ("STACH" in sc) else 0.0
        Y9[i, 2] = 1.0 if ("SBRAD" in sc) else 0.0
        Y9[i, 3] = 1.0 if (sc.get("CRBBB", 0) >= 50 or sc.get("IRBBB", 0) >= 50) else 0.0
        Y9[i, 4] = 1.0 if (sc.get("CLBBB", 0) >= 50 or sc.get("ILBBB", 0) >= 50) else 0.0
        Y9[i, 5] = 1.0 if (sc.get("LVH", 0) >= 50) else 0.0
        Y9[i, 6] = 1.0 if ("LNGQT" in sc) else 0.0
        Y9[i, 7] = 1.0 if any(sc.get(code, 0) >= 50 for code in mi_codes) else 0.0
        Y9[i, 8] = 1.0 if (sc.get("NORM", 0) < 50) else 0.0

    integ.require_true(seen == N, f"L1 BLOCK: PTB-XL missing records ({seen}/{N})")
    actual_pos = [int(Y9[:, j].sum()) for j in range(9)]
    if expected_pos is not None:
        integ.require_true(actual_pos == expected_pos, f"L1 BLOCK: PTB-XL Fold 10 positive counts {actual_pos} != expected {expected_pos}")
    eg = lswap.verify_einthoven_goldberger_array(X, tol_mv=0.02, min_pass_fraction=0.99, cohort_label=cohort_label)

    diag_out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(diag_out_npz, pre_median_eg_4=pre_eg_4)
    pre_max = pre_eg_4.max(axis=1)
    prov = {
        "ptbxl_database_sha256": integ.sha256_file(db_csv),
        "scp_statements_sha256": integ.sha256_file(scp_csv),
        "waveforms_manifest_sha256": h_manifest.hexdigest(),
        "per_record_residuals_npz_sha256": integ.sha256_file(diag_out_npz),
        "source_fs_hz": 500,
        "preprocessing_identical_5sample_decimation": True,
        "n_records": N,
        "n_unique_patients": n_pats,
        "validated_by_human_fraction": 1.0,
        "second_opinion_count": n_second_op,
        "second_opinion_fraction": round(n_second_op / N, 4),
        "observed_raw_ch0_names": sorted(lead0_names),
        "observed_raw_ch4_names_remapped_to_ch5": sorted(raw_lead4_names),
        "observed_raw_ch5_names_remapped_to_ch4": sorted(raw_lead5_names),
        "pre_median_physical_mv_pass_fraction_lt002": round(float((pre_max < 0.02).mean()), 6),
        "pre_median_physical_mv_p99": round(float(np.quantile(pre_max, 0.99)), 6),
        "pre_median_per_law_median_mv": {
            "einthoven": round(float(np.median(pre_eg_4[:, 0])), 6),
            "aVR": round(float(np.median(pre_eg_4[:, 1])), 6),
            "aVL": round(float(np.median(pre_eg_4[:, 2])), 6),
            "aVF": round(float(np.median(pre_eg_4[:, 3])), 6),
        },
        "einthoven_goldberger_gate": eg,
    }
    return df10, X, Y9, prov


def load_ptbxl_fold10(ptbxl_dir: pathlib.Path, diag_out_npz: pathlib.Path) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, Any]]:
    return _decode_ptbxl_folder(ptbxl_dir, diag_out_npz, expected_n=2198, expected_pats=1904, expected_second_op=68, expected_pos=EXPECTED_PTBXL10_POS, cohort_label="PTBXL_FOLD10")


def _infer_logits(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    ds = TensorDataset(torch.from_numpy(X))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    model.eval()
    chunks = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        for (xb,) in dl:
            chunks.append(model(xb.to(DEVICE, dtype=torch.float32, non_blocking=True)).float().cpu().numpy())
    out = np.vstack(chunks)
    integ.require_true(bool(np.all(np.isfinite(out))), "M3 BLOCK: non-finite neural logits")
    return out


def train_and_save_neural(
    name: str,
    X_fit: np.ndarray, Y_fit: np.ndarray, M_fit: np.ndarray,
    X_es: np.ndarray, Y_es: np.ndarray, M_es: np.ndarray,
    epochs: int, clean_tail: int, aug_mode: str,
    task_weights: List[float], use_ema: bool, select_metric: str,
    lr: float, wd: float, seed: int, out_pt: pathlib.Path,
) -> float:
    """Train neural backbone strictly on DEV_FIT with early stopping strictly on DEV_ES (ZERO DEV_VAL!)."""
    v40.set_seeds(seed)
    ds_tr = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit), torch.from_numpy(M_fit))
    dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)

    model = make_neural_model(name).to(DEVICE)
    ema_model = copy.deepcopy(model).to(DEVICE) if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    tw = torch.tensor(task_weights, device=DEVICE, dtype=torch.float32).view(1, 10)

    best_score, best_state = -1.0, None
    t0 = time.time()
    m9_es = M_es[:, 9] > 0.5

    for ep in range(epochs):
        model.train()
        do_aug = (aug_mode != "none") and (ep < epochs - clean_tail)
        for xb, yb, mb in dl_tr:
            xb = xb.to(DEVICE, dtype=torch.float32, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            mb = mb.to(DEVICE, non_blocking=True)
            if do_aug:
                if aug_mode == "v40_full":
                    scale = 1.0 + 0.12 * torch.randn((xb.size(0), xb.size(1), 1), device=DEVICE)
                    xb = xb * scale + 0.025 * torch.randn_like(xb)
                    if xb.size(1) == 12:
                        ld_mask = (torch.rand((xb.size(0), 12, 1), device=DEVICE) > 0.08).float()
                        xb = xb * ld_mask
                elif aug_mode == "v41_gentle":
                    scale = 1.0 + 0.08 * torch.randn((xb.size(0), 1, 1), device=DEVICE)
                    xb = xb * scale + 0.015 * torch.randn_like(xb)
                    shift = int(torch.randint(-20, 21, (1,)).item())
                    if shift != 0:
                        xb = torch.roll(xb, shifts=shift, dims=-1)
                elif aug_mode == "voltage_preserving":
                    shift = int(torch.randint(-60, 61, (1,)).item())
                    if shift != 0:
                        xb = torch.roll(xb, shifts=shift, dims=2)
                    xb = xb + 0.012 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(xb)
                loss = (F.binary_cross_entropy_with_logits(out, yb, reduction="none") * mb * tw).sum() / ((mb * tw).sum() + 1e-6)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            if ema_model is not None:
                with torch.no_grad():
                    for p_e, p in zip(ema_model.parameters(), model.parameters()):
                        p_e.data.mul_(0.992).add_(p.data, alpha=0.008)
                    for b_e, b in zip(ema_model.buffers(), model.buffers()):
                        b_e.data.copy_(b.data)
        sched.step()

        cands = [("raw", model)] + ([("ema", ema_model)] if ema_model is not None else [])
        for tag_m, me in cands:
            L_es = _infer_logits(me, X_es)
            P_es = v40.logit_to_prob(L_es)
            if select_metric == "mort":
                sc = float(roc_auc_score(Y_es[m9_es, 9], P_es[m9_es, 9]))
            elif select_metric == "v40":
                m9_auc = float(np.mean([roc_auc_score(Y_es[:, j], P_es[:, j]) for j in range(9)]))
                mort_a = float(roc_auc_score(Y_es[m9_es, 9], P_es[m9_es, 9]))
                sc = 0.70 * m9_auc + 0.30 * mort_a
            else:
                m9_auc = float(np.mean([roc_auc_score(Y_es[:, j], P_es[:, j]) for j in range(9)]))
                mort_a = float(roc_auc_score(Y_es[m9_es, 9], P_es[m9_es, 9]))
                sc = 0.55 * m9_auc + 0.45 * mort_a
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in me.state_dict().items()}
            if tag_m == ("ema" if ema_model is not None else "raw") and (ep == 0 or (ep + 1) % 4 == 0 or ep == epochs - 1):
                print(f"    [{name} ep {ep+1}/{epochs} {time.time()-t0:.0f}s] dev_es_score={sc:.4f} (best={best_score:.4f})", flush=True)

    integ.require_true(best_state is not None, f"M3 BLOCK: no valid checkpoint for {name}")
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_pt)

    del model, ema_model, opt, scaler, dl_tr, ds_tr, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    return float(best_score)


def infer_frozen_neural(name: str, pt_path: pathlib.Path, X: np.ndarray) -> np.ndarray:
    model = make_neural_model(name).to(DEVICE)
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    logits = _infer_logits(model, X)
    del model, state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return logits


def _fit_temp_1d_checked(logits: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    yf = np.asarray(y, dtype=np.float64)
    zf = np.asarray(logits, dtype=np.float64)
    def nll(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        q = v40.logit_to_prob(a * zf + b)
        return float(-np.mean(yf * np.log(q + 1e-12) + (1.0 - yf) * np.log(1.0 - q + 1e-12)))
    res = minimize(nll, np.array([1.0, 0.0]), bounds=[(0.25, 3.0), (-2.5, 2.5)], method="L-BFGS-B")
    integ.require_true(bool(res.success) and bool(np.all(np.isfinite(res.x))), f"L2 BLOCK: temp scaling failed to converge: {res.message}")
    return float(res.x[0]), float(res.x[1])


def fit_stack_1d_params(L_list: List[np.ndarray], y: np.ndarray, m: np.ndarray) -> Dict[str, Any]:
    K = len(L_list)
    mc = m > 0.5
    yc = y[mc]
    temps = []
    Z_cm = np.zeros((int(mc.sum()), K), dtype=np.float64)
    for k in range(K):
        ak, bk = _fit_temp_1d_checked(L_list[k][mc], yc)
        temps.append([float(ak), float(bk)])
        Z_cm[:, k] = ak * L_list[k][mc] + bk
    if K == 1:
        w = np.array([1.0], dtype=np.float64)
    else:
        def obj(rw: np.ndarray) -> float:
            ww = np.exp(rw - np.max(rw))
            ww = ww / np.sum(ww)
            p = v40.logit_to_prob(Z_cm @ ww)
            return float(-np.mean(yc * np.log(p + 1e-12) + (1.0 - yc) * np.log(1.0 - p + 1e-12)))
        res = minimize(obj, np.zeros(K), method="BFGS")
        if not (res.success and math.isfinite(float(res.fun)) and np.all(np.isfinite(res.x))):
            res = minimize(obj, np.zeros(K), method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-6, "fatol": 1e-7})
        integ.require_true(bool(res.success) and math.isfinite(float(res.fun)) and bool(np.all(np.isfinite(res.x))), f"L2 BLOCK: stack optimization failed to converge: {res.message}")
        w = np.exp(res.x - np.max(res.x))
        w = w / np.sum(w)
    zb = Z_cm @ w
    af, bf = _fit_temp_1d_checked(zb, yc)
    return {"temps": temps, "weights": [float(x) for x in w], "final_temp": [float(af), float(bf)]}


def apply_stack_1d_params(L_list: List[np.ndarray], params: Dict[str, Any]) -> np.ndarray:
    K = len(L_list)
    N = len(L_list[0])
    Z = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        ak, bk = params["temps"][k]
        Z[:, k] = ak * L_list[k] + bk
    w = np.asarray(params["weights"], dtype=np.float64)
    af, bf = params["final_temp"]
    p = v40.logit_to_prob(af * (Z @ w) + bf)
    _assert_finite_probs(p, "apply_stack_1d_params")
    return p


def fit_stack_multi_params(L_list: List[np.ndarray], Y: np.ndarray, M: np.ndarray, n_targets: int = 10) -> List[Dict[str, Any]]:
    return [fit_stack_1d_params([L[:, j] for L in L_list], Y[:, j], M[:, j]) for j in range(n_targets)]


def apply_stack_multi_params(L_list: List[np.ndarray], params_list: List[Dict[str, Any]]) -> np.ndarray:
    n_t = len(params_list)
    N = L_list[0].shape[0]
    P = np.zeros((N, n_t), dtype=np.float64)
    for j in range(n_t):
        P[:, j] = apply_stack_1d_params([L[:, j] for L in L_list], params_list[j])
    return P


def apply_linear_logistic(X: np.ndarray, coef: Sequence[float], intercept: float) -> np.ndarray:
    z = X @ np.asarray(coef, dtype=np.float64) + float(intercept)
    p = v40.logit_to_prob(z)
    _assert_finite_probs(p, "apply_linear_logistic")
    return p


# ---------------------------------------------------------------------------
# Calibration, DCA, HOLD, and 2,000-Replicate Cluster Bootstrap Statistics
# ---------------------------------------------------------------------------
def compute_calibration_full(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Unclipped AUROC/AUPRC/Brier/O:E; clipping restricted strictly to logit construction (closes P1-07)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    _assert_finite_probs(yp, "compute_calibration_full")
    yp_c = np.clip(yp, 1e-6, 1.0 - 1e-6)
    z = np.log(yp_c / (1.0 - yp_c))

    def nll_citl(a: np.ndarray) -> float:
        p = v40.logit_to_prob(a[0] + z)
        return float(-np.mean(yt * np.log(p + 1e-12) + (1.0 - yt) * np.log(1.0 - p + 1e-12)))

    r_citl = minimize(nll_citl, np.array([0.0]), method="BFGS")
    citl_ok = bool(r_citl.success and np.isfinite(r_citl.x[0]) and abs(float(r_citl.x[0])) < 20.0)
    citl = round(float(r_citl.x[0]), 4) if citl_ok else None

    def nll_slope(ab: np.ndarray) -> float:
        p = v40.logit_to_prob(ab[0] + ab[1] * z)
        return float(-np.mean(yt * np.log(p + 1e-12) + (1.0 - yt) * np.log(1.0 - p + 1e-12)))

    r_sl = minimize(nll_slope, np.array([0.0, 1.0]), method="BFGS")
    sl_ok = bool(r_sl.success and np.all(np.isfinite(r_sl.x)) and abs(float(r_sl.x[1])) < 20.0)
    cal_int_joint = round(float(r_sl.x[0]), 4) if sl_ok else None
    cal_slope = round(float(r_sl.x[1]), 4) if sl_ok else None
    oe = float(yt.sum() / max(float(yp.sum()), 1e-12))
    auc_raw = float(lswap.fast_auroc(yt, yp))

    return {
        "auroc": round(auc_raw, 4),
        "_auroc_raw": auc_raw,
        "auprc": round(float(average_precision_score(yt, yp)), 4),
        "brier": round(float(brier_score_loss(yt, yp)), 4),
        "ece_15bin": round(float(v40.compute_ece(yt, yp, 15)), 4),
        "cal_intercept_citl": citl,
        "cal_intercept_joint": cal_int_joint,
        "cal_slope": cal_slope,
        "cal_converged": bool(citl_ok and sl_ok),
        "oe_ratio": round(oe, 4),
    }


def _net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    pred = p >= pt
    tp = float(((pred) & (y > 0.5)).sum())
    fp = float(((pred) & (y <= 0.5)).sum())
    n = float(len(y))
    return float((tp / n) - (fp / n) * (pt / (1.0 - pt)))


def _ci_quantiles(arr: Sequence[float], expected_n: int, require_all: bool = True) -> Dict[str, Any]:
    a = np.asarray([x for x in arr if np.isfinite(x)], dtype=np.float64)
    if require_all:
        integ.require_true(len(a) == expected_n, f"L2 BLOCK: degenerate bootstrap replicates ({len(a)}/{expected_n})")
    else:
        integ.require_true(len(a) >= max(20, int(0.99 * expected_n)), f"L2 BLOCK: too many degenerate replicates ({len(a)}/{expected_n})")
    q0125, q025, q975, q9875 = np.quantile(a, [0.0125, 0.025, 0.975, 0.9875])
    return {
        "n_valid_reps": int(len(a)),
        "ci95": [round(float(q025), 4), round(float(q975), 4)],
        "ci975_bonf": [round(float(q0125), 4), round(float(q9875), 4)],
        "raw_ci975_bonf": [float(q0125), float(q9875)],
    }


def evaluate_hold_h2c(
    y: np.ndarray,
    p_d3: np.ndarray,
    u_epi: np.ndarray,
    tau_epi_90: float,
    raw_flat: np.ndarray,
    raw_sat: np.ndarray,
    n_total_cohort: int,
) -> Dict[str, Any]:
    """Pre-locked H2c selective HOLD on D3 mort_1yr with global cross-table P7 protection (closes P0-09, P1-06, P2-02)."""
    yt = (np.asarray(y, dtype=np.float64) > 0.5).astype(int)
    yp = np.asarray(p_d3, dtype=np.float64)
    _assert_finite_probs(yp, "evaluate_hold_h2c")
    N_elig = len(yt)
    flag_epi = u_epi > float(tau_epi_90)
    hold = flag_epi | raw_flat | raw_sat
    dec = ~hold

    n_hold = int(hold.sum())
    n_dec = int(dec.sum())
    abst_rate = float(n_hold / max(N_elig, 1))
    n_elig_masked = lswap.mask_p7_count_with_complement(N_elig, n_total_cohort)
    elig_is_masked = isinstance(n_elig_masked, str)

    c_low = dec & (yp < PT_HOLD)
    c_high = dec & (yp >= PT_HOLD)
    mat_action = np.array([
        [int(((yt == 0) & c_low).sum()), int(((yt == 0) & hold).sum()), int(((yt == 0) & c_high).sum())],
        [int(((yt == 1) & c_low).sum()), int(((yt == 1) & hold).sum()), int(((yt == 1) & c_high).sum())],
    ], dtype=int)
    # Separate integer-count suppression (blocks N_total - N_elig < 10 recovery) from internal small-cell rate protection:
    # When ONLY elig_is_masked=True (e.g., 1..9 unlinked subjects out of 12,000) while ALL internal HOLD/Decided/confusion
    # cells are >=10, suppress ALL integer counts in H2c to MASKED_P7 (zero integer denominators/numerators exist to invert N_elig)
    # while preserving continuous clinical utility rates (abstention_rate, error enrichment, Brier, calibration, band rates).
    action_has_small = any(0 < int(mat_action[r, c]) < 10 for r in (0, 1) for c in (0, 1, 2))
    hold_or_dec_small = bool((0 < n_hold < 10) or (0 < n_dec < 10))
    any_action_count_masked = bool(elig_is_masked or action_has_small or hold_or_dec_small)

    if any_action_count_masked:
        masked_action: List[List[Any]] = [["MASKED_P7"] * 3 for _ in range(2)]
    else:
        masked_action = [[int(mat_action[r, c]) for c in range(3)] for r in range(2)]

    if elig_is_masked or hold_or_dec_small:
        n_hold_out: Any = "MASKED_P7"
        n_dec_out: Any = "MASKED_P7"
    else:
        n_hold_out = int(n_hold)
        n_dec_out = int(n_dec)

    FINE_ATOMS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 1.000001))

    def _atoms_have_small(mask_sub: np.ndarray) -> bool:
        for lo, hi in FINE_ATOMS:
            bm = mask_sub & (yp >= lo) & (yp < hi)
            c0 = int(((yt == 0) & bm).sum())
            c1 = int(((yt == 1) & bm).sum())
            if (0 < c0 < 10) or (0 < c1 < 10):
                return True
        return False

    def _band_mat(mask_sub: np.ndarray) -> Tuple[np.ndarray, bool]:
        mat = np.zeros((2, 3), dtype=int)
        for bi, (lo, hi, _lbl) in enumerate(FIXED_RISK_BANDS):
            bm = mask_sub & (yp >= lo) & (yp < hi)
            mat[0, bi] = int(((yt == 0) & bm).sum())
            mat[1, bi] = int(((yt == 1) & bm).sum())
        has_small = any(0 < int(mat[r, c]) < 10 for r in (0, 1) for c in (0, 1, 2))
        return mat, has_small

    mat_band_dec, band_has_small_dec = _band_mat(dec)
    mat_band_hold, band_has_small_hold = _band_mat(hold)
    dec_atoms_small = _atoms_have_small(dec)
    hold_atoms_small = _atoms_have_small(hold)

    def band_table(mask_sub: np.ndarray, mat: np.ndarray, band_has_small: bool, suppress_counts: bool, suppress_rates: bool) -> Dict[str, Any]:
        hide_counts = bool(suppress_counts or band_has_small)
        hide_rates = bool(suppress_rates or band_has_small)
        counts_out = [["MASKED_P7"] * 3 for _ in range(2)] if hide_counts else [[int(mat[r, c]) for c in range(3)] for r in range(2)]
        obs_rates = []
        for bi, (lo, hi, lbl) in enumerate(FIXED_RISK_BANDS):
            bm = mask_sub & (yp >= lo) & (yp < hi)
            cnt = int(bm.sum())
            if (not hide_rates) and cnt >= 10:
                obs_rates.append({"band": lbl, "obs_mort_rate": round(float(yt[bm].mean()), 4), "mean_pred_prob": round(float(yp[bm].mean()), 4)})
            else:
                obs_rates.append({"band": lbl, "obs_mort_rate": "MASKED_P7", "mean_pred_prob": "MASKED_P7"})
        return {
            "rows": ["Alive_1yr", "Dead_1yr"],
            "cols": [b[2] for b in FIXED_RISK_BANDS],
            "counts_p7_masked": counts_out,
            "band_calibration": obs_rates,
        }

    # Counterfactual binary error err_i = 1[(p_i >= 0.10) != y_i]
    pred_hi = (yp >= PT_HOLD).astype(int)
    err_vec = (pred_hi != yt).astype(np.float64)
    if n_hold == 0 or n_dec == 0:
        err_status = "ZERO_DENOMINATOR_UNCOMPUTABLE"
        err_hold, err_dec, enrich, brier_hold, brier_dec, dec_cal = None, None, None, None, None, None
        protect_internal_rates = bool(action_has_small or hold_or_dec_small)
    else:
        err_hold_raw = float(err_vec[hold].mean())
        err_dec_raw = float(err_vec[dec].mean())
        brier_hold_raw = round(float(brier_score_loss(yt[hold], yp[hold])), 4)
        brier_dec_raw = round(float(brier_score_loss(yt[dec], yp[dec])), 4)

        def _cf_small(sub_m: np.ndarray) -> bool:
            n_sub = int(sub_m.sum())
            n_err = int(err_vec[sub_m].sum())
            tp = int(((yt == 1) & (pred_hi == 1) & sub_m).sum())
            fp = int(((yt == 0) & (pred_hi == 1) & sub_m).sum())
            fn = int(((yt == 1) & (pred_hi == 0) & sub_m).sum())
            tn = int(((yt == 0) & (pred_hi == 0) & sub_m).sum())
            return any(0 < c < 10 for c in (n_err, n_sub - n_err, tp, fp, fn, tn))

        # Suppress continuous rates ONLY when an internal HOLD/Decided/confusion cell is <10 (never on large N>=1000 cohorts solely due to 1..9 unlinked exclusions once all integer counts are MASKED_P7)
        protect_internal_rates = bool(action_has_small or hold_or_dec_small or _cf_small(hold) or _cf_small(dec))
        protect_cont_hold = bool(protect_internal_rates or (band_has_small_hold and n_hold < 100))
        protect_cont_dec = bool(protect_internal_rates or (band_has_small_dec and n_dec < 100))

        if protect_cont_dec:
            dec_cal: Any = "MASKED_P7_CELL_PROTECTION"
        else:
            dec_cal_raw = compute_calibration_full(yt[dec], yp[dec]) if len(np.unique(yt[dec])) == 2 else None
            if dec_cal_raw is not None:
                dec_cal_raw.pop("_auroc_raw", None)
            dec_cal = dec_cal_raw

        brier_hold: Any = "MASKED_P7_CELL_PROTECTION" if protect_cont_hold else brier_hold_raw
        brier_dec: Any = "MASKED_P7_CELL_PROTECTION" if protect_cont_dec else brier_dec_raw

        if protect_internal_rates:
            masked_action = [["MASKED_P7"] * 3 for _ in range(2)]
            err_status = "MASKED_P7_CELL_PROTECTION"
            err_hold = "MASKED_P7_CELL_PROTECTION"
            err_dec = "MASKED_P7_CELL_PROTECTION"
            enrich = "MASKED_P7_CELL_PROTECTION"
        elif err_dec_raw == 0.0:
            err_status = "ZERO_DECIDED_ERROR_UNCOMPUTABLE"
            err_hold = round(err_hold_raw, 4)
            err_dec = 0.0
            enrich = None
        else:
            err_status = "COMPUTED"
            err_hold = round(err_hold_raw, 4)
            err_dec = round(err_dec_raw, 4)
            enrich = round(err_hold_raw / err_dec_raw, 4)

    bt_dec = band_table(
        dec, mat_band_dec, band_has_small_dec,
        suppress_counts=bool(any_action_count_masked or protect_internal_rates or dec_atoms_small),
        suppress_rates=bool(protect_internal_rates or (dec_atoms_small and not any_action_count_masked)),
    )
    bt_hold = band_table(
        hold, mat_band_hold, band_has_small_hold,
        suppress_counts=bool(any_action_count_masked or protect_internal_rates or hold_atoms_small),
        suppress_rates=bool(protect_internal_rates or (hold_atoms_small and not any_action_count_masked)),
    )

    # All-or-nothing trigger count suppression (integer counts only)
    trig_raw = {
        "epistemic_u_epi_gt_tau90": int(flag_epi.sum()),
        "waveform_flatline_ge2_leads": int(raw_flat.sum()),
        "waveform_saturation_gt5pct": int(raw_sat.sum()),
    }
    venn_counts = [
        int(((flag_epi == e) & (raw_flat == f) & (raw_sat == s)).sum())
        for e in (False, True) for f in (False, True) for s in (False, True)
        if (e or f or s)
    ]
    trig_has_small = any(
        0 < c < 10
        for c in (
            list(trig_raw.values())
            + [N_elig - v for v in trig_raw.values()]
            + [n_hold - v for v in trig_raw.values()]
            + venn_counts
        )
    )
    if elig_is_masked or isinstance(n_hold_out, str) or isinstance(n_dec_out, str) or trig_has_small:
        trig_masked: Dict[str, Any] = {k: "MASKED_P7" for k in trig_raw}
    else:
        trig_masked = {k: int(v) for k, v in trig_raw.items()}

    # Abstention rate: when ONLY elig_is_masked=True (all H2c integer counts are MASKED_P7) and n_hold/n_dec >= 10,
    # round to 3 decimals (zero integer denominators exist to invert N_elig); mask if n_hold or n_dec < 10.
    if hold_or_dec_small:
        abst_rate_out: Any = "MASKED_P7"
        abst_target_out: Any = "MASKED_P7"
    else:
        abst_rate_out = round(abst_rate, 3 if elig_is_masked else 4)
        abst_target_out = bool(abst_rate <= 0.25)

    return {
        "pt_hold": PT_HOLD,
        "tau_epi_90_frozen": round(float(tau_epi_90), 6),
        "n_eligible": "MASKED_P7" if elig_is_masked else n_elig_masked,
        "n_hold": n_hold_out,
        "n_decided": n_dec_out,
        "abstention_rate": abst_rate_out,
        "descriptive_operational_target_abst_le_025": abst_target_out,
        "waveform_quality_basis": "raw_500hz_physical_mv_pre_median_pre_clip",
        "trigger_counts_p7_masked": trig_masked,
        "action_matrix_2x3_at_pt010": {
            "rows": ["Alive_1yr", "Dead_1yr"],
            "cols": ["Low_Risk (p<0.10 & !HOLD)", "HOLD", "High_Risk (p>=0.10 & !HOLD)"],
            "counts_p7_masked": masked_action,
        },
        "fixed_band_calibration_decided": bt_dec,
        "fixed_band_calibration_hold": bt_hold,
        "counterfactual_error_status": err_status,
        "counterfactual_err_rate_hold": err_hold,
        "counterfactual_err_rate_decided": err_dec,
        "error_enrichment_ratio_hold_over_decided": enrich,
        "brier_hold": brier_hold,
        "brier_decided": brier_dec,
        "decided_calibration_full": dec_cal,
    }


def evaluate_ptbxl_family1(
    df10: pd.DataFrame,
    Y9: np.ndarray,
    P12_gal: np.ndarray,
    P12_b1: np.ndarray,
    P1_gal: np.ndarray,
    P1_b1: np.ndarray,
    n_boot: int,
    strict_all_reps: bool = True,
) -> Dict[str, Any]:
    """Cohort Family 1 (PTB-XL Fold 10): patient-cluster bootstrap (97.5% Bonferroni + 95% CIs) & H1a->H1b->H1c."""
    N = len(df10)
    for P_chk in (P12_gal, P12_b1, P1_gal, P1_b1):
        for j in range(9):
            gates.verify_predictions_non_degenerate(Y9[:, j].tolist(), P_chk[:, j].tolist())

    pat_groups: Dict[Any, List[int]] = {}
    for idx, pid in enumerate(df10["patient_id"].tolist()):
        pat_groups.setdefault(pid, []).append(idx)
    clusters = [np.asarray(pat_groups[k], dtype=np.int64) for k in sorted(pat_groups.keys())]
    G = len(clusters)

    rng = np.random.default_rng(BOOT_SEED)
    boot_gal_12 = {j: [] for j in range(9)}
    boot_gal_1 = {j: [] for j in range(9)}
    boot_gal_d = {j: [] for j in range(9)}
    boot_b1_d = {j: [] for j in range(9)}
    boot_gal_m9_12, boot_gal_m9_1, boot_b1_m9_12, boot_b1_m9_1 = [], [], [], []

    for _ in range(n_boot):
        draw_c = rng.integers(0, G, size=G)
        ii = np.concatenate([clusters[c] for c in draw_c])
        yb = Y9[ii]
        a12_g_l, a1_g_l, a12_b_l, a1_b_l = [], [], [], []
        for j in range(9):
            yj = yb[:, j]
            a12g = lswap.fast_auroc(yj, P12_gal[ii, j])
            a1g = lswap.fast_auroc(yj, P1_gal[ii, j])
            a12b = lswap.fast_auroc(yj, P12_b1[ii, j])
            a1b = lswap.fast_auroc(yj, P1_b1[ii, j])
            boot_gal_12[j].append(a12g)
            boot_gal_1[j].append(a1g)
            boot_gal_d[j].append(a1g - a12g)
            boot_b1_d[j].append(a1b - a12b)
            a12_g_l.append(a12g); a1_g_l.append(a1g); a12_b_l.append(a12b); a1_b_l.append(a1b)
        # Fixed 9-target estimand (np.mean, NOT np.nanmean — closes P1-08)
        boot_gal_m9_12.append(float(np.mean(a12_g_l)))
        boot_gal_m9_1.append(float(np.mean(a1_g_l)))
        boot_b1_m9_12.append(float(np.mean(a12_b_l)))
        boot_b1_m9_1.append(float(np.mean(a1_b_l)))

    per_target: Dict[str, Any] = {}
    raw_aucs = {"12L_gal": [], "1L_gal": [], "12L_b1": [], "1L_b1": []}
    primary_indices = {0, 5, 7}  # y_afib, y_lvh, y_mi
    for j, name in enumerate(EXPECTED_PATHOLOGY_COLS):
        yt = Y9[:, j]
        c12g = compute_calibration_full(yt, P12_gal[:, j])
        c1g = compute_calibration_full(yt, P1_gal[:, j])
        c12b = compute_calibration_full(yt, P12_b1[:, j])
        c1b = compute_calibration_full(yt, P1_b1[:, j])
        raw_aucs["12L_gal"].append(c12g.pop("_auroc_raw"))
        raw_aucs["1L_gal"].append(c1g.pop("_auroc_raw"))
        raw_aucs["12L_b1"].append(c12b.pop("_auroc_raw"))
        raw_aucs["1L_b1"].append(c1b.pop("_auroc_raw"))

        req_all = bool(strict_all_reps and (j in primary_indices))
        d_gal_raw = raw_aucs["1L_gal"][-1] - raw_aucs["12L_gal"][-1]
        d_b1_raw = raw_aucs["1L_b1"][-1] - raw_aucs["12L_b1"][-1]
        ci_g12 = _ci_quantiles(boot_gal_12[j], n_boot, require_all=req_all)
        ci_g1 = _ci_quantiles(boot_gal_1[j], n_boot, require_all=req_all)
        ci_gd = _ci_quantiles(boot_gal_d[j], n_boot, require_all=req_all)
        ci_bd = _ci_quantiles(boot_b1_d[j], n_boot, require_all=req_all)
        pos_cnt = int(yt.sum())
        per_target[name] = {
            "n": N,
            "pos": lswap.mask_p7_count_with_complement(pos_cnt, N),
            "prevalence": round(pos_cnt / N, 4),
            "lead12_GALENOS_v42": {**c12g, "auroc_ci95": ci_g12["ci95"], "auroc_ci975_bonf": ci_g12["ci975_bonf"], "n_valid_reps": ci_g12["n_valid_reps"]},
            "lead1_GALENOS_v42": {**c1g, "auroc_ci95": ci_g1["ci95"], "auroc_ci975_bonf": ci_g1["ci975_bonf"], "n_valid_reps": ci_g1["n_valid_reps"]},
            "lead12_B1_XResNet1D": c12b,
            "lead1_B1_XResNet1D": c1b,
            "delta_1L_minus_12L_GALENOS_v42": {
                "point": round(d_gal_raw, 4),
                "ci95": ci_gd["ci95"],
                "ci975_bonf": ci_gd["ci975_bonf"],
                "raw_ci975_bonf": ci_gd["raw_ci975_bonf"],
                "n_valid_reps": ci_gd["n_valid_reps"],
            },
            "delta_1L_minus_12L_B1_XResNet1D": {
                "point": round(d_b1_raw, 4),
                "ci95": ci_bd["ci95"],
                "ci975_bonf": ci_bd["ci975_bonf"],
                "raw_ci975_bonf": ci_bd["raw_ci975_bonf"],
                "n_valid_reps": ci_bd["n_valid_reps"],
            },
        }

    # Unrounded hierarchical gate adjudication (Bonferroni 97.5% CIs, alpha=0.025; strict H1c open interval — closes P0-08!)
    mi_g_hi = per_target["y_mi"]["delta_1L_minus_12L_GALENOS_v42"]["raw_ci975_bonf"][1]
    mi_b_hi = per_target["y_mi"]["delta_1L_minus_12L_B1_XResNet1D"]["raw_ci975_bonf"][1]
    h1a_raw = bool(mi_g_hi < -0.03 and mi_b_hi < -0.03)

    lvh_g_hi = per_target["y_lvh"]["delta_1L_minus_12L_GALENOS_v42"]["raw_ci975_bonf"][1]
    lvh_b_hi = per_target["y_lvh"]["delta_1L_minus_12L_B1_XResNet1D"]["raw_ci975_bonf"][1]
    h1b_raw = bool(lvh_g_hi < -0.03 and lvh_b_hi < -0.03)

    af_d_lo, af_d_hi = per_target["y_afib"]["delta_1L_minus_12L_GALENOS_v42"]["raw_ci975_bonf"]
    af_1l_lo = _ci_quantiles(boot_gal_1[0], n_boot, require_all=strict_all_reps)["raw_ci975_bonf"][0]
    h1c_raw = bool(af_d_lo > -0.03 and af_d_hi < 0.03 and af_1l_lo >= 0.90)

    h1a_conf = h1a_raw
    h1b_conf = bool(h1a_conf and h1b_raw)
    h1c_conf = bool(h1b_conf and h1c_raw)

    # Full-precision macro9 averaging before single rounding (closes P2-03)
    m9_g12_ci = _ci_quantiles(boot_gal_m9_12, n_boot, require_all=False)
    m9_g1_ci = _ci_quantiles(boot_gal_m9_1, n_boot, require_all=False)
    m9_b12_ci = _ci_quantiles(boot_b1_m9_12, n_boot, require_all=False)
    m9_b1_ci = _ci_quantiles(boot_b1_m9_1, n_boot, require_all=False)

    macro9 = {
        "lead12_GALENOS_v42": {"macro9_auroc": round(float(np.mean(raw_aucs["12L_gal"])), 4), "ci95": m9_g12_ci["ci95"], "ci975_bonf": m9_g12_ci["ci975_bonf"], "n_valid_reps": m9_g12_ci["n_valid_reps"]},
        "lead1_GALENOS_v42": {"macro9_auroc": round(float(np.mean(raw_aucs["1L_gal"])), 4), "ci95": m9_g1_ci["ci95"], "ci975_bonf": m9_g1_ci["ci975_bonf"], "n_valid_reps": m9_g1_ci["n_valid_reps"]},
        "lead12_B1_XResNet1D": {"macro9_auroc": round(float(np.mean(raw_aucs["12L_b1"])), 4), "ci95": m9_b12_ci["ci95"], "n_valid_reps": m9_b12_ci["n_valid_reps"]},
        "lead1_B1_XResNet1D": {"macro9_auroc": round(float(np.mean(raw_aucs["1L_b1"])), 4), "ci95": m9_b1_ci["ci95"], "n_valid_reps": m9_b1_ci["n_valid_reps"]},
    }

    return {
        "n_records": N,
        "n_unique_patients": G,
        "bootstrap_reps": n_boot,
        "alpha_family": 0.025,
        "macro9_summary": macro9,
        "per_target": per_target,
        "hierarchical_gates": {
            "H1a_MI_attenuation_upper975_lt_neg003_both_arch": {
                "raw_pass": h1a_raw, "confirmed": h1a_conf,
                "verdict": "CONFIRMED" if h1a_conf else "FAIL",
                "raw_bounds": {"gal_upper975": mi_g_hi, "b1_upper975": mi_b_hi},
            },
            "H1b_LVH_attenuation_upper975_lt_neg003_both_arch": {
                "raw_pass": h1b_raw, "confirmed": h1b_conf,
                "verdict": "CONFIRMED" if h1b_conf else ("NOT_CONFIRMED_UPSTREAM_FAILED" if h1b_raw else "FAIL"),
                "raw_bounds": {"gal_upper975": lvh_g_hi, "b1_upper975": lvh_b_hi},
            },
            "H1c_AFIB_strict_open_pm003_and_1L_ge_090_GALENOS": {
                "raw_pass": h1c_raw, "confirmed": h1c_conf,
                "verdict": "CONFIRMED" if h1c_conf else ("NOT_CONFIRMED_UPSTREAM_FAILED" if h1c_raw else "FAIL"),
                "raw_bounds": {"delta_lower975": af_d_lo, "delta_upper975": af_d_hi, "afib_1L_lower975": af_1l_lo},
            },
            "all_family1_confirmed": bool(h1a_conf and h1b_conf and h1c_conf),
        },
    }


def evaluate_sealed_b_family2(
    df_ev: pd.DataFrame,
    raw_flat_ev: np.ndarray,
    raw_sat_ev: np.ndarray,
    Y_ev: np.ndarray,
    M_ev: np.ndarray,
    P12_gal: np.ndarray,
    P12_b1: np.ndarray,
    P1_gal: np.ndarray,
    P1_b1: np.ndarray,
    p_d1: np.ndarray,
    p_d0: np.ndarray,
    p_d1b: np.ndarray,
    p_d3: np.ndarray,
    u_epi: np.ndarray,
    tau_epi_90: float,
    age_ev: np.ndarray,
    n_boot: int,
) -> Dict[str, Any]:
    """Cohort Family 2 (ECG_SEALED_B): H2a + H2b + H2c + H2d with global cross-table P7 suppression."""
    N = len(df_ev)
    m9 = M_ev[:, 9] > 0.5
    for P_chk in (P12_gal, P12_b1, P1_gal, P1_b1):
        for j in range(10):
            mj = M_ev[:, j] > 0.5
            gates.verify_predictions_non_degenerate(Y_ev[mj, j].tolist(), P_chk[mj, j].tolist())
    for p_chk in (p_d1, p_d0, p_d1b, P12_gal[:, 9], p_d3):
        gates.verify_predictions_non_degenerate(Y_ev[m9, 9].tolist(), p_chk[m9].tolist())

    y9 = Y_ev[m9, 9]
    n_mort = int(m9.sum())
    n_mort_pos = int(y9.sum())
    mort_n_masked = lswap.mask_p7_count_with_complement(n_mort, N)
    mort_pos_masked = lswap.mask_p7_count_with_complement(n_mort_pos, n_mort)
    mort_elig_or_pos_masked = isinstance(mort_n_masked, str) or isinstance(mort_pos_masked, str)

    p_d1_m, p_d0_m, p_d1b_m, p_d2_m, p_d3_m = p_d1[m9], p_d0[m9], p_d1b[m9], P12_gal[m9, 9], p_d3[m9]
    mort_models = {}
    for mk, pv in [
        ("D1_AgeSex_Spline_PRIMARY", p_d1_m),
        ("D0_AgeSex_Linear_secondary", p_d0_m),
        ("D1b_AgeSex_LGBM_secondary", p_d1b_m),
        ("D2_RawECG_Only", p_d2_m),
        ("D3_RawECG_Plus_AgeSex", p_d3_m),
    ]:
        cm = compute_calibration_full(y9, pv)
        cm.pop("_auroc_raw", None)
        mort_models[mk] = cm

    rng = np.random.default_rng(BOOT_SEED)
    b_d1_auc, b_d2_auc, b_d3_auc = [], [], []
    b_d3_m_d1_auc, b_d3_m_d1_brier = [], []
    b_dnb = {pt: [] for pt in DCA_GRID}
    b_12_g = {j: [] for j in range(10)}
    b_1_g = {j: [] for j in range(10)}
    b_d_g = {j: [] for j in range(10)}
    b_d_b1 = {j: [] for j in range(10)}

    for _ in range(n_boot):
        ii = rng.integers(0, N, size=N)
        ii9 = ii[M_ev[ii, 9] > 0.5]
        y9b = Y_ev[ii9, 9]
        p1b, p2b, p3b = p_d1[ii9], P12_gal[ii9, 9], p_d3[ii9]
        a1, a2, a3 = lswap.fast_auroc(y9b, p1b), lswap.fast_auroc(y9b, p2b), lswap.fast_auroc(y9b, p3b)
        br1 = float(np.mean((p1b - y9b) ** 2))
        br3 = float(np.mean((p3b - y9b) ** 2))
        b_d1_auc.append(a1); b_d2_auc.append(a2); b_d3_auc.append(a3)
        b_d3_m_d1_auc.append(a3 - a1); b_d3_m_d1_brier.append(br3 - br1)
        for pt in DCA_GRID:
            b_dnb[pt].append(_net_benefit(y9b, p3b, pt) - _net_benefit(y9b, p1b, pt))
        for j in range(10):
            iij = ii9 if j == 9 else ii
            yj = Y_ev[iij, j]
            a12g, a1g = lswap.fast_auroc(yj, P12_gal[iij, j]), lswap.fast_auroc(yj, P1_gal[iij, j])
            a12b, a1b = lswap.fast_auroc(yj, P12_b1[iij, j]), lswap.fast_auroc(yj, P1_b1[iij, j])
            b_12_g[j].append(a12g); b_1_g[j].append(a1g); b_d_g[j].append(a1g - a12g); b_d_b1[j].append(a1b - a12b)

    ci_d1 = _ci_quantiles(b_d1_auc, n_boot, require_all=True)
    ci_d2 = _ci_quantiles(b_d2_auc, n_boot, require_all=True)
    ci_d3 = _ci_quantiles(b_d3_auc, n_boot, require_all=True)
    ci_d_auc = _ci_quantiles(b_d3_m_d1_auc, n_boot, require_all=True)
    ci_d_br = _ci_quantiles(b_d3_m_d1_brier, n_boot, require_all=True)

    mort_models["D1_AgeSex_Spline_PRIMARY"]["auroc_ci95"] = ci_d1["ci95"]
    mort_models["D1_AgeSex_Spline_PRIMARY"]["auroc_ci975_bonf"] = ci_d1["ci975_bonf"]
    mort_models["D2_RawECG_Only"]["auroc_ci95"] = ci_d2["ci95"]
    mort_models["D2_RawECG_Only"]["auroc_ci975_bonf"] = ci_d2["ci975_bonf"]
    mort_models["D2_RawECG_Only"]["raw_ci975_bonf"] = ci_d2["raw_ci975_bonf"]
    mort_models["D3_RawECG_Plus_AgeSex"]["auroc_ci95"] = ci_d3["ci95"]
    mort_models["D3_RawECG_Plus_AgeSex"]["auroc_ci975_bonf"] = ci_d3["ci975_bonf"]

    c1_d3_d1_auc = bool(ci_d_auc["raw_ci975_bonf"][0] > 0.015)
    c2_d3_d1_brier = bool(ci_d_br["raw_ci975_bonf"][1] < 0.0)
    c3_d2_ge_080 = bool(ci_d2["raw_ci975_bonf"][0] >= 0.80)
    h2a_pass = bool(c1_d3_d1_auc and c2_d3_d1_brier and c3_d2_ge_080)

    h2a_block = {
        "delta_auroc_D3_minus_D1": {
            "point": round(float(lswap.fast_auroc(y9, p_d3_m) - lswap.fast_auroc(y9, p_d1_m)), 4),
            "ci95": ci_d_auc["ci95"], "ci975_bonf": ci_d_auc["ci975_bonf"], "raw_ci975_bonf": ci_d_auc["raw_ci975_bonf"],
        },
        "delta_brier_D3_minus_D1": {
            "point": round(float(brier_score_loss(y9, p_d3_m) - brier_score_loss(y9, p_d1_m)), 4),
            "ci95": ci_d_br["ci95"], "ci975_bonf": ci_d_br["ci975_bonf"], "raw_ci975_bonf": ci_d_br["raw_ci975_bonf"],
        },
        "sub_conditions": {
            "C1_delta_auroc_D3_minus_D1_lower975_gt_0015": c1_d3_d1_auc,
            "C2_delta_brier_D3_minus_D1_upper975_lt_0": c2_d3_d1_brier,
            "C3_D2_RawECG_Only_lower975_ge_080": c3_d2_ge_080,
        },
        "confirmed": h2a_pass,
        "verdict": "CONFIRMED" if h2a_pass else "FAIL",
    }

    # H2b: Patient-level DCA — when mort_1yr_n or pos is masked, suppress nb_treat_all to prevent boundary inversion (closes P0-03!)
    prev9 = float(y9.mean())
    dca_rows = []
    for pt in DCA_GRID:
        nb_all = float(prev9 - (1.0 - prev9) * (pt / (1.0 - pt)))
        nb_d1 = _net_benefit(y9, p_d1_m, pt)
        nb_d2 = _net_benefit(y9, p_d2_m, pt)
        nb_d3 = _net_benefit(y9, p_d3_m, pt)
        dca_rows.append({
            "threshold_pt": pt,
            "nb_treat_none": 0.0,
            "nb_treat_all": "MASKED_P7_COMPLEMENT" if mort_elig_or_pos_masked else round(nb_all, 5),
            "nb_D1_AgeSex_Spline": round(nb_d1, 4),
            "nb_D2_RawECG_Only": round(nb_d2, 4),
            "nb_D3_RawECG_Plus_AgeSex": round(nb_d3, 4),
            "delta_nb_D3_minus_D1": round(nb_d3 - nb_d1, 4),
            "delta_nb_ci95": [round(float(np.quantile(b_dnb[pt], 0.025)), 4), round(float(np.quantile(b_dnb[pt], 0.975)), 4)],
            "delta_nb_ci975_bonf": [round(float(np.quantile(b_dnb[pt], 0.0125)), 4), round(float(np.quantile(b_dnb[pt], 0.9875)), 4)],
            "beats_D1_and_treat_all_and_none": bool((nb_d3 > nb_d1) and (nb_d3 > nb_all) and (nb_d3 > 0.0)),
            "n_boot_valid": len(b_dnb[pt]),
        })

    # H2c: Pre-locked HOLD using raw 500 Hz physical-mV flatline/saturation flags
    h2c_block = evaluate_hold_h2c(y9, p_d3_m, u_epi[m9], tau_epi_90, raw_flat_ev[m9], raw_sat_ev[m9], n_total_cohort=N)

    # H2d: All 10 targets (full-precision macro9 averaging, closes P2-03)
    per_target_10: Dict[str, Any] = {}
    m9_raw = {"12L_gal": [], "1L_gal": [], "12L_b1": [], "1L_b1": []}
    for j, name in enumerate(v40.ALL_TARGETS):
        mj = M_ev[:, j] > 0.5
        yt = Y_ev[mj, j]
        nt = int(mj.sum())
        npos = int(yt.sum())
        c12g = compute_calibration_full(yt, P12_gal[mj, j])
        c1g = compute_calibration_full(yt, P1_gal[mj, j])
        c12b = compute_calibration_full(yt, P12_b1[mj, j])
        c1b = compute_calibration_full(yt, P1_b1[mj, j])
        a12g, a1g, a12b, a1b = c12g.pop("_auroc_raw"), c1g.pop("_auroc_raw"), c12b.pop("_auroc_raw"), c1b.pop("_auroc_raw")
        if j < 9:
            m9_raw["12L_gal"].append(a12g); m9_raw["1L_gal"].append(a1g); m9_raw["12L_b1"].append(a12b); m9_raw["1L_b1"].append(a1b)
        per_target_10[name] = {
            "n": lswap.mask_p7_count_with_complement(nt, N),
            "pos": lswap.mask_p7_count_with_complement(npos, nt),
            "lead12_GALENOS_v42": {**c12g, "auroc_ci95": _ci_quantiles(b_12_g[j], n_boot, require_all=True)["ci95"]},
            "lead1_GALENOS_v42": {**c1g, "auroc_ci95": _ci_quantiles(b_1_g[j], n_boot, require_all=True)["ci95"]},
            "lead12_B1_XResNet1D": c12b,
            "lead1_B1_XResNet1D": c1b,
            "delta_1L_minus_12L_GALENOS_v42": {"point": round(a1g - a12g, 4), "ci95": _ci_quantiles(b_d_g[j], n_boot, require_all=True)["ci95"], "ci975_bonf": _ci_quantiles(b_d_g[j], n_boot, require_all=True)["ci975_bonf"]},
            "delta_1L_minus_12L_B1_XResNet1D": {"point": round(a1b - a12b, 4), "ci95": _ci_quantiles(b_d_b1[j], n_boot, require_all=True)["ci95"], "ci975_bonf": _ci_quantiles(b_d_b1[j], n_boot, require_all=True)["ci975_bonf"]},
        }

    # H2d: Sex & Age subgroup fairness — all-or-nothing integer-count suppression (blocks any <10 sibling/exclusion reconstruction)
    # while emitting continuous model discrimination/calibration metrics for large subgroups (n >= 50, pos >= 20, neg >= 20 when count-masked)
    def build_subgroup_partition(groups: Dict[str, np.ndarray]) -> Dict[str, Any]:
        ns_map = {k: int(v.sum()) for k, v in groups.items()}
        n_part_masked = any(0 < c < 10 for c in ns_map.values())

        ns9_map = {k: int((v & m9).sum()) for k, v in groups.items()}
        excl_map = {k: ns_map[k] - ns9_map[k] for k in groups}
        pos9_map = {k: int(Y_ev[v & m9, 9].sum()) for k, v in groups.items()}
        neg9_map = {k: ns9_map[k] - pos9_map[k] for k, v in groups.items()}
        mort_count_masked = bool(
            n_part_masked
            or mort_elig_or_pos_masked
            or any(0 < c < 10 for c in ns9_map.values())
            or any(0 < c < 10 for c in excl_map.values())
            or any(0 < c < 10 for c in pos9_map.values())
            or any(0 < c < 10 for c in neg9_map.values())
        )

        mi_pos_map = {k: int(Y_ev[v, 7].sum()) for k, v in groups.items()}
        mi_neg_map = {k: ns_map[k] - mi_pos_map[k] for k, v in groups.items()}
        mi_count_masked = bool(
            n_part_masked
            or isinstance(per_target_10["y_mi"]["pos"], str)
            or any(0 < c < 10 for c in mi_pos_map.values())
            or any(0 < c < 10 for c in mi_neg_map.values())
        )

        af_pos_map = {k: int(Y_ev[v, 0].sum()) for k, v in groups.items()}
        af_neg_map = {k: ns_map[k] - af_pos_map[k] for k, v in groups.items()}
        af_count_masked = bool(
            n_part_masked
            or isinstance(per_target_10["y_afib"]["pos"], str)
            or any(0 < c < 10 for c in af_pos_map.values())
            or any(0 < c < 10 for c in af_neg_map.values())
        )

        out_part: Dict[str, Any] = {}
        for k, mask_sub in groups.items():
            ns = ns_map[k]
            if ns < 10:
                out_part[k] = {"n": "MASKED_P7", "status": "MASKED_P7"}
                continue
            ms9 = mask_sub & m9
            ns9 = ns9_map[k]
            pos9 = pos9_map[k]
            out_s: Dict[str, Any] = {
                "n": "MASKED_P7" if n_part_masked else ns,
                "mort_1yr_n": "MASKED_P7" if mort_count_masked else ns9,
                "mort_1yr_pos": "MASKED_P7" if mort_count_masked else pos9,
            }
            # Require wide margin (>=50 total, >=20 pos/neg) when counts are masked so no <10 boundary oracle exists
            min_n_m = 50 if mort_count_masked else 10
            min_ev_m = 20 if mort_count_masked else 10
            if ns9 >= min_n_m and pos9 >= min_ev_m and (ns9 - pos9) >= min_ev_m:
                for sk, sv in [("D1_AgeSex_Spline", p_d1[ms9]), ("D2_RawECG_Only", P12_gal[ms9, 9]), ("D3_RawECG_Plus_AgeSex", p_d3[ms9])]:
                    cm = compute_calibration_full(Y_ev[ms9, 9], sv)
                    cm.pop("_auroc_raw", None)
                    out_s[sk] = cm
            else:
                out_s["mort_status"] = "MASKED_P7"

            for tname, tidx, pmap, count_masked in (
                ("y_mi", 7, mi_pos_map, mi_count_masked),
                ("y_afib", 0, af_pos_map, af_count_masked),
            ):
                pt_pos = pmap[k]
                min_n_t = 50 if count_masked else 10
                min_ev_t = 20 if count_masked else 10
                pos_out: Any = "MASKED_P7" if count_masked else pt_pos
                if ns >= min_n_t and pt_pos >= min_ev_t and (ns - pt_pos) >= min_ev_t:
                    cm = compute_calibration_full(Y_ev[mask_sub, tidx], P12_gal[mask_sub, tidx])
                    cm.pop("_auroc_raw", None)
                    out_s[f"lead12_{tname}"] = {"pos": pos_out, **cm}
                else:
                    out_s[f"lead12_{tname}"] = {"pos": pos_out, "status": "MASKED_P7"}
            out_part[k] = out_s
        return out_part

    g_str = df_ev["gender"].astype(str).str.upper().values
    sex_groups: Dict[str, np.ndarray] = {"Female": g_str == "F", "Male": g_str == "M"}
    other_sex = ~(sex_groups["Female"] | sex_groups["Male"])
    if int(other_sex.sum()) > 0:
        sex_groups["Other_Unknown"] = other_sex

    age_groups = {
        "Age_lt55": age_ev < 55.0,
        "Age_55_to_72": (age_ev >= 55.0) & (age_ev < 73.0),
        "Age_ge73": age_ev >= 73.0,
    }

    return {
        "n_records": N,
        "n_unique_subjects": N,
        "mort_1yr_n": mort_n_masked,
        "mort_1yr_pos": mort_pos_masked,
        "mort_1yr_prevalence": "MASKED_P7_COMPLEMENT" if mort_elig_or_pos_masked else round(prev9, 4),
        "bootstrap_reps": n_boot,
        "alpha_family": 0.025,
        "mortality_comparators": mort_models,
        "H2a_primary_confirmatory": h2a_block,
        "H2b_dca_patient_level": dca_rows,
        "H2c_selective_hold": h2c_block,
        "H2d_all10_targets_and_12L_to_1L": per_target_10,
        "H2d_subgroup_fairness": {
            "sex": build_subgroup_partition(sex_groups),
            "age": build_subgroup_partition(age_groups),
        },
        "macro9_12L_GALENOS_v42": round(float(np.mean(m9_raw["12L_gal"])), 4),
        "macro9_1L_GALENOS_v42": round(float(np.mean(m9_raw["1L_gal"])), 4),
        "macro9_12L_B1_XResNet1D": round(float(np.mean(m9_raw["12L_b1"])), 4),
        "macro9_1L_B1_XResNet1D": round(float(np.mean(m9_raw["1L_b1"])), 4),
    }


def run_m1_m5_counterfactuals() -> Dict[str, str]:
    cf_audit = {}
    for cname, fn in [
        ("M1_object_id_blocked", lambda: gates.validate_strict_id({"id": 1}, "subject_id")),
        ("M1_split_overlap_blocked", lambda: gates.verify_split_isolation(["e1", "e2"], ["e2", "e3"], "ecg")),
        ("M3_oracle_copy_blocked", lambda: gates.verify_predictions_non_degenerate([0, 1, 0, 1], [0, 1, 0, 1])),
        ("M3_zero_collapse_blocked", lambda: gates.verify_predictions_non_degenerate([0, 1, 0, 1], [0.0, 0.0, 0.0, 0.0])),
        ("M3_constant_collapse_blocked", lambda: gates.verify_predictions_non_degenerate([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])),
        ("M3_nan_blocked", lambda: gates.verify_predictions_non_degenerate([0, 1, 0, 1], [0.2, float("nan"), 0.8, 0.1])),
        ("M4_receipt_tamper_blocked", lambda: (_ for _ in ()).throw(gates.GateViolation("tamper")) if not gates.verify_receipt_hash({"a": 1}, "0" * 64) else None),
        ("M5_impossible_denom_blocked", lambda: gates.verify_denominator_honesty(100, 50)),
    ]:
        try:
            fn()
            cf_audit[cname] = "FAIL_NOT_BLOCKED"
        except gates.GateViolation:
            cf_audit[cname] = "BLOCK_CONFIRMED"
    integ.require_true(all(v == "BLOCK_CONFIRMED" for v in cf_audit.values()), f"M4 BLOCK: counterfactual failed {cf_audit}")
    return cf_audit


def _fsync_dir_posix(dir_path: pathlib.Path) -> None:
    if platform.system().lower() != "windows":
        dfd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)


def atomic_write_receipt(out_json: pathlib.Path, payload: Dict[str, Any], cf_audit: Dict[str, str]) -> Tuple[str, str]:
    """Bind FULL receipt body (result + counterfactuals), fsync tmp, hash exact bytes, and atomically replace (closes P1-10, P1-06)."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    body = {"result": payload, "counterfactual_audit_m1_m5": cf_audit}
    output_hash = gates.compute_receipt_hash(body)
    result_hash = gates.compute_receipt_hash(payload)
    receipt = {**body, "result_sha256": result_hash, "output_hash": output_hash}
    integ.require_true(gates.verify_receipt_hash(body, output_hash), "M4 BLOCK: receipt body hash failed")

    tmp_p = out_json.with_suffix(out_json.suffix + ".tmp")
    raw = gates.canonical_json_bytes(receipt)
    with open(tmp_p, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    file_sha = integ.sha256_file(tmp_p)
    integ.require_true(file_sha == hashlib.sha256(raw).hexdigest(), "M4 BLOCK: synchronized tmp file digest mismatch")
    os.replace(tmp_p, out_json)
    _fsync_dir_posix(out_json.parent)
    return output_hash, file_sha


def write_stage_a_frozen_manifest(frozen_dir: pathlib.Path) -> Tuple[pathlib.Path, str, Dict[str, str]]:
    manifest_p = frozen_dir / "SHA256SUMS_STAGE_A_FROZEN.txt"
    files = sorted(p for p in frozen_dir.iterdir() if p.is_file() and p.name != manifest_p.name)
    lines, hashes = [], {}
    for p in files:
        h = integ.sha256_file(p)
        hashes[p.name] = h
        lines.append(f"{h}  {p.name}")
    manifest_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_p, integ.sha256_file(manifest_p), hashes


def verify_stage_a_frozen_manifest(frozen_dir: pathlib.Path, expected_manifest_sha256: Optional[str], require_expected: bool) -> Dict[str, str]:
    manifest_p = frozen_dir / "SHA256SUMS_STAGE_A_FROZEN.txt"
    actual_m = integ.sha256_file(manifest_p)
    if require_expected:
        integ.require_true(
            bool(expected_manifest_sha256) and len(str(expected_manifest_sha256).strip()) == 64,
            "M4 BLOCK: --expected-stage-a-manifest-sha256 (64-hex) is mandatory",
        )
    if expected_manifest_sha256 is not None:
        integ.require_true(
            len(expected_manifest_sha256.strip()) == 64 and actual_m == expected_manifest_sha256.strip().lower(),
            f"M4 BLOCK: Stage A manifest SHA mismatch actual={actual_m} expected={expected_manifest_sha256}",
        )
    required_files = [f"{nm}.pt" for nm in ALL_NEURAL_NAMES] + [
        "wavebio_lgb.txt",
        "wavebio_cb.cbm",
        "d1b_agesex_lgb.txt",
        "calibration_and_meta.json",
    ]
    manifest_map: Dict[str, str] = {}
    for line in manifest_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        integ.require_true(len(parts) == 2, f"M4 BLOCK: malformed manifest line {line!r}")
        manifest_map[parts[1].strip()] = parts[0].strip().lower()

    verified = {"SHA256SUMS_STAGE_A_FROZEN.txt": actual_m}
    req_set = set(required_files)
    # Reject any unexpected/extra files in manifest or frozen_dir (closes Fable P0-1)
    integ.require_true(set(manifest_map.keys()) == req_set, f"M4 BLOCK: manifest file set mismatch extra={set(manifest_map.keys())-req_set} missing={req_set-set(manifest_map.keys())}")
    actual_dir_files = {p.name for p in frozen_dir.iterdir() if p.is_file() and p.name != manifest_p.name}
    integ.require_true(actual_dir_files == req_set, f"M4 BLOCK: frozen_dir contains unauthorized files: {actual_dir_files - req_set}")
    for fname in required_files:
        act = integ.sha256_file(frozen_dir / fname)
        integ.require_true(act == manifest_map[fname], f"M4 BLOCK: tamper mismatch on {fname}: {act} != {manifest_map[fname]}")
        verified[fname] = act
    return verified


def run_frozen_inference_on_cohort(
    frozen_dir: pathlib.Path,
    meta: Dict[str, Any],
    X: np.ndarray,
    age_raw: Optional[np.ndarray] = None,
    sex_f: Optional[np.ndarray] = None,
    compute_mortality_stack: bool = True,
) -> Dict[str, Any]:
    L12_b1 = infer_frozen_neural("12L_B1_XResNet1D", frozen_dir / "12L_B1_XResNet1D.pt", X)
    L12_gal_list = [infer_frozen_neural(nm, frozen_dir / f"{nm}.pt", X) for nm in NEURAL_12L_GAL_NAMES]

    X1 = X[:, 0:1, :]
    L1_b1 = infer_frozen_neural("1L_B1_XResNet1D", frozen_dir / "1L_B1_XResNet1D.pt", X1)
    L1_gal_list = [infer_frozen_neural(nm, frozen_dir / f"{nm}.pt", X1) for nm in NEURAL_1L_GAL_NAMES]

    P12_b1 = apply_stack_multi_params([L12_b1], meta["stack_12L_B1"])
    P12_gal = apply_stack_multi_params(L12_gal_list, meta["stack_12L_GALENOS_9diag_plus_raw"])
    P1_b1 = apply_stack_multi_params([L1_b1], meta["stack_1L_B1"])
    P1_gal = apply_stack_multi_params(L1_gal_list, meta["stack_1L_GALENOS"])

    mort_logits_6 = np.column_stack([L[:, 9] for L in L12_gal_list])
    u_epi = np.std(mort_logits_6, axis=1, ddof=0).astype(np.float64)
    out: Dict[str, Any] = {"P12_b1": P12_b1, "P12_gal": P12_gal, "P1_b1": P1_b1, "P1_gal": P1_gal, "u_epi": u_epi}

    if compute_mortality_stack:
        F_wb = v42.extract_pure_waveform_biomarkers(X)
        bst_lgb = lgb.Booster(model_file=str(frozen_dir / "wavebio_lgb.txt"))
        p_lgb = np.clip(bst_lgb.predict(F_wb), 1e-6, 1.0 - 1e-6)
        lb_lgb = np.log(p_lgb / (1.0 - p_lgb)).astype(np.float64)

        cb = CatBoostClassifier()
        cb.load_model(str(frozen_dir / "wavebio_cb.cbm"))
        p_cb = np.clip(cb.predict_proba(F_wb)[:, 1], 1e-6, 1.0 - 1e-6)
        lb_cb = np.log(p_cb / (1.0 - p_cb)).astype(np.float64)

        p_mort_8 = apply_stack_1d_params([L[:, 9] for L in L12_gal_list] + [lb_lgb, lb_cb], meta["stack_12L_GALENOS_mort8"])
        P12_gal[:, 9] = p_mort_8

        if age_raw is not None and sex_f is not None:
            age_med = float(meta["d1_agesex_spline"]["age_median"])
            age_clean = np.where(np.isfinite(age_raw), age_raw, age_med).astype(np.float64)
            X_d1 = lswap.build_d1_agesex_spline_matrix(age_clean, sex_f, meta["d1_agesex_spline"]["knots"])
            p_d1 = apply_linear_logistic(X_d1, meta["d1_agesex_spline"]["coef"], meta["d1_agesex_spline"]["intercept"])

            d0_m = meta["d0_agesex_linear"]
            X_d0 = np.column_stack([(age_clean - d0_m["age_mean"]) / d0_m["age_std"], sex_f])
            p_d0 = apply_linear_logistic(X_d0, d0_m["coef"], d0_m["intercept"])

            bst_d1b = lgb.Booster(model_file=str(frozen_dir / "d1b_agesex_lgb.txt"))
            p_d1b = np.clip(bst_d1b.predict(np.column_stack([age_clean, sex_f])), 1e-6, 1.0 - 1e-6)

            lg_d2 = np.log(np.clip(p_mort_8, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_mort_8, 1e-6, 1.0 - 1e-6)))
            X_d3 = np.column_stack([lg_d2, X_d1])
            p_d3 = apply_linear_logistic(X_d3, meta["d3_rawecg_plus_agesex"]["coef"], meta["d3_rawecg_plus_agesex"]["intercept"])
            out.update({"p_d1": p_d1, "p_d0": p_d0, "p_d1b": p_d1b, "p_d3": p_d3, "age_clean": age_clean})
    return out


# ---------------------------------------------------------------------------
# STAGE A: Strict DEV-only Training & Unseen DEV_VAL Calibration Freeze
# ---------------------------------------------------------------------------
def run_stage_a(args: argparse.Namespace) -> int:
    _set_standby_timeout(0)
    try:
        t_start = time.time()
        # Validate DEV CSV completely BEFORE waveform decoding (closes P0-06!)
        df_dev, dev_sha = load_validated_mimic_csv(args.dev_csv)
        integ.require_true(len(df_dev) == 60000, f"M1 BLOCK: expected exact 60,000 ECG_DEV subjects, got {len(df_dev)}")
        integ.require_true(set(df_dev["split"].unique()) == {"DEV_TRAIN", "DEV_VAL"}, "M1 BLOCK: Stage A requires DEV_TRAIN + DEV_VAL ONLY")
        Y_dev, M_dev = extract_mimic_targets(df_dev)
        tr_m = (df_dev["split"] == "DEV_TRAIN").values
        va_m = (df_dev["split"] == "DEV_VAL").values
        integ.require_true(int(tr_m.sum()) == 48000 and int(va_m.sum()) == 12000, f"M1 BLOCK: expected 48,000/12,000, got {int(tr_m.sum())}/{int(va_m.sum())}")
        gates.verify_split_isolation(df_dev.loc[tr_m, "subject_hmac"].astype(str).tolist(), df_dev.loc[va_m, "subject_hmac"].astype(str).tolist(), "stage_a_tr_va_subjs")
        gates.verify_split_isolation(df_dev.loc[tr_m, "rel_path"].astype(str).tolist(), df_dev.loc[va_m, "rel_path"].astype(str).tolist(), "stage_a_tr_va_paths")

        dev_npy_p = args.work_dir / "ecg_dev_100hz_f16.npy"
        X_dev, _raw_flat_dev, _raw_sat_dev, dec_dev = decode_mimic_ecg_tars(
            df_dev, dev_sha, args.work_dir / "tars_dev", dev_npy_p, allow_npy_reuse=True, cohort_label="ECG_DEV_60K", unlink_tars_after_decode=True
        )
        dev_npy_sha = integ.sha256_file(dev_npy_p)

        df_tr = df_dev[tr_m].reset_index(drop=True)
        X_tr, Y_tr, M_tr = X_dev[tr_m], Y_dev[tr_m], M_dev[tr_m]
        df_va = df_dev[va_m].reset_index(drop=True)
        X_va, Y_va, M_va = X_dev[va_m], Y_dev[va_m], M_dev[va_m]

        es_m = np.array([int(str(h)[:16], 16) % 8 == 0 for h in df_tr["subject_hmac"]], dtype=bool)
        fit_m = ~es_m
        integ.require_true(int(fit_m.sum()) > 1000 and int(es_m.sum()) > 1000, "M1 BLOCK: degenerate DEV_FIT/DEV_ES split")
        gates.verify_split_isolation(df_tr.loc[fit_m, "subject_hmac"].astype(str).tolist(), df_tr.loc[es_m, "subject_hmac"].astype(str).tolist(), "stage_a_fit_es_subjs")
        gates.verify_split_isolation(df_tr.loc[fit_m, "rel_path"].astype(str).tolist(), df_tr.loc[es_m, "rel_path"].astype(str).tolist(), "stage_a_fit_es_paths")

        X_fit, Y_fit, M_fit = X_tr[fit_m], Y_tr[fit_m], M_tr[fit_m]
        X_es, Y_es, M_es = X_tr[es_m], Y_tr[es_m], M_tr[es_m]
        print(f"[Stage A v3.5] DEV_FIT={len(X_fit)} DEV_ES={len(X_es)} UNSEEN_DEV_VAL={len(X_va)} GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

        frozen_dir = args.frozen_dir
        frozen_dir.mkdir(parents=True, exist_ok=True)

        w_eq = [1.0] * 10
        w_v41 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.5, 1.0, 2.5]
        w_mort = [0.25, 0.25, 0.25, 0.25, 0.30, 0.25, 0.25, 0.25, 0.25, 5.0]

        specs_12l = [
            ("12L_B1_XResNet1D", 10, 10, "none", w_eq, False, "v40", 1.5e-3, 1e-2, SEED + 1),
            ("12L_MultiScaleSE", 12, 0, "v40_full", w_eq, False, "v40", 1.5e-3, 1e-2, SEED + 2),
            ("12L_ConvNeXt1DSE", 12, 0, "v40_full", w_eq, False, "v40", 1.5e-3, 1e-2, SEED + 3),
            ("12L_BiGRUAtt", 14, 3, "v41_gentle", w_v41, False, "v41", 1.3e-3, 1e-2, SEED + 21),
            ("12L_InceptionSE", 14, 3, "v41_gentle", w_v41, False, "v41", 1.3e-3, 1e-2, SEED + 22),
            ("12L_MortBiGRU_Spec", 14, 4, "voltage_preserving", w_mort, True, "mort", 1.2e-3, 2.5e-2, SEED + 51),
            ("12L_MortSpectro2D_Spec", 14, 4, "voltage_preserving", w_mort, True, "mort", 1.0e-3, 2.5e-2, SEED + 52),
        ]
        specs_1l = [
            ("1L_B1_XResNet1D", 10, 10, "none", w_eq, False, "v40", 1.5e-3, 1e-2, SEED + 11),
            ("1L_MultiScaleSE", 12, 0, "v40_full", w_eq, False, "v40", 1.5e-3, 1e-2, SEED + 12),
            ("1L_BiGRUAtt", 14, 3, "v41_gentle", w_v41, False, "v41", 1.3e-3, 1e-2, SEED + 31),
            ("1L_InceptionSE", 14, 3, "v41_gentle", w_v41, False, "v41", 1.3e-3, 1e-2, SEED + 32),
        ]

        dev_es_scores: Dict[str, float] = {}
        for nm, ep, ct, am, tw, ema, sm, lr, wd, sd in specs_12l:
            dev_es_scores[nm] = round(train_and_save_neural(nm, X_fit, Y_fit, M_fit, X_es, Y_es, M_es, ep, ct, am, tw, ema, sm, lr, wd, sd, frozen_dir / f"{nm}.pt"), 4)

        X1_fit, X1_es = X_fit[:, 0:1, :], X_es[:, 0:1, :]
        for nm, ep, ct, am, tw, ema, sm, lr, wd, sd in specs_1l:
            dev_es_scores[nm] = round(train_and_save_neural(nm, X1_fit, Y_fit, M_fit, X1_es, Y_es, M_es, ep, ct, am, tw, ema, sm, lr, wd, sd, frozen_dir / f"{nm}.pt"), 4)

        # Pure-Waveform GBDTs strictly on DEV_FIT + DEV_ES (defer F_va until AFTER fitting — closes P1-04!)
        print("[Stage A v3.5] Training WaveBio GBDTs strictly on DEV_FIT/DEV_ES...", flush=True)
        F_fit = v42.extract_pure_waveform_biomarkers(X_fit)
        F_es = v42.extract_pure_waveform_biomarkers(X_es)
        m_fit9, m_es9, m_tr9, m_va9 = M_fit[:, 9] > 0.5, M_es[:, 9] > 0.5, M_tr[:, 9] > 0.5, M_va[:, 9] > 0.5

        clf_lgb = lgb.LGBMClassifier(
            n_estimators=1200, learning_rate=0.025, num_leaves=31, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            random_state=SEED + 101, n_jobs=-1, verbose=-1,
        ).fit(F_fit[m_fit9], Y_fit[m_fit9, 9], eval_set=[(F_es[m_es9], Y_es[m_es9, 9])], callbacks=[lgb.early_stopping(60, verbose=False)])
        clf_lgb.booster_.save_model(str(frozen_dir / "wavebio_lgb.txt"))

        clf_cb = CatBoostClassifier(
            iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
            eval_metric="AUC", random_seed=SEED + 102, verbose=False, task_type="CPU", thread_count=-1,
        ).fit(F_fit[m_fit9], Y_fit[m_fit9, 9], eval_set=(F_es[m_es9], Y_es[m_es9, 9]), early_stopping_rounds=80, verbose=False)
        clf_cb.save_model(str(frozen_dir / "wavebio_cb.cbm"))

        # Demographic comparators trained strictly on DEV_TRAIN ONLY (knots on finite DEV_TRAIN ages; closes P1-05)
        age_tr_raw = pd.to_numeric(df_tr["anchor_age"], errors="coerce").values.astype(np.float64)
        age_median = float(np.nanmedian(age_tr_raw[m_tr9]))
        age_tr = np.where(np.isfinite(age_tr_raw), age_tr_raw, age_median)
        sex_tr = (df_tr["gender"].astype(str).str.upper() == "F").astype(np.float64).values

        knots = lswap.fit_harrell_rcs_knots(age_tr_raw[m_tr9])
        X_d1_tr = lswap.build_d1_agesex_spline_matrix(age_tr, sex_tr, knots)
        lr_d1 = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(X_d1_tr[m_tr9], Y_tr[m_tr9, 9])
        integ.require_true(bool(np.all(np.isfinite(lr_d1.coef_))) and int(lr_d1.n_iter_[0]) < 1000, "L2 BLOCK: D1 did not converge")

        age_mean = float(age_tr[m_tr9].mean())
        age_std = float(age_tr[m_tr9].std() + 1e-8)
        X_d0_tr = np.column_stack([(age_tr - age_mean) / age_std, sex_tr])
        lr_d0 = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(X_d0_tr[m_tr9], Y_tr[m_tr9, 9])
        integ.require_true(bool(np.all(np.isfinite(lr_d0.coef_))) and int(lr_d0.n_iter_[0]) < 1000, "L2 BLOCK: D0 did not converge")

        X_age_sex_fit = np.column_stack([age_tr[fit_m], sex_tr[fit_m]])
        X_age_sex_es = np.column_stack([age_tr[es_m], sex_tr[es_m]])
        clf_d1b = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=100,
            subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=5.0,
            random_state=SEED + 103, n_jobs=-1, verbose=-1,
        ).fit(X_age_sex_fit[m_fit9], Y_fit[m_fit9, 9], eval_set=[(X_age_sex_es[m_es9], Y_es[m_es9, 9])], callbacks=[lgb.early_stopping(50, verbose=False)])
        clf_d1b.booster_.save_model(str(frozen_dir / "d1b_agesex_lgb.txt"))

        # Base-model fitting is now 100% COMPLETE; score strictly UNSEEN DEV_VAL (12,000) for calibration/stacking/D3/tau_epi_90
        print("[Stage A v3.5] Scoring 100% UNSEEN DEV_VAL (12,000) to fit calibration, stacking, D3, tau_epi_90...", flush=True)
        F_va = v42.extract_pure_waveform_biomarkers(X_va)
        L12_b1_v = infer_frozen_neural("12L_B1_XResNet1D", frozen_dir / "12L_B1_XResNet1D.pt", X_va)
        L12_gal_v = [infer_frozen_neural(nm, frozen_dir / f"{nm}.pt", X_va) for nm in NEURAL_12L_GAL_NAMES]
        X1_va = X_va[:, 0:1, :]
        L1_b1_v = infer_frozen_neural("1L_B1_XResNet1D", frozen_dir / "1L_B1_XResNet1D.pt", X1_va)
        L1_gal_v = [infer_frozen_neural(nm, frozen_dir / f"{nm}.pt", X1_va) for nm in NEURAL_1L_GAL_NAMES]

        p_lgb_v = np.clip(clf_lgb.predict_proba(F_va)[:, 1], 1e-6, 1.0 - 1e-6)
        lb_lgb_v = np.log(p_lgb_v / (1.0 - p_lgb_v)).astype(np.float64)
        p_cb_v = np.clip(clf_cb.predict_proba(F_va)[:, 1], 1e-6, 1.0 - 1e-6)
        lb_cb_v = np.log(p_cb_v / (1.0 - p_cb_v)).astype(np.float64)

        stack_12L_B1 = fit_stack_multi_params([L12_b1_v], Y_va, M_va, 10)
        stack_12L_GAL = fit_stack_multi_params(L12_gal_v, Y_va, M_va, 10)
        stack_12L_mort8 = fit_stack_1d_params([L[:, 9] for L in L12_gal_v] + [lb_lgb_v, lb_cb_v], Y_va[:, 9], M_va[:, 9])
        stack_1L_B1 = fit_stack_multi_params([L1_b1_v], Y_va, M_va, 10)
        stack_1L_GAL = fit_stack_multi_params(L1_gal_v, Y_va, M_va, 10)

        p_d2_va = apply_stack_1d_params([L[:, 9] for L in L12_gal_v] + [lb_lgb_v, lb_cb_v], stack_12L_mort8)
        lg_d2_va = np.log(np.clip(p_d2_va, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_d2_va, 1e-6, 1.0 - 1e-6)))

        age_va_raw = pd.to_numeric(df_va["anchor_age"], errors="coerce").values.astype(np.float64)
        age_va = np.where(np.isfinite(age_va_raw), age_va_raw, age_median)
        sex_va = (df_va["gender"].astype(str).str.upper() == "F").astype(np.float64).values
        X_d1_va = lswap.build_d1_agesex_spline_matrix(age_va, sex_va, knots)
        X_d3_va = np.column_stack([lg_d2_va, X_d1_va])
        lr_d3 = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(X_d3_va[m_va9], Y_va[m_va9, 9])
        integ.require_true(bool(np.all(np.isfinite(lr_d3.coef_))) and int(lr_d3.n_iter_[0]) < 1000, "L2 BLOCK: D3 did not converge")

        u_epi_va = np.std(np.column_stack([L[:, 9] for L in L12_gal_v]), axis=1, ddof=0)
        tau_epi_90 = float(np.quantile(u_epi_va[m_va9], 0.90))

        p_d1_va = apply_linear_logistic(X_d1_va, lr_d1.coef_[0], float(lr_d1.intercept_[0]))
        p_d3_va = apply_linear_logistic(X_d3_va, lr_d3.coef_[0], float(lr_d3.intercept_[0]))
        P12_gal_va = apply_stack_multi_params(L12_gal_v, stack_12L_GAL)
        P12_gal_va[:, 9] = p_d2_va
        P1_gal_va = apply_stack_multi_params(L1_gal_v, stack_1L_GAL)

        meta = {
            "schema_version": "galenos-b03-ecg-stage-a-frozen-v3.8",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dev_input_sha256": dev_sha,
            "dev_waveform_npy_sha256": dev_npy_sha,
            "dev_decode_summary": dec_dev,
            "split_counts": {"dev_fit": int(len(X_fit)), "dev_es": int(len(X_es)), "dev_val_unseen": int(len(X_va))},
            "dev_val_unseen_by_all_backbones_and_gbdts": True,
            "dev_es_checkpoint_scores": dev_es_scores,
            "d1_agesex_spline": {
                "knots": [float(x) for x in knots],
                "knots_population": "DEV_TRAIN_mort1yr_eligible_finite_age",
                "age_median": age_median,
                "n_predictors_excl_intercept": 9,
                "coef": [float(x) for x in lr_d1.coef_[0]],
                "intercept": float(lr_d1.intercept_[0]),
            },
            "d0_agesex_linear": {
                "age_mean": age_mean,
                "age_std": age_std,
                "coef": [float(x) for x in lr_d0.coef_[0]],
                "intercept": float(lr_d0.intercept_[0]),
            },
            "d3_rawecg_plus_agesex": {
                "n_predictors_excl_intercept": 10,
                "coef": [float(x) for x in lr_d3.coef_[0]],
                "intercept": float(lr_d3.intercept_[0]),
            },
            "tau_epi_90": tau_epi_90,
            "tau_epi_90_population": "DEV_VAL_mort1yr_eligible",
            "u_epi_definition": "np.std([logit_k(mort_1yr) for k in 6_12L_neural_backbones], axis=1, ddof=0)",
            "stack_12L_B1": stack_12L_B1,
            "stack_12L_GALENOS_9diag_plus_raw": stack_12L_GAL,
            "stack_12L_GALENOS_mort8": stack_12L_mort8,
            "stack_1L_B1": stack_1L_B1,
            "stack_1L_GALENOS": stack_1L_GAL,
            "dev_val_calibration_split_descriptive_only": {
                "12L_macro9_auroc": round(float(np.mean([lswap.fast_auroc(Y_va[:, j], P12_gal_va[:, j]) for j in range(9)])), 4),
                "1L_afib_auroc": round(float(lswap.fast_auroc(Y_va[:, 0], P1_gal_va[:, 0])), 4),
                "1L_mi_auroc": round(float(lswap.fast_auroc(Y_va[:, 7], P1_gal_va[:, 7])), 4),
                "12L_mi_auroc": round(float(lswap.fast_auroc(Y_va[:, 7], P12_gal_va[:, 7])), 4),
                "D1_mort1yr_auroc": round(float(lswap.fast_auroc(Y_va[m_va9, 9], p_d1_va[m_va9])), 4),
                "D2_mort1yr_auroc": round(float(lswap.fast_auroc(Y_va[m_va9, 9], p_d2_va[m_va9])), 4),
                "D3_mort1yr_auroc": round(float(lswap.fast_auroc(Y_va[m_va9, 9], p_d3_va[m_va9])), 4),
                "D1_mort1yr_brier": round(float(brier_score_loss(Y_va[m_va9, 9], p_d1_va[m_va9])), 4),
                "D3_mort1yr_brier": round(float(brier_score_loss(Y_va[m_va9, 9], p_d3_va[m_va9])), 4),
            },
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        (frozen_dir / "calibration_and_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_p, manifest_sha, _ = write_stage_a_frozen_manifest(frozen_dir)
        print(f"[Stage A v3.5 DONE] elapsed={meta['elapsed_sec']}s manifest={manifest_p} sha256={manifest_sha}", flush=True)
        print(json.dumps(meta["dev_val_calibration_split_descriptive_only"], indent=2), flush=True)
        return 0
    finally:
        _set_standby_timeout(25)


# ---------------------------------------------------------------------------
# DRY-RUN-DEV: Full Pipeline Dry-Run on Authenticated DEV_VAL + Synthetic PTB-XL
# ---------------------------------------------------------------------------
def run_dry_run_dev(args: argparse.Namespace) -> int:
    _set_standby_timeout(0)
    try:
        code_hashes = integ.collect_required_code_hashes(SCRIPT_DIR, REQUIRED_CODE_RELS)
        frozen_hashes = verify_stage_a_frozen_manifest(args.frozen_dir, args.expected_stage_a_manifest_sha256, require_expected=False)
        meta = json.loads((args.frozen_dir / "calibration_and_meta.json").read_text(encoding="utf-8"))
        df_dev, dev_sha = load_validated_mimic_csv(args.dev_csv)
        integ.require_true(dev_sha == meta["dev_input_sha256"], "M4 BLOCK: dry-run --dev-csv SHA mismatch vs Stage A")

        dev_npy_p = args.work_dir / "ecg_dev_100hz_f16.npy"
        X_dev, raw_flat_dev, raw_sat_dev, dec_dev = decode_mimic_ecg_tars(
            df_dev, dev_sha, args.work_dir / "tars_dev", dev_npy_p, allow_npy_reuse=True,
            cohort_label="ECG_DEV_60K", unlink_tars_after_decode=False,
            expected_npy_sha256=meta["dev_waveform_npy_sha256"],
        )
        va_m = (df_dev["split"] == "DEV_VAL").values
        df_va = df_dev[va_m].reset_index(drop=True)
        X_va, flat_va, sat_va = X_dev[va_m], raw_flat_dev[va_m], raw_sat_dev[va_m]
        Y_va, M_va = extract_mimic_targets(df_va)
        age_va_raw = pd.to_numeric(df_va["anchor_age"], errors="coerce").values.astype(np.float64)
        sex_va = (df_va["gender"].astype(str).str.upper() == "F").astype(np.float64).values

        inf_va = run_frozen_inference_on_cohort(args.frozen_dir, meta, X_va, age_va_raw, sex_va, compute_mortality_stack=True)
        n_boot = int(args.bootstrap_reps)
        fam2_dry = evaluate_sealed_b_family2(
            df_va, flat_va, sat_va, Y_va, M_va,
            inf_va["P12_gal"], inf_va["P12_b1"], inf_va["P1_gal"], inf_va["P1_b1"],
            inf_va["p_d1"], inf_va["p_d0"], inf_va["p_d1b"], inf_va["p_d3"],
            inf_va["u_epi"], float(meta["tau_epi_90"]), inf_va["age_clean"], n_boot=n_boot,
        )

        # Synthetic strict 500 Hz 120,000-byte PTB-XL-ordered cohort exercised through REAL _decode_ptbxl_folder CSV+SCP+WFDB path (closes P1-04!)
        rng = np.random.default_rng(BOOT_SEED)
        ptb_leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        n_syn = 120
        syn_dir = args.work_dir / "_tmp_synth_ptbxl"
        if syn_dir.exists():
            shutil.rmtree(syn_dir)
        (syn_dir / "records500_fold10").mkdir(parents=True, exist_ok=True)
        try:
            pd.DataFrame([{"scp_code": "AMI", "diagnostic_class": "MI"}]).set_index("scp_code").to_csv(syn_dir / "scp_statements.csv")
            t = np.linspace(0.0, 10.0, 5000, endpoint=False, dtype=np.float32)
            Y9_plan = np.zeros((n_syn, 9), dtype=int)
            for j in range(9):
                Y9_plan[:25, j] = 1
                rng.shuffle(Y9_plan[:, j])
            db_rows = []
            for i in range(n_syn):
                rec_nm = f"syn_{i:04d}_hr"
                hea_txt = lswap._make_synthetic_hea(ptb_leads).replace("syn_rec", rec_nm)
                f0, ph = float(rng.uniform(0.9, 1.8)), float(rng.uniform(0.0, 6.28))
                cI = 0.5 * np.sin(2.0 * np.pi * f0 * t + ph) + 0.05 * rng.normal(size=5000).astype(np.float32)
                cII = 0.8 * np.sin(2.0 * np.pi * f0 * t + ph + 0.3) + 0.05 * rng.normal(size=5000).astype(np.float32)
                cIII = cII - cI
                caVR, caVL, caVF = -0.5 * (cI + cII), 0.5 * (cI - cIII), 0.5 * (cII + cIII)
                prec = [0.3 * np.sin(2.0 * np.pi * f0 * t + ph + 0.1 * k) for k in range(6)]
                sig = np.column_stack([cI, cII, cIII, caVR, caVL, caVF, *prec])
                (syn_dir / "records500_fold10" / f"{rec_nm}.hea").write_text(hea_txt, encoding="utf-8")
                (syn_dir / "records500_fold10" / f"{rec_nm}.dat").write_bytes(np.round(sig * 1000.0).astype("<i2").tobytes())
                sc = {}
                if Y9_plan[i, 0]: sc["AFIB"] = 0.0
                if Y9_plan[i, 1]: sc["STACH"] = 0.0
                if Y9_plan[i, 2]: sc["SBRAD"] = 0.0
                if Y9_plan[i, 3]: sc["CRBBB"] = 100.0
                if Y9_plan[i, 4]: sc["CLBBB"] = 100.0
                if Y9_plan[i, 5]: sc["LVH"] = 100.0
                if Y9_plan[i, 6]: sc["LNGQT"] = 0.0
                if Y9_plan[i, 7]: sc["AMI"] = 100.0
                if not Y9_plan[i, 8]: sc["NORM"] = 100.0
                db_rows.append({"patient_id": i % 100, "strat_fold": 10, "validated_by_human": True, "second_opinion": (i < 4), "filename_hr": rec_nm, "scp_codes": repr(sc)})
            pd.DataFrame(db_rows).to_csv(syn_dir / "ptbxl_database.csv", index=False)
            df_syn, X_syn, Y9_syn, syn_prov = _decode_ptbxl_folder(
                syn_dir, args.work_dir / "_tmp_synth_ptbxl_res.npz", expected_n=n_syn, expected_pats=100, expected_second_op=4, expected_pos=None, cohort_label="SYNTH_PTBXL_DRYRUN"
            )
            eg_syn = syn_prov["einthoven_goldberger_gate"]
        finally:
            shutil.rmtree(syn_dir, ignore_errors=True)
            (args.work_dir / "_tmp_synth_ptbxl_res.npz").unlink(missing_ok=True)
        inf_syn = run_frozen_inference_on_cohort(args.frozen_dir, meta, X_syn, compute_mortality_stack=False)
        fam1_dry = evaluate_ptbxl_family1(
            df_syn, Y9_syn,
            inf_syn["P12_gal"][:, :9], inf_syn["P12_b1"][:, :9],
            inf_syn["P1_gal"][:, :9], inf_syn["P1_b1"][:, :9],
            n_boot=n_boot, strict_all_reps=True,
        )

        cf_audit = run_m1_m5_counterfactuals()
        payload = {
            "schema_version": "galenos-b03-ecg-dryrun-stage-a-v3.8",
            "mode": "dry-run-dev",
            "zero_reserve_or_ptbxl10_accessed": True,
            "code_sha256": code_hashes,
            "stage_a_frozen_sha256": frozen_hashes,
            "dev_decode_summary": dec_dev,
            "synth_ptbxl_einthoven_goldberger": eg_syn,
            "family1_synthetic_ptbxl_dryrun": fam1_dry,
            "family2_dev_val_dryrun": fam2_dry,
            "dryrun_all_paths_exercised": True,
        }
        out_p = args.work_dir / "dryrun_stage_a_receipt.json"
        h, fsha = atomic_write_receipt(out_p, payload, cf_audit)
        print(f"[DRY-RUN-DEV v3.8 PASS] out={out_p} output_hash={h} file_sha256={fsha}", flush=True)
        return 0
    finally:
        _set_standby_timeout(25)


# ---------------------------------------------------------------------------
# STAGE B: Atomic Single-Shot Unseal (Script-Pinned Governance Root + Burn Marker)
# ---------------------------------------------------------------------------
def _canonical_stage_b_gov_dir() -> pathlib.Path:
    """Script-anchored canonical governance directory — cannot be relocated via --work-dir (closes P0-03)."""
    return SCRIPT_DIR / "governance_sealed"


def _acquire_stage_b_joint_lock(
    gov_dir: pathlib.Path,
    restart_auth_path: Optional[pathlib.Path],
    lock_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Pinned canonical lock/burn paths + single-use exclusive attempt_2 guard (closes P0-01, P0-02, P0-03)."""
    lock_path = gov_dir / "ECG_SEALED_B_AND_PTBXL10_ACCESS.lock"
    attempt2_lock = gov_dir / "ECG_SEALED_B_AND_PTBXL10_ATTEMPT2.lock"
    burn_path = gov_dir / "ECG_SEALED_B_AND_PTBXL10_METRICS_STARTED.burn"
    out_json = gov_dir / "sealed_ecg_b_ptbxl_receipt.json"

    integ.require_true(not out_json.exists(), f"BURNED_HOLDOUT_REINFERENCE_BLOCKED: final receipt already exists at {out_json}")
    integ.require_true(not burn_path.exists(), f"BURNED_HOLDOUT_REINFERENCE_BLOCKED: irreversible metrics-started burn marker exists at {burn_path}")
    gov_dir.mkdir(parents=True, exist_ok=True)

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(lock_payload, indent=2, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _fsync_dir_posix(gov_dir)
        return {"attempt": 1, "lockfile_created": True, "lockfile_sha256": integ.sha256_file(lock_path)}
    except FileExistsError:
        if restart_auth_path is None or not restart_auth_path.exists():
            raise gates.GateViolation(f"STAGE_B_LOCKFILE_EXISTS_ABORT: {lock_path} already exists without valid --restart-auth-json")
        orig_lock_sha = integ.sha256_file(lock_path)
        orig_lock = json.loads(lock_path.read_text(encoding="utf-8"))
        auth = json.loads(restart_auth_path.read_text(encoding="utf-8"))
        integ.require_true(
            auth.get("founder_approved") is True
            and auth.get("zero_heldout_metric_exposure_verified") is True
            and isinstance(auth.get("sillok_defect_receipt"), str)
            and auth["sillok_defect_receipt"].startswith("S-")
            and auth.get("original_lockfile_sha256") == orig_lock_sha
            and orig_lock.get("stage_a_manifest_sha256") == lock_payload["stage_a_manifest_sha256"]
            and orig_lock.get("code_manifest_sha256") == lock_payload["code_manifest_sha256"]
            and auth.get("stage_a_manifest_sha256") == lock_payload["stage_a_manifest_sha256"]
            and auth.get("code_manifest_sha256") == lock_payload["code_manifest_sha256"],
            "STAGE_B_RESTART_AUTH_INVALID: literal booleans, S-defect receipt, or original-lock/current manifest bindings mismatch",
        )
        try:
            fd2 = os.open(str(attempt2_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd2, "w", encoding="utf-8") as f2:
                f2.write(json.dumps({"attempt": 2, "original_lockfile_sha256": orig_lock_sha, **lock_payload}, indent=2, sort_keys=True) + "\n")
                f2.flush()
                os.fsync(f2.fileno())
            _fsync_dir_posix(gov_dir)
        except FileExistsError as exc:
            raise gates.GateViolation("STAGE_B_ATTEMPT2_ALREADY_CONSUMED: maximum single authorized restart exhausted") from exc

        audit_log = gov_dir / "ECG_SEALED_B_ACCESS_AUDIT.jsonl"
        entry = {
            "attempt": 2,
            "authorized_restart_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sillok_defect_receipt": auth["sillok_defect_receipt"],
            "original_lockfile_sha256": orig_lock_sha,
            **lock_payload,
        }
        with open(audit_log, "a", encoding="utf-8") as fa:
            fa.write(json.dumps(entry, sort_keys=True) + "\n")
            fa.flush()
            os.fsync(fa.fileno())
        return {"attempt": 2, "lockfile_created": False, "authorized_restart": True, "sillok_defect_receipt": auth["sillok_defect_receipt"], "original_lockfile_sha256": orig_lock_sha}


def _persist_irreversible_burn_marker(gov_dir: pathlib.Path, lock_payload: Dict[str, Any]) -> str:
    burn_path = gov_dir / "ECG_SEALED_B_AND_PTBXL10_METRICS_STARTED.burn"
    integ.require_true(not burn_path.exists(), f"BURNED_HOLDOUT_REINFERENCE_BLOCKED: {burn_path} already exists")
    body = {
        "burned_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": "IRREVERSIBLE_BURN_NO_RESTART_PERMITTED",
        **lock_payload,
    }
    fd = os.open(str(burn_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(body, indent=2, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir_posix(gov_dir)
    return integ.sha256_file(burn_path)


def _acquire_exclusive_process_mutex(gov_dir: pathlib.Path):
    """Non-blocking OS process mutex ensuring mutually exclusive Stage B execution across attempts (closes P1-05)."""
    gov_dir.mkdir(parents=True, exist_ok=True)
    mutex_p = gov_dir / "ECG_SEALED_B_PROCESS_MUTEX.lock"
    fh = open(mutex_p, "a+", encoding="utf-8")
    try:
        if platform.system().lower() == "windows":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise gates.GateViolation("STAGE_B_CONCURRENT_PROCESS_BLOCKED: another Stage B process holds the exclusive mutex") from exc
    return fh


def run_stage_b(args: argparse.Namespace) -> int:
    _set_standby_timeout(0)
    gov_dir = _canonical_stage_b_gov_dir()
    eval_npy_p = args.work_dir / "ecg_sealed_b_100hz_f16.npy"
    out_json = gov_dir / "sealed_ecg_b_ptbxl_receipt.json"
    lock_acquired_by_this_run = False
    mutex_fh = None
    try:
        # 1. ALL configuration, manifest, and Stage A prerequisite checks STRICTLY BEFORE lock acquisition (closes P0-04, P1-11!)
        n_boot = int(args.bootstrap_reps)
        integ.require_true(n_boot == 2000, f"L2 BLOCK: Stage B requires exact 2,000 bootstrap replicates (got {n_boot})")
        ext_commit = (args.external_git_commit or "").strip().lower()
        integ.require_true(len(ext_commit) == 40 and all(c in "0123456789abcdef" for c in ext_commit), "M4 BLOCK: 40-hex --external-git-commit required")

        code_hashes = integ.verify_sealed_manifest(SCRIPT_DIR, args.expected_code_manifest_sha256, REQUIRED_CODE_RELS)
        frozen_hashes = verify_stage_a_frozen_manifest(args.frozen_dir, args.expected_stage_a_manifest_sha256, require_expected=True)
        meta = json.loads((args.frozen_dir / "calibration_and_meta.json").read_text(encoding="utf-8"))

        dryrun_p = args.work_dir / "dryrun_stage_a_receipt.json"
        selftest_p = args.work_dir / "stage_a_selftest_receipt.json"
        integ.require_true(dryrun_p.exists() and selftest_p.exists(), f"M4 BLOCK: missing {dryrun_p.name} or {selftest_p.name} before Stage B")
        dr = json.loads(dryrun_p.read_text(encoding="utf-8"))
        integ.require_true(gates.verify_receipt_hash({"result": dr["result"], "counterfactual_audit_m1_m5": dr["counterfactual_audit_m1_m5"]}, dr["output_hash"]), "M4 BLOCK: dry-run hash mismatch")
        integ.require_true(dr["result"].get("dryrun_all_paths_exercised") is True, "M4 BLOCK: dry-run not completed")
        integ.require_true(dr["result"]["stage_a_frozen_sha256"]["SHA256SUMS_STAGE_A_FROZEN.txt"] == frozen_hashes["SHA256SUMS_STAGE_A_FROZEN.txt"], "M4 BLOCK: dry-run frozen manifest mismatch")
        for rel_k, h_val in code_hashes.items():
            if rel_k != "SHA256SUMS_PRE_SEAL.txt":
                integ.require_true(dr["result"].get("code_sha256", {}).get(rel_k) == h_val, f"M4 BLOCK: dry-run code digest mismatch for {rel_k}")
        st = json.loads(selftest_p.read_text(encoding="utf-8"))
        integ.require_true(
            st.get("all_pass") is True
            and st.get("stage_a_official_dev_gate_passed") is True
            and st.get("ecg_dev_npy_sha256") == meta["dev_waveform_npy_sha256"]
            and st.get("ecg_dev_csv_sha256") == meta["dev_input_sha256"]
            and st.get("ecg_dev_einthoven_goldberger", {}).get("n_records") == 60000,
            "M4 BLOCK: Stage A official ECG_DEV self-test receipt incomplete or digest mismatch",
        )

        df_dev, dev_sha = load_validated_mimic_csv(args.dev_csv)
        integ.require_true(dev_sha == meta["dev_input_sha256"], "M4 BLOCK: --dev-csv SHA mismatch vs Stage A")
        integ.require_true(args.eval_csv is not None and args.eval_csv.exists(), "M1 BLOCK: missing --eval-csv")
        integ.require_true(args.ptbxl_dir is not None and args.ptbxl_dir.exists(), "M1 BLOCK: missing --ptbxl-dir")
        integ.require_true(len(list((args.work_dir / "tars_sealed_b").glob("*.tar"))) > 0, "M1 BLOCK: missing tars_sealed_b/*.tar")

        # 2. Acquire OS exclusive process mutex AND script-pinned atomic joint O_CREAT|O_EXCL lockfile BEFORE reading ANY held-out byte!
        mutex_fh = _acquire_exclusive_process_mutex(gov_dir)
        lock_payload = {
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "external_git_commit": ext_commit,
            "code_manifest_sha256": code_hashes["SHA256SUMS_PRE_SEAL.txt"],
            "stage_a_manifest_sha256": frozen_hashes["SHA256SUMS_STAGE_A_FROZEN.txt"],
            "dryrun_receipt_sha256": integ.sha256_file(dryrun_p),
            "selftest_receipt_sha256": integ.sha256_file(selftest_p),
            "script_sha256": code_hashes["phase3_ecg_confirmatory_v3.py"],
            "locked_cohorts": ["ECG_SEALED_B", "PTBXL_FOLD10"],
        }
        lock_info = _acquire_stage_b_joint_lock(gov_dir, args.restart_auth_json, lock_payload)
        lock_acquired_by_this_run = True
        print(f"[Stage B v3.8] Atomic joint lock + process mutex acquired under {gov_dir}: {lock_info}", flush=True)

        # 3. Validate ECG_SEALED_B metadata completely ONCE BEFORE decoding waveforms (closes P0-06, P1-03!)
        df_sb, eval_csv_sha = load_validated_mimic_csv(args.eval_csv)
        integ.require_true(len(df_sb) == 11987, f"M1 BLOCK: expected 11,987 unique ECG_SEALED_B subjects, got {len(df_sb)}")
        integ.require_true(set(df_sb["split"].unique()) == {"ECG_SEALED_B"}, f"M1 BLOCK: expected split=='ECG_SEALED_B', got {set(df_sb['split'].unique())}")
        integ.require_true(
            all(len(str(h)) == 64 and all(c in "0123456789abcdef" for c in str(h).lower()) and int(str(h)[:16], 16) % 2 == 1 for h in df_sb["subject_hmac"]),
            "M1 BLOCK: non-SEALED_B parity or malformed subject_hmac (burned ECG_SEALED_A contamination blocked!)",
        )
        gates.verify_split_isolation(df_dev["subject_hmac"].astype(str).tolist(), df_sb["subject_hmac"].astype(str).tolist(), "dev_vs_sealed_b_subjs")
        gates.verify_split_isolation(df_dev["rel_path"].astype(str).tolist(), df_sb["rel_path"].astype(str).tolist(), "dev_vs_sealed_b_paths")
        Y_sb, M_sb = extract_mimic_targets(df_sb)
        age_sb_raw = pd.to_numeric(df_sb["anchor_age"], errors="coerce").values.astype(np.float64)
        sex_sb = (df_sb["gender"].astype(str).str.upper() == "F").astype(np.float64).values

        # 4. Decode ECG_SEALED_B (using validated df_sb, zero second CSV read!) and PTB-XL Fold 10 (500 Hz strict!)
        X_sb, raw_flat_sb, raw_sat_sb, dec_sb = decode_mimic_ecg_tars(
            df_sb, eval_csv_sha, args.work_dir / "tars_sealed_b", eval_npy_p, allow_npy_reuse=False, cohort_label="ECG_SEALED_B", unlink_tars_after_decode=False
        )
        eval_npy_sha = integ.sha256_file(eval_npy_p)

        df10, X_ptb, Y9_ptb, ptb_prov = load_ptbxl_fold10(args.ptbxl_dir, args.work_dir / "ptbxl_fold10_residuals.npz")

        # 5. Single-shot frozen forward inference (zero training, zero retuning!)
        print("[Stage B v3.6] Running frozen forward inference on PTB-XL Fold 10 (n=2,198)...", flush=True)
        inf_ptb = run_frozen_inference_on_cohort(args.frozen_dir, meta, X_ptb, compute_mortality_stack=False)
        print("[Stage B v3.6] Running frozen forward inference on ECG_SEALED_B (n=11,987)...", flush=True)
        inf_sb = run_frozen_inference_on_cohort(args.frozen_dir, meta, X_sb, age_sb_raw, sex_sb, compute_mortality_stack=True)

        # 6. Persist IRREVERSIBLE burn marker strictly BEFORE computing the first held-out metric (closes P0-02!)
        burn_sha = _persist_irreversible_burn_marker(gov_dir, lock_payload)
        print(f"[Stage B v3.6] Irreversible burn marker persisted (sha256={burn_sha}); computing held-out metrics...", flush=True)

        fam1 = evaluate_ptbxl_family1(
            df10, Y9_ptb,
            inf_ptb["P12_gal"][:, :9], inf_ptb["P12_b1"][:, :9],
            inf_ptb["P1_gal"][:, :9], inf_ptb["P1_b1"][:, :9],
            n_boot=n_boot, strict_all_reps=True,
        )
        fam2 = evaluate_sealed_b_family2(
            df_sb, raw_flat_sb, raw_sat_sb, Y_sb, M_sb,
            inf_sb["P12_gal"], inf_sb["P12_b1"], inf_sb["P1_gal"], inf_sb["P1_b1"],
            inf_sb["p_d1"], inf_sb["p_d0"], inf_sb["p_d1b"], inf_sb["p_d3"],
            inf_sb["u_epi"], float(meta["tau_epi_90"]), inf_sb["age_clean"], n_boot=n_boot,
        )

        cf_audit = run_m1_m5_counterfactuals()
        payload = {
            "schema_version": "galenos-b03-ecg-sealed-b-ptbxl10-v3.8",
            "mode": "stage-b-atomic-single-shot",
            "completed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "external_git_commit": ext_commit,
            "lock_governance": {**lock_info, "burn_marker_sha256": burn_sha},
            "code_sha256": code_hashes,
            "stage_a_frozen_sha256": frozen_hashes,
            "stage_a_dryrun_receipt_sha256": lock_payload["dryrun_receipt_sha256"],
            "stage_a_selftest_receipt_sha256": lock_payload["selftest_receipt_sha256"],
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "prior_burned_ecg_sealed_a_touched": False,
            "ecg_sealed_b_provenance": {
                "eval_csv_sha256": eval_csv_sha,
                "eval_waveform_npy_sha256": eval_npy_sha,
                "parity_mod2_eq1_verified": True,
                "zero_overlap_with_dev_verified": True,
                "denominator": gates.verify_denominator_honesty(int(df_sb["subject_hmac"].nunique()), int(len(df_sb))),
                "decode_summary": dec_sb,
                "missing_age_count_p7_masked": lswap.mask_p7_count_with_complement(int(np.isnan(age_sb_raw).sum()), len(df_sb)),
            },
            "ptbxl_fold10_provenance": ptb_prov,
            "family1_ptbxl_fold10": fam1,
            "family2_ecg_sealed_b": fam2,
            "overall_confirmatory_summary": {
                "H1a_MI_attenuation": fam1["hierarchical_gates"]["H1a_MI_attenuation_upper975_lt_neg003_both_arch"]["verdict"],
                "H1b_LVH_attenuation": fam1["hierarchical_gates"]["H1b_LVH_attenuation_upper975_lt_neg003_both_arch"]["verdict"],
                "H1c_AFIB_preservation": fam1["hierarchical_gates"]["H1c_AFIB_strict_open_pm003_and_1L_ge_090_GALENOS"]["verdict"],
                "H2a_mort1yr_incremental_over_D1": fam2["H2a_primary_confirmatory"]["verdict"],
            },
        }
        h, fsha = atomic_write_receipt(out_json, payload, cf_audit)
        for tp in (args.work_dir / "tars_sealed_b").glob("*.tar"):
            tp.unlink(missing_ok=True)
        print(f"[STAGE B v3.8 ATOMIC COMMIT DONE] out={out_json} output_hash={h} file_sha256={fsha}", flush=True)
        print(json.dumps(payload["overall_confirmatory_summary"], indent=2), flush=True)
        return 0
    finally:
        if lock_acquired_by_this_run and eval_npy_p.exists():
            eval_npy_p.unlink(missing_ok=True)
        if mutex_fh is not None:
            try:
                mutex_fh.close()
            except Exception:
                pass
        _set_standby_timeout(25)


def main() -> int:
    ap = argparse.ArgumentParser(description="GALENOS B03 Paper 3 Two-Stage Confirmatory ECG Pipeline (v3.8)")
    ap.add_argument("--stage", choices=["stage-a", "dry-run-dev", "stage-b"], required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--frozen-dir", type=pathlib.Path, required=True)
    ap.add_argument("--dev-csv", type=pathlib.Path, required=True)
    ap.add_argument("--eval-csv", type=pathlib.Path, default=None)
    ap.add_argument("--ptbxl-dir", type=pathlib.Path, default=None)
    ap.add_argument("--restart-auth-json", type=pathlib.Path, default=None)
    ap.add_argument("--expected-stage-a-manifest-sha256", type=str, default=None)
    ap.add_argument("--expected-code-manifest-sha256", type=str, default=None)
    ap.add_argument("--external-git-commit", type=str, default=None)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    args = ap.parse_args()

    if args.stage == "stage-a":
        return run_stage_a(args)
    if args.stage == "dry-run-dev":
        return run_dry_run_dev(args)
    return run_stage_b(args)


if __name__ == "__main__":
    raise SystemExit(main())
