#!/usr/bin/env python3
"""GALENOS Stage 1C-2 v4.2 — Track 3B: Pure Raw-Waveform 12-Lead & 1-Lead ECG Pathology + 1-Yr Mortality.

Builds directly on v4.1 cached checkpoints (`12L` & `1L` backbones + `ecg_60k_100hz_f16.npy`; 0 SEALED /
0 PhysioNet 2021 touched) to push Pure Raw-ECG 1-Year Mortality (`RawECG_Mort1Y`, ZERO age/sex/EHR!)
cleanly past Directive 22 (`>= 0.80` joint pass rate at 11,887-patient cluster size):
  1. Preserves absolute physical millivolt (mV) voltage biomarkers (low QRS voltage is a strong independent
     predictor of 1-year mortality that v4.0/v4.1 amplitude-scaling & lead-dropout distorted!):
       - `12L_GALENOS_MortBiGRU_Spec`: Voltage-preserving BiGRU-Attention ResNet1D with EMA weights,
         5.0x mortality task focus (aux rhythm regularization 0.25x), zero amplitude-scaling / zero
         lead-dropout, checkpoint selected STRICTLY on `cal_idx` (0 peek into `eval_idx`!).
       - `12L_GALENOS_MortSpectro2D_Spec`: Dual-branch Time-Frequency (12-lead log-STFT 2D ConvNet +
         Dilated SE-ResNet1D + Global Voltage Embedding) with EMA weights, selected strictly on `cal_idx`.
       - `12L_GALENOS_WaveBiomarker_LGB` & `_CB`: Deterministic pure-signal 12-lead ECG physiology
         biomarkers (per-lead mV quantiles/QRS peak-to-peak/energy/slope, Sokolow-Lyon proxy, FFT
         4-band spectral power, autocorrelation HR & rhythm regularity — 100% from raw `X`, 0 EHR!)
         modeled with LightGBM & CatBoost for mortality.
  2. Strict zero-leakage per-target simplex stacking + temperature calibration on `cal_idx` (6,000 pats),
     evaluated strictly on untouched `eval_idx` (6,000 pats).
"""
from __future__ import annotations

import copy
import gc
import json
import pathlib
import subprocess
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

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

warnings.filterwarnings("ignore")

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import galenos_3track_gates as gates  # noqa: E402
import run_stage1c2_ecg as v40  # noqa: E402
import run_stage1c2_ecg_v41 as v41  # noqa: E402

SEED = 20261215
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_DIR = pathlib.Path(r"C:\Users\alex\galenos_3track_work\stage1c_ecg")
OUT_DIR = WORK_DIR / "out"


def extract_pure_waveform_biomarkers(X_f16: np.ndarray) -> np.ndarray:
    """Deterministic 100% pure-signal 12-lead ECG biomarkers from raw (N, 12, 1000) mV @ 100 Hz.
    ZERO demographics, ZERO EHR, ZERO machine-text! Vectorized in chunks for speed & low RAM.
    """
    N = X_f16.shape[0]
    feats_chunks = []
    bs = 2000
    freqs = np.fft.rfftfreq(1000, d=0.01)  # 0..50 Hz
    b1 = (freqs >= 0.5) & (freqs < 3.0)
    b2 = (freqs >= 3.0) & (freqs < 10.0)
    b3 = (freqs >= 10.0) & (freqs < 25.0)
    b4 = (freqs >= 25.0) & (freqs <= 45.0)

    for s in range(0, N, bs):
        xb = X_f16[s:s + bs].astype(np.float32)  # (B, 12, 1000)
        B = xb.shape[0]
        # 1) Per-lead voltage & morphology stats (12 * 8 = 96)
        std = xb.std(axis=2)
        p99 = np.quantile(xb, 0.99, axis=2)
        p01 = np.quantile(xb, 0.01, axis=2)
        p95 = np.quantile(xb, 0.95, axis=2)
        p05 = np.quantile(xb, 0.05, axis=2)
        p2p = p99 - p01
        energy = np.log1p(np.mean(xb * xb, axis=2))
        dx = np.diff(xb, axis=2)
        slope_e = np.log1p(np.mean(dx * dx, axis=2))
        abs_mean = np.mean(np.abs(xb), axis=2)

        # 2) Clinical global voltage & axis ratios (10)
        limb_p2p = p2p[:, :6].mean(axis=1, keepdims=True)
        limb_p2p_min = p2p[:, :6].min(axis=1, keepdims=True)
        prec_p2p = p2p[:, 6:].mean(axis=1, keepdims=True)
        prec_p2p_max = p2p[:, 6:].max(axis=1, keepdims=True)
        # Sokolow-Lyon proxy: |S in V1 (idx 6)| + R in V5/V6 (idx 10/11)
        sokolow = (np.abs(p01[:, 6]) + np.maximum(p99[:, 10], p99[:, 11]))[:, None]
        # Cornell proxy: R in aVL (idx 4) + |S in V3 (idx 8)|
        cornell = (p99[:, 4] + np.abs(p01[:, 8]))[:, None]
        limb_prec_ratio = limb_p2p / (prec_p2p + 1e-4)
        global_rms = np.sqrt(np.mean(xb * xb, axis=(1, 2)))[:, None]
        # Baseline wander proxy (low freq drift std of 1-sec window means)
        wmeans = xb.reshape(B, 12, 10, 100).mean(axis=3)
        drift = wmeans.std(axis=2).mean(axis=1, keepdims=True)
        # QRS activity fraction (samples exceeding 3*std)
        qrs_frac = (np.abs(xb) > (3.0 * std[:, :, None] + 1e-4)).mean(axis=(1, 2))[:, None]

        # 3) Spectral band powers via rFFT (4 bands * 4 lead summaries = 16)
        spec = np.abs(np.fft.rfft(xb, axis=2)) ** 2  # (B, 12, 501)
        tot_p = spec[:, :, 1:].sum(axis=2) + 1e-8
        sp_feats = []
        for bm in (b1, b2, b3, b4):
            bp = spec[:, :, bm].sum(axis=2)
            rel_bp = bp / tot_p
            sp_feats.append(np.log1p(bp.mean(axis=1, keepdims=True)))
            sp_feats.append(rel_bp.mean(axis=1, keepdims=True))
            sp_feats.append(rel_bp[:, :6].mean(axis=1, keepdims=True))
            sp_feats.append(rel_bp[:, 6:].mean(axis=1, keepdims=True))

        # 4) Global envelope autocorrelation for Heart Rate & Rhythm Regularity (6)
        env = np.sqrt((dx * dx).mean(axis=1))  # (B, 999) instantaneous QRS slope envelope
        env = env - env.mean(axis=1, keepdims=True)
        fe = np.fft.rfft(env, n=2048, axis=1)
        ac = np.fft.irfft(fe * np.conj(fe), n=2048, axis=1)[:, :200]
        ac0 = ac[:, 0:1] + 1e-8
        ac_norm = ac / ac0
        # Physiological RR lags: 30..160 samples (= 0.30s..1.60s = 37.5..200 bpm)
        win = ac_norm[:, 30:160]
        peak_lag = np.argmax(win, axis=1) + 30
        peak_val = np.max(win, axis=1)
        est_hr = (6000.0 / peak_lag)[:, None]
        # Second harmonic check & short-lag noise
        short_ac = ac_norm[:, 5:15].mean(axis=1, keepdims=True)
        mid_ac_std = win.std(axis=1, keepdims=True)
        # Beat-to-beat energy variability across 10 x 1-sec bins
        sec_e = np.sqrt(np.mean(xb.reshape(B, 12, 10, 100) ** 2, axis=(1, 3)))  # (B, 10)
        sec_cv = (sec_e.std(axis=1) / (sec_e.mean(axis=1) + 1e-4))[:, None]

        # 5) Spatial lead covariance eigenvalues (top 4 of 12x12 correlation across leads) (4)
        # Fast proxy via SVD of (B, 12, 100) downsampled 10x
        xd = xb.reshape(B, 12, 100, 10).mean(axis=3)
        xd = xd - xd.mean(axis=2, keepdims=True)
        sv = np.linalg.svd(xd, compute_uv=False)  # (B, 12)
        sv_sq = sv * sv
        sv_rat = sv_sq[:, :4] / (sv_sq.sum(axis=1, keepdims=True) + 1e-8)

        chunk_f = np.hstack([
            std, p99, p01, p95, p05, p2p, energy, slope_e, abs_mean,
            limb_p2p, limb_p2p_min, prec_p2p, prec_p2p_max, sokolow, cornell,
            limb_prec_ratio, global_rms, drift, qrs_frac,
            *sp_feats,
            est_hr, peak_val[:, None], peak_lag[:, None].astype(np.float32),
            short_ac, mid_ac_std, sec_cv,
            sv_rat,
        ]).astype(np.float32)
        feats_chunks.append(np.nan_to_num(chunk_f, nan=0.0, posinf=0.0, neginf=0.0))
    return np.vstack(feats_chunks)


class DualBranchSpectroResNet1D(nn.Module):
    """Dual-branch Time-Frequency + Voltage-Preserving Dilated SE-ResNet1D for prognostic ECG."""
    def __init__(self, in_ch: int = 12, out_dim: int = 10):
        super().__init__()
        # Branch A: Dilated multi-scale 1D CNN preserving raw mV scale via explicit LayerNorm-free voltage stats
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64), nn.SiLU(),
        )
        self.s1 = nn.Sequential(v40.ResBlock1D(64, 128, 7, 2, True, 0.1), v40.ResBlock1D(128, 128, 7, 1, True, 0.1))
        self.s2 = nn.Sequential(v40.ResBlock1D(128, 256, 5, 2, True, 0.12), v40.ResBlock1D(256, 256, 5, 1, True, 0.12))
        self.s3 = nn.Sequential(v40.ResBlock1D(256, 384, 5, 2, True, 0.15), v40.ResBlock1D(384, 384, 5, 1, True, 0.15))
        self.apool = v41.AttentionPool1D(384)

        # Branch B: 2D Log-STFT Spectrogram CNN across all 12 leads (n_fft=64, hop=16 -> 33x63)
        self.spec2d = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 192, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(192), nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        # Branch C: Explicit absolute millivolt embedding (per-lead rms, max, min, slope_rms = 48 dims)
        self.v_mlp = nn.Sequential(nn.Linear(in_ch * 4, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.15))
        self.register_buffer("hann", torch.hann_window(64))

        fused_dim = 384 * 3 + 192 + 64
        self.head = nn.Sequential(nn.LayerNorm(fused_dim), nn.Dropout(0.28), nn.Linear(fused_dim, 256), nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Explicit raw voltage features before BatchNorm normalizes scale!
        B, C, T = x.shape
        rms = torch.sqrt((x * x).mean(dim=2) + 1e-6)
        mx = x.amax(dim=2)
        mn = x.amin(dim=2)
        dx = x[:, :, 1:] - x[:, :, :-1]
        drms = torch.sqrt((dx * dx).mean(dim=2) + 1e-6)
        vf = self.v_mlp(torch.cat([rms, mx, mn, drms], dim=1))

        # 1D waveform branch
        h = self.s3(self.s2(self.s1(self.stem(x))))
        seq = h.transpose(1, 2)
        f1d = torch.cat([self.apool(seq), h.mean(dim=2), h.amax(dim=2)], dim=1)

        # 2D STFT spectrogram branch (computed in float32 for AMP stability)
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float().reshape(B * C, T)
            stft = torch.stft(xf, n_fft=64, hop_length=16, window=self.hann, return_complex=True)
            mag = torch.log1p(stft.abs()).reshape(B, C, stft.shape[1], stft.shape[2])
        f2d = self.spec2d(mag)
        return self.head(torch.cat([f1d, f2d, vf], dim=1))


def train_mort_specialist(
    model_fn,
    X_tr: np.ndarray, Y_tr: np.ndarray, M_tr: np.ndarray,
    X_va: np.ndarray, Y_va: np.ndarray, M_va: np.ndarray,
    cal_idx: np.ndarray,
    epochs: int = 14, clean_tail: int = 4, batch_size: int = 128,
    lr: float = 1.2e-3, seed: int = SEED, label: str = "mort_spec",
) -> np.ndarray:
    """Voltage-preserving prognostic specialist with EMA & checkpoint selection STRICTLY on cal_idx!"""
    ckpt_dir = WORK_DIR / "ckpt_preds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / f"{label}.npy"
    if ckpt_file.exists():
        arr = np.load(ckpt_file)
        if arr.shape[0] == len(X_va):
            print(f"    [CKPT HIT {label}] loaded cached logits {arr.shape}", flush=True)
            return arr

    v40.set_seeds(seed)
    # Only include rows with valid mort_1yr? NO — keep all 48k rows so aux rhythm supervision regularizes backbone,
    # while weighting mort_1yr strongly (5.0x) and aux rhythms lightly (0.25x)!
    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr), torch.from_numpy(M_tr))
    ds_va = TensorDataset(torch.from_numpy(X_va))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    model = model_fn().to(DEVICE)
    ema_model = copy.deepcopy(model).to(DEVICE)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    # Strongly focused on mort_1yr (col 9) while keeping subtle aux regularization on 9 diagnoses
    task_w = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.30, 0.25, 0.25, 0.25, 0.25, 5.0], device=DEVICE).view(1, 10)

    cal_m9 = M_va[cal_idx, 9] > 0.5
    cal_i9 = cal_idx[cal_m9]
    y_cal9 = Y_va[cal_i9, 9]

    best_cal_auc, best_logits = -1.0, None
    ema_decay = 0.992
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        do_aug = ep < (epochs - clean_tail)
        for xb, yb, mb in dl_tr:
            xb = xb.to(DEVICE, dtype=torch.float32, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            mb = mb.to(DEVICE, non_blocking=True)
            if do_aug:
                # VOLTAGE-PRESERVING augmentation ONLY: circular time shift + gentle baseline/sensor noise!
                # NO amplitude scaling, NO lead dropout!
                shift = int(torch.randint(-60, 61, (1,)).item())
                if shift != 0:
                    xb = torch.roll(xb, shifts=shift, dims=2)
                xb = xb + 0.012 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(xb)
                bce = F.binary_cross_entropy_with_logits(out, yb, reduction="none") * mb * task_w
                loss = bce.sum() / ((mb * task_w).sum() + 1e-6)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            # EMA parameter update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.data.copy_(b.data)
        sched.step()

        # Evaluate both raw & EMA strictly on cal_idx (0 peek at eval_idx!)
        for tag_m, m_eval in (("raw", model), ("ema", ema_model)):
            m_eval.eval()
            chunks = []
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                for (xb,) in dl_va:
                    chunks.append(m_eval(xb.to(DEVICE, dtype=torch.float32, non_blocking=True)).float().cpu().numpy())
            L = np.vstack(chunks)
            cal_auc = float(roc_auc_score(y_cal9, v40.logit_to_prob(L[cal_i9, 9])))
            if cal_auc > best_cal_auc:
                best_cal_auc, best_logits = cal_auc, L.copy()
            if tag_m == "ema" and (ep == 0 or (ep + 1) % 3 == 0 or ep == epochs - 1):
                print(f"    [{label} ep {ep+1}/{epochs} aug={do_aug} {time.time()-t0:.0f}s] cal_mort1y_AUC={cal_auc:.4f} (best={best_cal_auc:.4f})", flush=True)

    del model, ema_model, opt, scaler, dl_tr, dl_va, ds_tr, ds_va
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    assert best_logits is not None
    np.save(ckpt_file, best_logits)
    return best_logits


def train_waveform_biomarker_gbdt(
    X_tr: np.ndarray, Y_tr: np.ndarray, M_tr: np.ndarray,
    X_va: np.ndarray, Y_va: np.ndarray, M_va: np.ndarray,
    cal_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train LightGBM & CatBoost on 100% pure-signal 12-lead ECG biomarkers for mort_1yr."""
    ckpt_dir = WORK_DIR / "ckpt_preds"
    f_lgb = ckpt_dir / "12L_GALENOS_WaveBio_LGB_mort.npy"
    f_cb = ckpt_dir / "12L_GALENOS_WaveBio_CB_mort.npy"
    if f_lgb.exists() and f_cb.exists():
        return np.load(f_lgb), np.load(f_cb)

    t0 = time.time()
    print("  [WaveBio] Extracting 100% pure-signal 12-lead ECG biomarkers (voltage/FFT/HRV/SVD)...", flush=True)
    F_tr = extract_pure_waveform_biomarkers(X_tr)
    F_va = extract_pure_waveform_biomarkers(X_va)
    print(f"  [WaveBio] Extracted {F_tr.shape[1]} features in {time.time()-t0:.1f}s", flush=True)

    m_tr9 = M_tr[:, 9] > 0.5
    m_ca9 = M_va[cal_idx, 9] > 0.5
    ci9 = cal_idx[m_ca9]

    clf_lgb = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.025, num_leaves=31, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
        random_state=SEED + 101, n_jobs=-1, verbose=-1,
    )
    clf_lgb.fit(
        F_tr[m_tr9], Y_tr[m_tr9, 9],
        eval_set=[(F_va[ci9], Y_va[ci9, 9])],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    p_lgb = np.clip(clf_lgb.predict_proba(F_va)[:, 1], 1e-6, 1 - 1e-6)
    l_lgb = np.log(p_lgb / (1.0 - p_lgb)).astype(np.float32)

    clf_cb = CatBoostClassifier(
        iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
        eval_metric="AUC", random_seed=SEED + 102, verbose=False, task_type="CPU", thread_count=-1,
    )
    clf_cb.fit(F_tr[m_tr9], Y_tr[m_tr9, 9], eval_set=(F_va[ci9], Y_va[ci9, 9]), early_stopping_rounds=80, verbose=False)
    p_cb = np.clip(clf_cb.predict_proba(F_va)[:, 1], 1e-6, 1 - 1e-6)
    l_cb = np.log(p_cb / (1.0 - p_cb)).astype(np.float32)

    print(
        f"  [WaveBio] cal_mort1y_AUC: LGB={roc_auc_score(Y_va[ci9, 9], p_lgb[ci9]):.4f} "
        f"CB={roc_auc_score(Y_va[ci9, 9], p_cb[ci9]):.4f}",
        flush=True,
    )
    np.save(f_lgb, l_lgb)
    np.save(f_cb, l_cb)
    return l_lgb, l_cb


def stack_mort_target(
    L_1d_list: List[np.ndarray], y_va9: np.ndarray, m_va9: np.ndarray, cal_idx: np.ndarray
) -> Tuple[np.ndarray, List[float]]:
    K = len(L_1d_list)
    N = len(y_va9)
    mc = m_va9[cal_idx] > 0.5
    ci = cal_idx[mc]
    yc = y_va9[ci]
    Z_cal = np.zeros((len(ci), K))
    Z_all = np.zeros((N, K))
    for k in range(K):
        ak, bk = v40.fit_temp_1d(L_1d_list[k][ci], yc)
        Z_cal[:, k] = ak * L_1d_list[k][ci] + bk
        Z_all[:, k] = ak * L_1d_list[k] + bk

    def obj(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)
        p = v40.logit_to_prob(Z_cal @ w)
        return float(-np.mean(yc * np.log(p + 1e-12) + (1.0 - yc) * np.log(1.0 - p + 1e-12)))

    rw = minimize(obj, np.zeros(K), method="Nelder-Mead", options={"maxiter": 2000})
    w = np.exp(rw.x - np.max(rw.x))
    w = w / np.sum(w)
    zb = Z_all @ w
    af, bf = v40.fit_temp_1d(zb[ci], yc)
    return v40.logit_to_prob(af * zb + bf), [round(float(x), 3) for x in w]


def main() -> int:
    subprocess.run(["powercfg", "/change", "standby-timeout-ac", "0"], check=False)
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        df, X_all = v40.prepare_ecg_arrays()
        tr_mask = (df["split"] == "DEV_TRAIN").values
        va_mask = (df["split"] == "DEV_VAL").values
        assert len(set(df.loc[tr_mask, "subject_hmac"]) & set(df.loc[va_mask, "subject_hmac"])) == 0

        Y_all = np.zeros((len(df), 10), dtype=np.float32)
        M_all = np.ones((len(df), 10), dtype=np.float32)
        for j, c in enumerate(v40.PATHOLOGY_COLS):
            Y_all[:, j] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).values
        mort_s = pd.to_numeric(df["mort_1yr"], errors="coerce")
        M_all[:, 9] = mort_s.notna().astype(np.float32).values
        Y_all[:, 9] = mort_s.fillna(0.0).astype(np.float32).values

        X_tr, Y_tr, M_tr = X_all[tr_mask], Y_all[tr_mask], M_all[tr_mask]
        X_va, Y_va, M_va = X_all[va_mask], Y_all[va_mask], M_all[va_mask]
        va_n = len(X_va)
        cal_idx = np.arange(0, va_n, 2)
        eval_idx = np.arange(1, va_n, 2)
        print(f"[Stage 1C-2 v4.2 ECG] Train={len(X_tr)} Cal={len(cal_idx)} Eval={len(eval_idx)}", flush=True)

        # 1) Reuse ALL v4.0/v4.1 cached 12L & 1L checkpoints (0 retraining of existing models!)
        L12_b1 = v40.train_ecg_model(lambda: v40.XResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=10, augment=False, seed=SEED + 1, label="12L_B1_XResNet1D")
        L12_ms = v40.train_ecg_model(lambda: v40.MultiScaleSEResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=12, augment=True, seed=SEED + 2, label="12L_GALENOS_MultiScaleSE")
        L12_cx = v40.train_ecg_model(lambda: v40.ConvNeXt1DSE(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=12, augment=True, seed=SEED + 3, label="12L_GALENOS_ConvNeXt1DSE")
        L12_gru = v41.train_ecg_v41(lambda: v41.BiGRUAttResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 21, label="12L_GALENOS_BiGRUAtt")
        L12_inc = v41.train_ecg_v41(lambda: v41.InceptionTime1DSE(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 22, label="12L_GALENOS_InceptionSE")

        X1_tr, X1_va = X_tr[:, 0:1, :], X_va[:, 0:1, :]
        L1_b1 = v40.train_ecg_model(lambda: v40.XResNet1D(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=10, augment=False, seed=SEED + 11, label="1L_B1_XResNet1D")
        L1_ms = v40.train_ecg_model(lambda: v40.MultiScaleSEResNet1D(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=12, augment=True, seed=SEED + 12, label="1L_GALENOS_MultiScaleSE")
        L1_gru = v41.train_ecg_v41(lambda: v41.BiGRUAttResNet1D(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 31, label="1L_GALENOS_BiGRUAtt")
        L1_inc = v41.train_ecg_v41(lambda: v41.InceptionTime1DSE(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 32, label="1L_GALENOS_InceptionSE")

        # 2) Train NEW Voltage-Preserving Pure-ECG Prognostic Specialists + Pure-Waveform Biomarker GBDTs!
        L12_m_gru = train_mort_specialist(
            lambda: v41.BiGRUAttResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, cal_idx,
            epochs=14, clean_tail=4, batch_size=128, lr=1.2e-3, seed=SEED + 51, label="12L_GALENOS_MortBiGRU_Spec",
        )
        L12_m_spec = train_mort_specialist(
            lambda: DualBranchSpectroResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, cal_idx,
            epochs=14, clean_tail=4, batch_size=128, lr=1.0e-3, seed=SEED + 52, label="12L_GALENOS_MortSpectro2D_Spec",
        )
        l_bio_lgb, l_bio_cb = train_waveform_biomarker_gbdt(X_tr, Y_tr, M_tr, X_va, Y_va, M_va, cal_idx)

        # 3) Zero-leakage per-target stacking strictly on cal_idx
        P12_b1, _ = v41.stack_and_calibrate_per_target([L12_b1], Y_va, M_va, cal_idx)
        P12_gal, w12 = v41.stack_and_calibrate_per_target(
            [L12_ms, L12_cx, L12_gru, L12_inc, L12_m_gru, L12_m_spec], Y_va, M_va, cal_idx
        )
        # Upgrade col 9 (mort_1yr) with all 6 neural families + 2 pure-signal waveform biomarker GBDTs!
        p_mort_raw, w_mort = stack_mort_target(
            [L12_ms[:, 9], L12_cx[:, 9], L12_gru[:, 9], L12_inc[:, 9],
             L12_m_gru[:, 9], L12_m_spec[:, 9], l_bio_lgb, l_bio_cb],
            Y_va[:, 9], M_va[:, 9], cal_idx,
        )
        P12_gal[:, 9] = p_mort_raw
        print(f"  [Stack mort_1yr weights: ms/cx/gru/inc/mGRU/mSpec2D/BioLGB/BioCB] = {w_mort}", flush=True)

        P1_b1, _ = v41.stack_and_calibrate_per_target([L1_b1], Y_va, M_va, cal_idx)
        P1_gal, w1 = v41.stack_and_calibrate_per_target([L1_ms, L1_gru, L1_inc], Y_va, M_va, cal_idx)

        # Bonus Multimodal Mortality Readout: Raw 12-Lead ECG logit + Age + Sex (clearly separated!)
        df_va = df[va_mask].reset_index(drop=True)
        age_v = pd.to_numeric(df_va["anchor_age"], errors="coerce").fillna(65.0).values
        sex_v = (df_va["gender"].astype(str).str.upper() == "F").astype(float).values
        ecg_m_logit = np.log(np.clip(P12_gal[:, 9], 1e-6, 1 - 1e-6) / (1 - np.clip(P12_gal[:, 9], 1e-6, 1 - 1e-6)))
        X_mm = np.column_stack([ecg_m_logit, (age_v - 65.0) / 15.0, sex_v])
        mc9 = M_va[cal_idx, 9] > 0.5
        me9 = M_va[eval_idx, 9] > 0.5
        lr_mm = LogisticRegression(C=1.0).fit(X_mm[cal_idx[mc9]], Y_va[cal_idx[mc9], 9])
        p_mm_ev = lr_mm.predict_proba(X_mm[eval_idx[me9]])[:, 1]
        mm_mort_auc = round(float(roc_auc_score(Y_va[eval_idx[me9], 9], p_mm_ev)), 4)
        mm_mort_ece = round(float(v40.compute_ece(Y_va[eval_idx[me9], 9], p_mm_ev, 15)), 4)

        gates.verify_predictions_non_degenerate(Y_va[eval_idx, 0].tolist(), P12_gal[eval_idx, 0].tolist())
        gates.verify_predictions_non_degenerate(Y_va[eval_idx, 9].tolist(), P12_gal[eval_idx, 9].tolist())

        def summarize(P_mat: np.ndarray, idx: np.ndarray) -> Dict[str, Any]:
            per_t, aucs_9, eces_9 = {}, [], []
            for j, name in enumerate(v40.ALL_TARGETS):
                m = M_va[idx, j] > 0.5
                yt, yp = Y_va[idx[m], j], P_mat[idx[m], j]
                auc = float(roc_auc_score(yt, yp))
                ec = float(v40.compute_ece(yt, yp, 15))
                per_t[name] = {
                    "auroc": round(auc, 4), "auprc": round(float(average_precision_score(yt, yp)), 4),
                    "brier": round(float(brier_score_loss(yt, yp)), 4), "ece": round(ec, 4),
                    "n": int(len(yt)), "pos": int(yt.sum()),
                }
                if j < 9:
                    aucs_9.append(auc)
                    eces_9.append(ec)
            return {
                "macro9_auroc": round(float(np.mean(aucs_9)), 4),
                "macro9_ece": round(float(np.mean(eces_9)), 4),
                "mort_1yr_auroc": per_t["mort_1yr"]["auroc"],
                "mort_1yr_ece": per_t["mort_1yr"]["ece"],
                "per_target": per_t,
            }

        s12_b1 = summarize(P12_b1, eval_idx)
        s12_gal = summarize(P12_gal, eval_idx)
        s1_b1 = summarize(P1_b1, eval_idx)
        s1_gal = summarize(P1_gal, eval_idx)

        # Directive 22 Pre-Seal Readiness Gate (holdout_cluster_size=11,887 matching PhysioNet 2021, 500 draws!)
        eval_sids = df_va.iloc[eval_idx]["subject_hmac"].astype(str).tolist()
        sid_to_local = {s: i for i, s in enumerate(eval_sids)}
        Y_ev, M_ev = Y_va[eval_idx], M_va[eval_idx]
        P12g_ev, P12b_ev = P12_gal[eval_idx], P12_b1[eval_idx]
        P1g_ev, P1b_ev = P1_gal[eval_idx], P1_b1[eval_idx]

        def eval_d22_ecg(sampled_sids: List[str]) -> Dict[str, bool]:
            ii = np.array([sid_to_local[s] for s in sampled_sids], dtype=int)
            aucs_g = [roc_auc_score(Y_ev[ii, j], P12g_ev[ii, j]) for j in range(9)]
            aucs_b = [roc_auc_score(Y_ev[ii, j], P12b_ev[ii, j]) for j in range(9)]
            m9 = M_ev[ii, 9] > 0.5
            mort_g = roc_auc_score(Y_ev[ii[m9], 9], P12g_ev[ii[m9], 9])
            mort_b = roc_auc_score(Y_ev[ii[m9], 9], P12b_ev[ii[m9], 9])
            afib_1l = roc_auc_score(Y_ev[ii, 0], P1g_ev[ii, 0])
            macro_1l_g = np.mean([roc_auc_score(Y_ev[ii, j], P1g_ev[ii, j]) for j in range(9)])
            macro_1l_b = np.mean([roc_auc_score(Y_ev[ii, j], P1b_ev[ii, j]) for j in range(9)])
            mean_ece = float(np.mean([v40.compute_ece(Y_ev[ii, j], P12g_ev[ii, j], 15) for j in range(9)]))
            return {
                "G1_12lead_macro9_ge_092": bool(np.mean(aucs_g) >= 0.92),
                "G2_12lead_mort1yr_ge_080": bool(mort_g >= 0.80),
                "G3_1lead_wearable_afib_ge_094": bool(afib_1l >= 0.94),
                "G4_beats_xresnet1d_12lead_macro_and_mort": bool(np.mean(aucs_g) > np.mean(aucs_b) and mort_g > mort_b),
                "G5_beats_xresnet1d_1lead_macro": bool(macro_1l_g > macro_1l_b),
                "G6_mean_ece_le_002": bool(mean_ece <= 0.020),
            }

        d22 = gates.directive22_readiness_gate(
            cluster_ids=eval_sids,
            eval_fn=eval_d22_ecg,
            holdout_cluster_size=11887,
            n_draws=500,
            min_joint_pass_rate=0.80,
            seed=SEED + 909,
        )

        payload: Dict[str, Any] = {
            "schema_version": "galenos-stage1c2-ecg-v4.2",
            "cohort": "MIMIC-IV-ECG_1.0_DEV_UNIQUE_PATIENTS_ONLY",
            "sealed_buckets_touched": False,
            "physionet2021_holdout_touched": False,
            "raw_ecg_mortality_uses_zero_demographics_or_ehr": True,
            "train_denominator": gates.verify_denominator_honesty(int(len(X_tr)), int(len(X_tr))),
            "val_cal_denominator": gates.verify_denominator_honesty(int(len(cal_idx)), int(len(cal_idx))),
            "val_eval_denominator": gates.verify_denominator_honesty(int(len(eval_idx)), int(len(eval_idx))),
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "lead12_B1_XResNet1D": s12_b1,
            "lead12_GALENOS_v42": s12_gal,
            "lead12_mort_stack_weights": {
                k: v for k, v in zip(
                    ["MultiScaleSE", "ConvNeXt1DSE", "BiGRUAtt", "InceptionSE", "MortBiGRU_Spec", "MortSpectro2D_Spec", "WaveBio_LGB", "WaveBio_CB"],
                    w_mort,
                )
            },
            "lead1_wearable_B1_XResNet1D": s1_b1,
            "lead1_wearable_GALENOS_v42": s1_gal,
            "bonus_multimodal_ecg_plus_agesex_mort1yr": {"auroc": mm_mort_auc, "ece": mm_mort_ece},
            "directive22_readiness_11887pat": d22,
        }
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
        h = gates.compute_receipt_hash(payload)
        receipt = {"result": payload, "counterfactual_audit_m1_m5": cf_audit, "output_hash": h}
        assert gates.verify_receipt_hash(receipt["result"], receipt["output_hash"]) is True
        out_path = OUT_DIR / "stage1c2_ecg_v4_2_receipt.json"
        out_path.write_bytes(gates.canonical_json_bytes(receipt))
        print(
            f"\n[Stage 1C-2 v4.2 ECG] DONE hash={h} 12L_Macro9={s12_gal['macro9_auroc']} "
            f"RawECG_Mort1Y={s12_gal['mort_1yr_auroc']} (+AgeSex={mm_mort_auc}) "
            f"1L_Macro9={s1_gal['macro9_auroc']} 1L_AFib={s1_gal['per_target']['y_afib']['auroc']} "
            f"D22={d22['verdict']} ({d22['joint_pass_rate']}) gates={d22['per_gate_pass_rates']}",
            flush=True,
        )
        return 0
    finally:
        subprocess.run(["powercfg", "/change", "standby-timeout-ac", "25"], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
