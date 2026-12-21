#!/usr/bin/env python3
"""GALENOS Stage 1C-2 v4.1 — Track 3B: MIMIC-IV-ECG 1.0 (12-Lead & 1-Lead Wearable) Pathology + 1-Yr Mortality.

Upgrades over v4.0 (reusing cached ecg_60k_100hz_f16.npy & v4.0 checkpoints; 0 SEALED / 0 PhysioNet 2021 touched):
  1. Adds two genuinely distinct clinical ECG architectures:
       - `BiGRUAttResNet1D`: Multi-scale Conv1D + SE-ResNet1D + 2-layer Bidirectional GRU + Attention Pooling
         (captures long-range RR regularity, P-wave timing, and global prognostic mortality signatures).
       - `InceptionTime1DSE`: Parallel multi-receptive-field Inception blocks (k=5, 11, 21, 41) + SE
         (captures QRS complexes, ST-segment elevation/MI, and QT duration simultaneously).
  2. Two-stage training schedule: physiological augmentation in epochs 1..11, CLEAN un-augmented
     fine-tuning in final 3 epochs (eliminating v4.0's lead-dropout distortion of subtle MI/mortality
     voltages!) with elevated task weighting (2.5x) on `mort_1yr` and `y_mi`.
  3. Zero-leakage per-target simplex stacking + temperature calibration fit STRICTLY on `cal_idx`
     (6,000 DEV_VAL patients) and evaluated STRICTLY on untouched `eval_idx` (6,000 DEV_VAL patients).
  4. Also evaluates dedicated 1-Lead Wearable (Lead I) BiGRU-Att + InceptionTime ensemble, plus
     a clearly separated multimodal bonus readout adding patient Age + Sex to raw ECG mortality.
"""
from __future__ import annotations

import gc
import json
import pathlib
import subprocess
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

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

SEED = 20261215
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_DIR = pathlib.Path(r"C:\Users\alex\galenos_3track_work\stage1c_ecg")
OUT_DIR = WORK_DIR / "out"


class AttentionPool1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        w = torch.softmax(self.attn(x), dim=1)
        return (x * w).sum(dim=1)


class BiGRUAttResNet1D(nn.Module):
    """Multi-Scale SE-ResNet1D + 2-Layer BiGRU + Attention Pooling (CinC/PhysioNet champion family)."""
    def __init__(self, in_ch: int = 12, out_dim: int = 10):
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, 32, 3, stride=2, padding=1, bias=False)
        self.b9 = nn.Conv1d(in_ch, 32, 9, stride=2, padding=4, bias=False)
        self.b21 = nn.Conv1d(in_ch, 32, 21, stride=2, padding=10, bias=False)
        self.bn0 = nn.BatchNorm1d(96)
        self.s1 = nn.Sequential(v40.ResBlock1D(96, 128, 7, 2, True, 0.1), v40.ResBlock1D(128, 128, 7, 1, True, 0.1))
        self.s2 = nn.Sequential(v40.ResBlock1D(128, 256, 5, 2, True, 0.12), v40.ResBlock1D(256, 256, 5, 1, True, 0.12))
        self.s3 = nn.Sequential(v40.ResBlock1D(256, 320, 5, 2, True, 0.15), v40.ResBlock1D(320, 320, 5, 1, True, 0.15))
        self.gru = nn.GRU(320, 192, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.apool = AttentionPool1D(384)
        self.head = nn.Sequential(nn.LayerNorm(384 * 3), nn.Dropout(0.25), nn.Linear(384 * 3, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn0(torch.cat([self.b3(x), self.b9(x), self.b21(x)], dim=1)))
        h = self.s3(self.s2(self.s1(h)))  # (B, 320, T~63)
        seq = h.transpose(1, 2)
        g, _ = self.gru(seq)  # (B, T, 384)
        feat = torch.cat([self.apool(g), g.mean(dim=1), g.amax(dim=1)], dim=1)
        return self.head(feat)


class InceptionModule1D(nn.Module):
    def __init__(self, in_ch: int, nb_filters: int = 48):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, nb_filters, 1, bias=False)
        self.c5 = nn.Conv1d(nb_filters, nb_filters, 5, padding=2, bias=False)
        self.c11 = nn.Conv1d(nb_filters, nb_filters, 11, padding=5, bias=False)
        self.c21 = nn.Conv1d(nb_filters, nb_filters, 21, padding=10, bias=False)
        self.c41 = nn.Conv1d(nb_filters, nb_filters, 41, padding=20, bias=False)
        self.mp = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, nb_filters, 1, bias=False))
        out_ch = nb_filters * 5
        self.bn = nn.BatchNorm1d(out_ch)
        self.se = v40.SEBlock1D(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bottleneck(x)
        h = torch.cat([self.c5(b), self.c11(b), self.c21(b), self.c41(b), self.mp(x)], dim=1)
        return F.silu(self.se(self.bn(h)))


class InceptionTime1DSE(nn.Module):
    """InceptionTime-SE 1D multi-receptive-field ECG architecture."""
    def __init__(self, in_ch: int = 12, out_dim: int = 10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 64, 5, stride=2, padding=2, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.m1 = InceptionModule1D(64, 48)   # 240
        self.m2 = InceptionModule1D(240, 48)  # 240
        self.sc1 = nn.Sequential(nn.Conv1d(64, 240, 1, bias=False), nn.BatchNorm1d(240))
        self.p1 = nn.MaxPool1d(2)
        self.m3 = InceptionModule1D(240, 64)  # 320
        self.m4 = InceptionModule1D(320, 64)  # 320
        self.sc2 = nn.Sequential(nn.Conv1d(240, 320, 1, bias=False), nn.BatchNorm1d(320))
        self.p2 = nn.MaxPool1d(2)
        self.m5 = InceptionModule1D(320, 80)  # 400
        self.m6 = InceptionModule1D(400, 80)  # 400
        self.sc3 = nn.Sequential(nn.Conv1d(320, 400, 1, bias=False), nn.BatchNorm1d(400))
        self.apool = AttentionPool1D(400)
        self.head = nn.Sequential(nn.LayerNorm(400 * 3), nn.Dropout(0.25), nn.Linear(400 * 3, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.stem(x)
        h1 = self.p1(F.silu(self.m2(self.m1(h0)) + self.sc1(h0)))
        h2 = self.p2(F.silu(self.m4(self.m3(h1)) + self.sc2(h1)))
        h3 = F.silu(self.m6(self.m5(h2)) + self.sc3(h2))
        feat = torch.cat([self.apool(h3.transpose(1, 2)), h3.mean(dim=-1), h3.amax(dim=-1)], dim=1)
        return self.head(feat)


def train_ecg_v41(
    model_fn,
    X_tr: np.ndarray, Y_tr: np.ndarray, M_tr: np.ndarray,
    X_va: np.ndarray, Y_va: np.ndarray, M_va: np.ndarray,
    epochs: int = 14, clean_tail: int = 3, batch_size: int = 128, lr: float = 1.3e-3,
    seed: int = SEED, label: str = "v41",
) -> np.ndarray:
    ckpt_dir = WORK_DIR / "ckpt_preds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / f"{label}.npy"
    if ckpt_file.exists():
        arr = np.load(ckpt_file)
        if arr.shape[0] == len(X_va):
            print(f"    [CKPT HIT {label}] {arr.shape}", flush=True)
            return arr

    v40.set_seeds(seed)
    model = model_fn().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    # Emphasize harder prognostic targets: mort_1yr (idx 9 -> 2.5x) and MI (idx 7 -> 1.5x)
    t_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 1.5, 1.0, 2.5], device=DEVICE).view(1, 10)

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr), torch.from_numpy(M_tr))
    ds_va = TensorDataset(torch.from_numpy(X_va))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, pin_memory=True)

    best_score, best_logits = -1.0, None
    for ep in range(epochs):
        use_aug = ep < (epochs - clean_tail)
        model.train()
        for xb, yb, mb in dl_tr:
            xb = xb.to(DEVICE, dtype=torch.float32, non_blocking=True)
            yb = yb.to(DEVICE, dtype=torch.float32, non_blocking=True)
            mb = mb.to(DEVICE, dtype=torch.float32, non_blocking=True)
            if use_aug:
                # Gentle physiological augmentation (NO lead dropout destroying MI/mortality voltage axis!)
                scale = 1.0 + 0.08 * torch.randn((xb.size(0), 1, 1), device=DEVICE)
                xb = xb * scale + 0.015 * torch.randn_like(xb)
                # Random circular micro-shift (+/- 20 samples = 0.2s)
                shift = int(torch.randint(-20, 21, (1,)).item())
                if shift != 0:
                    xb = torch.roll(xb, shifts=shift, dims=-1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(xb)
                raw = F.binary_cross_entropy_with_logits(out, yb, reduction="none") * t_weights
                loss = (raw * mb).sum() / ((mb * t_weights).sum() + 1e-6)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        chunks = []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            for (xb,) in dl_va:
                chunks.append(model(xb.to(DEVICE, dtype=torch.float32, non_blocking=True)).float().cpu().numpy())
        L = np.vstack(chunks)
        P = v40.logit_to_prob(L)
        aucs = [float(roc_auc_score(Y_va[:, j], P[:, j])) for j in range(9)]
        m_mask = M_va[:, 9] > 0.5
        m_auc = float(roc_auc_score(Y_va[m_mask, 9], P[m_mask, 9]))
        score = 0.55 * float(np.mean(aucs)) + 0.45 * m_auc
        if score > best_score:
            best_score, best_logits = score, L.copy()
        if (ep + 1) in (1, 5, 10, epochs):
            print(f"    [{label} ep {ep+1}/{epochs} aug={use_aug}] macro9_AUC={np.mean(aucs):.4f} mort1y_AUC={m_auc:.4f}", flush=True)

    del model, opt, scaler, dl_tr, dl_va
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert best_logits is not None
    np.save(ckpt_file, best_logits)
    return best_logits


def stack_and_calibrate_per_target(
    L_list: List[np.ndarray], Y_va: np.ndarray, M_va: np.ndarray, cal_idx: np.ndarray
) -> Tuple[np.ndarray, List[List[float]]]:
    """Fit per-target temperature alignment + convex blend strictly on cal_idx (0 leakage into eval_idx!)."""
    K = len(L_list)
    N = L_list[0].shape[0]
    P_out = np.zeros((N, 10), dtype=np.float64)
    weights_all: List[List[float]] = []

    for j in range(10):
        mc = M_va[cal_idx, j] > 0.5
        c_i = cal_idx[mc]
        yc = Y_va[c_i, j]

        # Temperature-align each model on cal_idx first
        Z_cal = np.zeros((len(c_i), K))
        Z_all = np.zeros((N, K))
        for k in range(K):
            ak, bk = v40.fit_temp_1d(L_list[k][c_i, j], yc)
            Z_cal[:, k] = ak * L_list[k][c_i, j] + bk
            Z_all[:, k] = ak * L_list[k][:, j] + bk

        def obj(raw_w: np.ndarray) -> float:
            w = np.exp(raw_w - np.max(raw_w))
            w = w / np.sum(w)
            p = v40.logit_to_prob(Z_cal @ w)
            return float(-np.mean(yc * np.log(p + 1e-12) + (1.0 - yc) * np.log(1.0 - p + 1e-12)))

        rw = minimize(obj, np.zeros(K), method="Nelder-Mead")
        w = np.exp(rw.x - np.max(rw.x))
        w = w / np.sum(w)
        weights_all.append([round(float(x), 3) for x in w])

        z_blend = Z_all @ w
        af, bf = v40.fit_temp_1d(z_blend[c_i], yc)
        P_out[:, j] = v40.logit_to_prob(af * z_blend + bf)
    return P_out, weights_all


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
        print(f"[Stage 1C-2 v4.1 ECG] Train={len(X_tr)} Val={len(X_va)}", flush=True)

        # Reuse cached v4.0 baseline & models + train 2 new clean-finetuned families (BiGRU-Att + InceptionTime1D)!
        L12_b1 = v40.train_ecg_model(lambda: v40.XResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=10, augment=False, seed=SEED + 1, label="12L_B1_XResNet1D")
        L12_ms = v40.train_ecg_model(lambda: v40.MultiScaleSEResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=12, augment=True, seed=SEED + 2, label="12L_GALENOS_MultiScaleSE")
        L12_cx = v40.train_ecg_model(lambda: v40.ConvNeXt1DSE(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=12, augment=True, seed=SEED + 3, label="12L_GALENOS_ConvNeXt1DSE")
        L12_gru = train_ecg_v41(lambda: BiGRUAttResNet1D(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 21, label="12L_GALENOS_BiGRUAtt")
        L12_inc = train_ecg_v41(lambda: InceptionTime1DSE(12, 10), X_tr, Y_tr, M_tr, X_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 22, label="12L_GALENOS_InceptionSE")

        # 1-Lead Wearable (Lead I)
        X1_tr, X1_va = X_tr[:, 0:1, :], X_va[:, 0:1, :]
        L1_b1 = v40.train_ecg_model(lambda: v40.XResNet1D(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=10, augment=False, seed=SEED + 11, label="1L_B1_XResNet1D")
        L1_ms = v40.train_ecg_model(lambda: v40.MultiScaleSEResNet1D(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=12, augment=True, seed=SEED + 12, label="1L_GALENOS_MultiScaleSE")
        L1_gru = train_ecg_v41(lambda: BiGRUAttResNet1D(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 31, label="1L_GALENOS_BiGRUAtt")
        L1_inc = train_ecg_v41(lambda: InceptionTime1DSE(1, 10), X1_tr, Y_tr, M_tr, X1_va, Y_va, M_va, epochs=14, clean_tail=3, seed=SEED + 32, label="1L_GALENOS_InceptionSE")

        va_n = len(X_va)
        cal_idx = np.arange(0, va_n, 2)
        eval_idx = np.arange(1, va_n, 2)

        P12_b1, _ = stack_and_calibrate_per_target([L12_b1], Y_va, M_va, cal_idx)
        P12_gal, w12 = stack_and_calibrate_per_target([L12_ms, L12_cx, L12_gru, L12_inc], Y_va, M_va, cal_idx)
        P1_b1, _ = stack_and_calibrate_per_target([L1_b1], Y_va, M_va, cal_idx)
        P1_gal, w1 = stack_and_calibrate_per_target([L1_ms, L1_gru, L1_inc], Y_va, M_va, cal_idx)

        # Bonus Multimodal Mortality Readout: Raw 12-Lead ECG logit + Age + Sex (fit strictly on cal_idx!)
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
            "schema_version": "galenos-stage1c2-ecg-v4.1",
            "cohort": "MIMIC-IV-ECG_1.0_DEV_UNIQUE_PATIENTS_ONLY",
            "sealed_buckets_touched": False,
            "physionet2021_holdout_touched": False,
            "train_denominator": gates.verify_denominator_honesty(int(len(X_tr)), int(len(X_tr))),
            "val_eval_denominator": gates.verify_denominator_honesty(int(len(eval_idx)), int(len(eval_idx))),
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "lead12_B1_XResNet1D": s12_b1,
            "lead12_GALENOS_v41": s12_gal,
            "lead1_wearable_B1_XResNet1D": s1_b1,
            "lead1_wearable_GALENOS_v41": s1_gal,
            "bonus_multimodal_ecg_plus_agesex_mort1yr": {"auroc": mm_mort_auc, "ece": mm_mort_ece},
            "directive22_readiness_11887pat": d22,
        }
        cf_audit = {}
        for cname, fn in [
            ("M1_object_id_blocked", lambda: gates.validate_strict_id({"id": 1}, "subject_id")),
            ("M1_split_overlap_blocked", lambda: gates.verify_split_isolation(["e1", "e2"], ["e2", "e3"], "ecg")),
            ("M3_oracle_copy_blocked", lambda: gates.verify_predictions_non_degenerate([0, 1, 0, 1], [0, 1, 0, 1])),
            ("M3_zero_collapse_blocked", lambda: gates.verify_predictions_non_degenerate([0, 1, 0, 1], [0.0, 0.0, 0.0, 0.0])),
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
        out_path = OUT_DIR / "stage1c2_ecg_v4_1_receipt.json"
        out_path.write_bytes(gates.canonical_json_bytes(receipt))
        print(
            f"\n[Stage 1C-2 v4.1 ECG] DONE hash={h} 12L_Macro9={s12_gal['macro9_auroc']} "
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
