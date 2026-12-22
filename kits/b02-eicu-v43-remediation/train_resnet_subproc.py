#!/usr/bin/env python3
"""Isolated PyTorch TabularResNet fold trainer for GALENOS B02 eICU v43.1.

Runs in a dedicated subprocess so PyTorch's bundled OpenMP runtime never collides with
LightGBM/XGBoost's Homebrew libomp on macOS Apple Silicon (prevents libomp futex deadlock).
"""
from __future__ import annotations

import argparse
import pathlib
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.net(x)


class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, n_blocks: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npz", type=pathlib.Path, required=True)
    ap.add_argument("--out-npz", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.set_num_threads(6)

    data = np.load(args.in_npz)
    X_tr_raw = data["X_tr"]
    y_tr = data["y_tr"].astype(np.float32)
    X_vf_raw = data["X_vf"]
    y_vf = data["y_vf"].astype(np.int8)
    X_va_raw = data["X_va"]
    X_ex_raw = data["X_ex"]

    imp = SimpleImputer(strategy="median")
    sc = RobustScaler(quantile_range=(5.0, 95.0))
    Xtr = np.clip(sc.fit_transform(imp.fit_transform(X_tr_raw)), -8.0, 8.0).astype(np.float32)
    Xvf = np.clip(sc.transform(imp.transform(X_vf_raw)), -8.0, 8.0).astype(np.float32)
    Xva = np.clip(sc.transform(imp.transform(X_va_raw)), -8.0, 8.0).astype(np.float32)
    Xex = np.clip(sc.transform(imp.transform(X_ex_raw)), -8.0, 8.0).astype(np.float32)

    model = TabularResNet(Xtr.shape[1], hidden=256, n_blocks=3, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(y_tr)
    Xvf_t = torch.from_numpy(Xvf).to(device)

    best_auc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    n = len(y_tr)
    rng = np.random.default_rng(args.seed)

    for _ in range(args.epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, args.batch_size):
            bidx = perm[s:s + args.batch_size]
            xb = Xtr_t[bidx].to(device)
            yb = ytr_t[bidx].to(device)
            xb = xb + 0.03 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(Xvf_t)).cpu().numpy()
        auc = float(roc_auc_score(y_vf, vp))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("TabularResNet produced no valid state")
    model.load_state_dict(best_state)
    model.eval()

    def _pred(arr: np.ndarray) -> np.ndarray:
        chunks = []
        with torch.no_grad():
            for s in range(0, len(arr), 4096):
                chunks.append(torch.sigmoid(model(torch.from_numpy(arr[s:s + 4096]).to(device))).cpu().numpy())
        return np.concatenate(chunks).astype(np.float64)

    np.savez(args.out_npz, p_vf=_pred(Xvf), p_va=_pred(Xva), p_ex=_pred(Xex))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
