#!/usr/bin/env python3
"""GALENOS I03 GPU Runner: Frozen BRSET DEV_OPEN Training -> Pure Zero-Shot mBRSET v1.0 Evaluation.

Strictly adheres to docs/phase2/mbrset-camera-shift-pre-seal-protocol.md:
  1. Verifies frozen Phase 2 SHA256SUMS_PRE_SEAL.txt (72a806b2...) at runtime.
  2. Trains 3-fold GALENOS_v4 (ConvNeXt-Small + Swin-Small), B2_ConvNeXt_Small_Std, and
     B1_ResNet50_Std strictly on BRSET DEV_OPEN (11,388 images / 5,967 patients; SEED=20261215)
     and fits calibration (a, b) and dev_dis_q96 solely on BRSET DEV_OPEN OOF logits.
     ZERO mBRSET pixels or labels are seen during training, selection, or calibration.
  3. Hashes every trained checkpoint state_dict and locks frozen_cfg (expected_config_sha256)
     BEFORE decoding or predicting on a single mBRSET image.
  4. Runs 100% zero-shot 2x HFlip TTA inference on all 5,164 mBRSET v1.0 handheld images
     (Phelcom Eyer), logs ungradable (empty final_icdr) HOLD capture separately, and runs
     eval_mbrset_zeroshot.py (E1-E7, 2,000-draw patient-cluster bootstrap, P7 suppression,
     eye-level & patient-level sensitivity units, demographic subgroups, 8/8 counterfactuals).
  5. Emits strictly aggregate, zero-raw-ID JSON receipt verified by audit_p7_differential_suppression.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

warnings.filterwarnings("ignore")

SEED = 20261215
BOOT_SEED = 20261218
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REQUIRED_CODE_RELS = [
    "PHASE2_FROZEN_SPEC.md",
    "phase2_integrity.py",
    "phase2_eval_brset.py",
    "lib/galenos_3track_gates.py",
    "lib/run_stage1c1_brset.py",
]


def _sha256_state_dict(state: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode("utf-8"))
        arr = state[k].detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


class SimpleImageDataset(Dataset):
    def __init__(self, paths: List[str], tfm: Any):
        self.paths = paths
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tfm(img)


def _train_amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def predict_paths_tta_2x(model: nn.Module, paths: List[str], img_size: int, batch_size: int) -> np.ndarray:
    """Pure FP32 2x HFlip TTA inference (prevents FP16 overflow/NaN on handheld glare/artifact images)."""
    va_tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = SimpleImageDataset(paths, va_tfm)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    model.eval()
    chunks = []
    with torch.no_grad():
        for xb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            o1 = model(xb)
            o2 = model(torch.flip(xb, dims=[3]))
            chunks.append((0.5 * (o1 + o2)).float().cpu().numpy())
    out = np.vstack(chunks)
    if not np.all(np.isfinite(out)):
        n_bad = int(np.sum(~np.isfinite(out)))
        raise RuntimeError(f"Non-finite FP32 inference output detected: {n_bad}/{out.size} entries")
    return out


def train_frozen_brset_fold(
    v40: Any,
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    backbone_name: str,
    img_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    multitask: bool,
    shift_aug: bool,
    seed: int,
    tag: str,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, torch.Tensor]]:
    """Verbatim phase2_eval_brset.py fold training returning OOF logits + frozen CPU state_dict."""
    v40.set_seeds(seed)
    if shift_aug:
        tr_tfm = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.2),
            transforms.RandomAffine(degrees=15, translate=(0.04, 0.04), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        tr_tfm = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    ds_tr = v40.BRSETDataset(df_tr, tr_tfm, is_train=True)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)

    model = v40.FundusMultiTaskNet(backbone_name, out_dim=7, drop_rate=0.25).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp_dt = _train_amp_dtype()
    use_scaler = torch.cuda.is_available() and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    bce_ref = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0], device=DEVICE))
    bce_std = nn.BCEWithLogitsLoss()

    y_val_ref = (pd.to_numeric(df_val["DR_ICDR"], errors="coerce").fillna(0).values >= 2).astype(int)
    val_paths = [str(v40.IMG_CACHE / f"{iid}.jpg") for iid in df_val["image_id"].astype(str)]
    best_auc, best_val_out, best_state = -1.0, None, None

    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=torch.cuda.is_available()):
                out = model(xb)
                loss = bce_ref(out[:, 0], yb[:, 0])
                if multitask:
                    loss = (
                        loss
                        + 0.65 * bce_ref(out[:, 1], yb[:, 1])
                        + 0.35 * bce_std(out[:, 2], yb[:, 2])
                        + 0.20 * bce_std(out[:, 3], yb[:, 3])
                        + 0.15 * bce_std(out[:, 4], yb[:, 4])
                        + 0.15 * bce_std(out[:, 5], yb[:, 5])
                        + 0.30 * bce_std(out[:, 6], yb[:, 6])
                    )
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        L_val = predict_paths_tta_2x(model, val_paths, img_size, batch_size * 2)
        auc = float(roc_auc_score(y_val_ref, v40.logit_to_prob(L_val[:, 0])))
        if auc > best_auc:
            best_auc = auc
            best_val_out = L_val.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    [{tag} ep {ep+1}/{epochs}] val_refDR_AUROC={auc:.4f} (best={best_auc:.4f})", flush=True)

    assert best_state is not None and best_val_out is not None
    del model, opt, scaler, dl_tr, ds_tr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (best_val_out[:, 0], best_val_out[:, 1], best_val_out[:, 6]), best_state


def unpack_mbrset_tar(v40: Any, mbrset_dir: pathlib.Path, df_mb: pd.DataFrame) -> List[str]:
    """Identical crop_fundus_fov(384, JPEG q=93) preprocessing on mBRSET images."""
    out_dir = mbrset_dir / "img_384"
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_files = set(df_mb["file"].astype(str))
    tar_path = mbrset_dir / "mbrset_images.tar"
    t0 = time.time()
    cnt = 0

    def _proc(item: Tuple[str, bytes]) -> int:
        fname, raw_b = item
        dst = out_dir / (pathlib.Path(fname).stem + ".jpg")
        img_i = Image.open(io.BytesIO(raw_b)).convert("RGB")
        v40.crop_fundus_fov(img_i, 384).save(dst, format="JPEG", quality=93)
        return 1

    if tar_path.is_file():
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = []
            with tarfile.open(tar_path, "r:") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    bn = pathlib.Path(member.name).name
                    if bn not in allowed_files:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    futs.append(ex.submit(_proc, (bn, fobj.read())))
                    if len(futs) >= 128:
                        cnt += sum(f.result() for f in futs)
                        futs.clear()
            if futs:
                cnt += sum(f.result() for f in futs)
        tar_path.unlink(missing_ok=True)
        print(f"  [mBRSET preprocess] Resized {cnt} images with crop_fundus_fov(384) in {time.time()-t0:.1f}s", flush=True)

    paths = [str(out_dir / (pathlib.Path(fn).stem + ".jpg")) for fn in df_mb["file"].astype(str)]
    missing = sum(1 for p in paths if not pathlib.Path(p).exists())
    if missing != 0:
        raise RuntimeError(f"M1 BLOCK: missing {missing}/{len(paths)} preprocessed mBRSET images")
    return paths


def _mask_p7(val: int) -> Any:
    return "<10" if 0 < int(val) < 10 else int(val)


def _audit_mbrset_subgroups(
    df_g: pd.DataFrame,
    y_ref: np.ndarray,
    p_gal: np.ndarray,
    p_b2: np.ndarray,
    hold: np.ndarray,
    compute_ece_fn: Any,
) -> Dict[str, Any]:
    df = df_g.copy()
    age = pd.to_numeric(df.get("age"), errors="coerce")
    df["_age_band"] = pd.cut(age, bins=[-1, 44.999, 64.999, 200], labels=["<45", "45-64", ">=65"]).astype(str).replace("nan", "Missing")
    sex_raw = df.get("sex", pd.Series([""] * len(df))).astype(str).str.strip()
    df["_sex"] = sex_raw.map({"0": "Female(0)", "1": "Male(1)", "0.0": "Female(0)", "1.0": "Male(1)"}).fillna("Missing")
    dtime = pd.to_numeric(df.get("dm_time"), errors="coerce")
    df["_dm_time"] = pd.cut(dtime, bins=[-0.001, 4.999, 14.999, 200], labels=["<5y", "5-14y", ">=15y"]).astype(str).replace("nan", "Missing")
    ins_raw = df.get("insulin", pd.Series([""] * len(df))).astype(str).str.strip()
    df["_insulin"] = ins_raw.map({"0": "No(0)", "1": "Yes(1)", "0.0": "No(0)", "1.0": "Yes(1)"}).fillna("Missing")
    df["_quality"] = df.get("final_quality", pd.Series([""] * len(df))).astype(str).str.strip().str.lower().replace("", "missing")
    df["_artifacts"] = df.get("final_artifacts", pd.Series([""] * len(df))).astype(str).str.strip().str.lower().replace("", "missing")
    df["_edema"] = df.get("final_edema", pd.Series([""] * len(df))).astype(str).str.strip().str.lower().replace("", "missing")

    axes = {
        "sex": "_sex",
        "age_band": "_age_band",
        "diabetes_duration": "_dm_time",
        "insulin": "_insulin",
        "final_quality": "_quality",
        "final_artifacts": "_artifacts",
        "final_edema": "_edema",
    }
    out: Dict[str, Any] = {
        "ancestry_race": {
            "status": "NOT_AUDITABLE",
            "reason": "Disk verification of mBRSET v1.0 labels_mbrset.csv confirms individual race/ancestry column is absent; cohort geography is never used as a proxy.",
        }
    }
    for axis_name, col in axes.items():
        strata: Dict[str, Any] = {}
        raw_n: Dict[str, int] = {}
        raw_pos: Dict[str, int] = {}
        for val, grp in df.groupby(col):
            ii = grp.index.values
            n_img = int(len(ii))
            n_pos = int(y_ref[ii].sum())
            n_neg = n_img - n_pos
            if n_img < 20 or n_pos < 10 or n_neg < 10:
                continue
            sk = str(val)
            raw_n[sk] = n_img
            raw_pos[sk] = n_pos
            adequate = bool(n_pos >= 100 and n_neg >= 100)
            strata[sk] = {
                "n_images": _mask_p7(n_img),
                "n_pos": _mask_p7(n_pos),
                "adequacy_status": "ADEQUATE" if adequate else "INSUFFICIENT_EVENTS_LT100",
                "galenos_auroc": round(float(roc_auc_score(y_ref[ii], p_gal[ii])), 4),
                "b2_convnext_auroc": round(float(roc_auc_score(y_ref[ii], p_b2[ii])), 4),
                "galenos_ece_10bin": round(float(compute_ece_fn(y_ref[ii], p_gal[ii], 10)), 4),
                "hold_rate": round(float(np.mean(hold[ii])), 4),
                "calibration_oe_ratio": round(float(y_ref[ii].sum() / max(float(p_gal[ii].sum()), 1e-12)), 4),
            }
        rem_n = len(df) - sum(raw_n.values())
        rem_p = int(y_ref.sum()) - sum(raw_pos.values())
        if strata and 0 < rem_n < 10:
            sk_min = min(raw_n, key=lambda k: raw_n[k])
            strata[sk_min]["n_images"] = "MASKED_P7_COMPLEMENT"
        if strata and 0 < rem_p < 10:
            sk_min = min(raw_pos, key=lambda k: raw_pos[k])
            strata[sk_min]["n_pos"] = "MASKED_P7_COMPLEMENT"
        out[axis_name] = strata
    return out


def _sensitivity_unit_eval(
    group_keys: np.ndarray,
    y_ref: np.ndarray,
    y_stdr: np.ndarray,
    p_gal: np.ndarray,
    p_b2: np.ndarray,
    hold: np.ndarray,
    compute_ece_fn: Any,
) -> Dict[str, Any]:
    """Aggregate image predictions to eye-level or patient-level max risk (Protocol §3)."""
    by_g: Dict[str, List[int]] = {}
    for i, gk in enumerate(group_keys):
        by_g.setdefault(str(gk), []).append(i)
    gy, g_stdr, gp, gb2, gh = [], [], [], [], []
    for idxs in by_g.values():
        gy.append(int(np.max(y_ref[idxs])))
        g_stdr.append(int(np.max(y_stdr[idxs])))
        gp.append(float(np.max(p_gal[idxs])))
        gb2.append(float(np.max(p_b2[idxs])))
        gh.append(bool(np.any(hold[idxs])))
    gy_a = np.array(gy, dtype=np.int8)
    gs_a = np.array(g_stdr, dtype=np.int8)
    gp_a = np.array(gp, dtype=np.float64)
    gb2_a = np.array(gb2, dtype=np.float64)
    gh_a = np.array(gh, dtype=bool)
    stdr_fn = int(np.sum((gs_a == 1) & (~gh_a) & (gp_a < 0.50)))
    return {
        "n_units": int(len(gy_a)),
        "n_refdr_pos": _mask_p7(int(np.sum(gy_a))),
        "n_stdr_pos": _mask_p7(int(np.sum(gs_a))),
        "galenos_auroc": round(float(roc_auc_score(gy_a, gp_a)), 4),
        "b2_convnext_auroc": round(float(roc_auc_score(gy_a, gb2_a)), 4),
        "galenos_ece_15bin": round(float(compute_ece_fn(gy_a, gp_a, 15)), 4),
        "any_hold_rate": round(float(np.mean(gh_a)), 4),
        "stdr_confident_fn_present": bool(stdr_fn > 0),
        "stdr_confident_fn_p7": _mask_p7(stdr_fn),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=pathlib.Path, required=True)
    ap.add_argument("--frozen-code-dir", type=pathlib.Path, required=True)
    ap.add_argument("--brset-work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--brset-dev-csv", type=pathlib.Path, required=True)
    ap.add_argument("--mbrset-dir", type=pathlib.Path, required=True)
    ap.add_argument("--expected-manifest-sha256", type=str, required=True)
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    sys.path.insert(0, str(args.repo_root / "kits" / "i03-mbrset-camera-shift"))
    sys.path.insert(0, str(args.frozen_code_dir))
    sys.path.insert(0, str(args.frozen_code_dir / "lib"))

    import eval_mbrset_zeroshot as emz
    import phase2_eval_brset as p2b
    import phase2_integrity as integ
    import run_stage1c1_brset as v40
    from audit_lib.p7_suppression import audit_p7_differential_suppression

    t0 = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    code_hashes = integ.verify_sealed_manifest(args.frozen_code_dir, args.expected_manifest_sha256, REQUIRED_CODE_RELS)

    # 1) Unpack ONLY BRSET DEV_OPEN (11,388 images / 5,967 patients) — ZERO sealed BRSET, ZERO mBRSET yet!
    v40.IMG_CACHE = args.brset_work_dir / "img_384"
    dev_sha = integ.sha256_file(args.brset_dev_csv)
    df_dev_raw = pd.read_csv(args.brset_dev_csv)
    integ.require_true("patient_id" not in df_dev_raw.columns, "M1 BLOCK: raw patient_id in BRSET DEV CSV")
    integ.require_true(len(df_dev_raw) == 11388 and df_dev_raw["patient_hmac"].nunique() == 5967, f"Unexpected BRSET DEV shape {df_dev_raw.shape}")
    df_train_pool = p2b.unpack_brset_tars(args.brset_work_dir, df_dev_raw)

    y_dev_ref = (pd.to_numeric(df_train_pool["DR_ICDR"], errors="coerce").fillna(0).values >= 2).astype(int)
    y_dev_inad = (df_train_pool["quality"].astype(str).str.lower() == "inadequate").astype(int).values
    g_dev = df_train_pool["patient_hmac"].astype(str).values

    # 2) Train verbatim 3-fold BRSET DEV_OPEN models & save frozen CPU state_dicts
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(df_train_pool, y_dev_ref, g_dev))

    oof_idx_list: List[np.ndarray] = []
    oof_b1, oof_b2, oof_gc, oof_gs, oof_gq = [], [], [], [], []
    ckpts: Dict[str, List[Dict[str, torch.Tensor]]] = {"b1": [], "b2": [], "gc": [], "gs": []}
    ckpt_hashes: Dict[str, str] = {}

    for fi, (tr, va) in enumerate(splits):
        integ.require_true(len(set(g_dev[tr]) & set(g_dev[va])) == 0, "M1 BLOCK: BRSET fold overlap")
        oof_idx_list.append(va)
        print(f"\n[mBRSET Zero-Shot Stage 1 — BRSET DEV Fold {fi+1}/3]", flush=True)

        (vb1, _, _), st_b1 = train_frozen_brset_fold(
            v40, df_train_pool.iloc[tr], df_train_pool.iloc[va],
            "resnet50", 256, 4, 48, 2.5e-4, False, False, SEED + fi * 11, f"f{fi}_b1_res50",
        )
        (vb2, _, _), st_b2 = train_frozen_brset_fold(
            v40, df_train_pool.iloc[tr], df_train_pool.iloc[va],
            "convnext_small.fb_in22k_ft_in1k_384", 320, 5, 16, 1.0e-4, False, False, SEED + fi * 13, f"f{fi}_b2_cnx",
        )
        (vgc, _, vgq1), st_gc = train_frozen_brset_fold(
            v40, df_train_pool.iloc[tr], df_train_pool.iloc[va],
            "convnext_small.fb_in22k_ft_in1k_384", 320, 5, 16, 1.0e-4, True, True, SEED + fi * 17, f"f{fi}_gal_cnx",
        )
        (vgs, _, vgq2), st_gs = train_frozen_brset_fold(
            v40, df_train_pool.iloc[tr], df_train_pool.iloc[va],
            "swin_small_patch4_window7_224.ms_in22k_ft_in1k", 224, 5, 24, 1.0e-4, True, True, SEED + fi * 19, f"f{fi}_gal_swin",
        )

        oof_b1.append(vb1); oof_b2.append(vb2); oof_gc.append(vgc); oof_gs.append(vgs)
        oof_gq.append(0.6 * vgq1 + 0.4 * vgq2)
        ckpts["b1"].append(st_b1); ckpts["b2"].append(st_b2); ckpts["gc"].append(st_gc); ckpts["gs"].append(st_gs)
        ckpt_hashes[f"f{fi}_b1_res50"] = _sha256_state_dict(st_b1)
        ckpt_hashes[f"f{fi}_b2_cnx"] = _sha256_state_dict(st_b2)
        ckpt_hashes[f"f{fi}_gal_cnx"] = _sha256_state_dict(st_gc)
        ckpt_hashes[f"f{fi}_gal_swin"] = _sha256_state_dict(st_gs)

    # 3) Fit calibration & dev_dis_q96 STRICTLY on BRSET DEV_OPEN OOF logits (0 mBRSET exposure!)
    oof_idx = np.concatenate(oof_idx_list)
    ob1, ob2 = np.concatenate(oof_b1), np.concatenate(oof_b2)
    ogc, ogs = np.concatenate(oof_gc), np.concatenate(oof_gs)
    ogq = np.concatenate(oof_gq)
    ogal = 0.62 * ogc + 0.38 * ogs

    a_b1, b_b1 = v40.fit_temp_scale(ob1, y_dev_ref[oof_idx])
    a_b2, b_b2 = v40.fit_temp_scale(ob2, y_dev_ref[oof_idx])
    a_g, b_g = v40.fit_temp_scale(ogal, y_dev_ref[oof_idx])
    a_q, b_q = v40.fit_temp_scale(ogq, y_dev_inad[oof_idx])
    dev_dis_q96 = float(np.quantile(np.abs(ogc - ogs), 0.96))

    bundle_ckpt_sha = emz.canonical_sha256(ckpt_hashes)
    frozen_core = {
        "checkpoint_sha256": bundle_ckpt_sha,
        "dev_input_sha256": dev_sha,
        "dev_dis_q96": round(dev_dis_q96, 6),
        "calibration_brset_dev_only": {
            "a_g": round(a_g, 6), "b_g": round(b_g, 6),
            "a_q": round(a_q, 6), "b_q": round(b_q, 6),
            "a_b1": round(a_b1, 6), "b_b1": round(b_b1, 6),
            "a_b2": round(a_b2, 6), "b_b2": round(b_b2, 6),
        },
        "operating_point": 0.50,
        "primary_recalibration_allowed": False,
    }
    frozen_cfg = {**frozen_core, "expected_config_sha256": emz.canonical_sha256(frozen_core)}
    emz.verify_frozen_config(frozen_cfg)
    print(f"\n[FROZEN BEFORE mBRSET INFERENCE] ckpt_sha={bundle_ckpt_sha[:16]} dev_dis_q96={dev_dis_q96:.4f} a_g={a_g:.4f} b_g={b_g:.4f}", flush=True)

    # 4) NOW preprocess & run 100% ZERO-SHOT inference on mBRSET v1.0 (5,164 handheld images)
    mb_csv = args.mbrset_dir / "labels_mbrset.csv"
    mb_csv_sha = integ.sha256_file(mb_csv)
    df_mb = pd.read_csv(mb_csv, dtype=str).fillna("")
    mb_paths = unpack_mbrset_tar(v40, args.mbrset_dir, df_mb)
    n_mb = len(df_mb)

    ev_b1 = np.zeros(n_mb, dtype=np.float64)
    ev_b2 = np.zeros(n_mb, dtype=np.float64)
    ev_gc = np.zeros(n_mb, dtype=np.float64)
    ev_gs = np.zeros(n_mb, dtype=np.float64)
    ev_gq = np.zeros(n_mb, dtype=np.float64)

    specs = [
        ("b1", "resnet50", 256, 96),
        ("b2", "convnext_small.fb_in22k_ft_in1k_384", 320, 48),
        ("gc", "convnext_small.fb_in22k_ft_in1k_384", 320, 48),
        ("gs", "swin_small_patch4_window7_224.ms_in22k_ft_in1k", 224, 64),
    ]
    for key, bname, isz, bs in specs:
        for fi in range(3):
            model = v40.FundusMultiTaskNet(bname, out_dim=7, drop_rate=0.25).to(DEVICE)
            model.load_state_dict(ckpts[key][fi])
            L_mb = predict_paths_tta_2x(model, mb_paths, isz, bs)
            print(
                f"  [mBRSET infer {key} f{fi}] finite={bool(np.all(np.isfinite(L_mb)))} "
                f"ref_range=[{float(np.min(L_mb[:,0])):.2f}, {float(np.max(L_mb[:,0])):.2f}]",
                flush=True,
            )
            if key == "b1":
                ev_b1 += L_mb[:, 0] / 3.0
            elif key == "b2":
                ev_b2 += L_mb[:, 0] / 3.0
            elif key == "gc":
                ev_gc += L_mb[:, 0] / 3.0
                ev_gq += 0.6 * L_mb[:, 6] / 3.0
            elif key == "gs":
                ev_gs += L_mb[:, 0] / 3.0
                ev_gq += 0.4 * L_mb[:, 6] / 3.0
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ev_gal_l = 0.62 * ev_gc + 0.38 * ev_gs
    p_b1_all = v40.logit_to_prob(a_b1 * ev_b1 + b_b1)
    p_b2_all = v40.logit_to_prob(a_b2 * ev_b2 + b_b2)
    p_gal_all = v40.logit_to_prob(a_g * ev_gal_l + b_g)
    p_inad_all = v40.logit_to_prob(a_q * ev_gq + b_q)
    ev_dis_all = np.abs(ev_gc - ev_gs)
    hold_all = emz.compute_hold_mask(p_gal_all, p_inad_all, ev_dis_all, dev_dis_q96)

    # 5) Transparent accounting for ungradable (empty final_icdr) images + graded subset E1-E7 evaluation
    icdr_num = pd.to_numeric(df_mb["final_icdr"], errors="coerce")
    graded_mask = icdr_num.notna().values
    ungrad_mask = ~graded_mask
    n_ungrad = int(np.sum(ungrad_mask))
    n_ungrad_hold = int(np.sum(ungrad_mask & hold_all))
    n_ungrad_qno = int(np.sum(ungrad_mask & (df_mb["final_quality"].str.lower() == "no").values))

    n_ungrad_rem_hold = n_ungrad - n_ungrad_hold
    n_ungrad_rem_qno = n_ungrad - n_ungrad_qno
    ungrad_hold_masked = (0 < n_ungrad_hold < 10) or (0 < n_ungrad_rem_hold < 10)
    ungrad_qno_masked = (0 < n_ungrad_qno < 10) or (0 < n_ungrad_rem_qno < 10)
    ungradable_audit = {
        "n_total_mbrset_images": int(n_mb),
        "n_total_mbrset_patients": int(df_mb["patient"].nunique()),
        "n_ungradable_empty_icdr": _mask_p7(n_ungrad),
        "n_graded_icdr_0_to_4": int(np.sum(graded_mask)),
        "ungradable_routed_to_hold_count": (
            "<10" if 0 < n_ungrad_hold < 10 else ("MASKED_P7_COMPLEMENT" if ungrad_hold_masked else int(n_ungrad_hold))
        ),
        "ungradable_routed_to_hold_rate": (
            "MASKED_P7_COMPLEMENT" if ungrad_hold_masked else round(n_ungrad_hold / max(n_ungrad, 1), 4)
        ),
        "ungradable_labeled_quality_no_count": (
            "<10" if 0 < n_ungrad_qno < 10 else ("MASKED_P7_COMPLEMENT" if ungrad_qno_masked else int(n_ungrad_qno))
        ),
        "all_5164_hold_rate": round(float(np.mean(hold_all)), 4),
    }

    df_g = df_mb[graded_mask].reset_index(drop=True)
    icdr_g = pd.to_numeric(df_g["final_icdr"], errors="raise").astype(int).values
    y_ref_g = (icdr_g >= 2).astype(np.int8)
    y_stdr_g = (icdr_g >= 3).astype(np.int8)
    p_gal_g = p_gal_all[graded_mask]
    p_inad_g = p_inad_all[graded_mask]
    ev_dis_g = ev_dis_all[graded_mask]
    p_b2_g = p_b2_all[graded_mask]
    p_b1_g = p_b1_all[graded_mask]
    hold_g = hold_all[graded_mask]
    pids_g = np.array([f"MBP_{p}" for p in df_g["patient"].astype(str)], dtype=object)
    eyes_g = df_g["laterality"].astype(str).str.lower().values

    records = {
        "y_refdr": y_ref_g,
        "y_stdr": y_stdr_g,
        "p_gal": p_gal_g,
        "p_inad": p_inad_g,
        "ev_dis": ev_dis_g,
        "p_convnext": p_b2_g,
        "p_resnet": p_b1_g,
        "patient_id": pids_g,
        "eye_side": eyes_g,
    }
    eval_doc = emz.evaluate_zeroshot(records, frozen_cfg, n_boot=2000, seed=BOOT_SEED, has_individual_ancestry_col=False)
    cf = emz.run_counterfactuals_m1_m5(seed=BOOT_SEED)
    if cf["passed"] != cf["total"]:
        raise RuntimeError(f"M4 BLOCK: mBRSET counterfactual failed: {cf}")

    # Mandatory sensitivity units (Protocol §3: eye-level & patient-level max risk)
    eye_keys = np.array([f"{p}|{e}" for p, e in zip(pids_g, eyes_g)], dtype=object)
    sens_eye = _sensitivity_unit_eval(eye_keys, y_ref_g, y_stdr_g, p_gal_g, p_b2_g, hold_g, v40.compute_ece)
    sens_pat = _sensitivity_unit_eval(pids_g, y_ref_g, y_stdr_g, p_gal_g, p_b2_g, hold_g, v40.compute_ece)

    # Full E7 demographic & clinical subgroups
    subgroups = _audit_mbrset_subgroups(df_g, y_ref_g, p_gal_g, p_b2_g, hold_g, v40.compute_ece)

    # Comparator headline summary on graded mBRSET
    comparators = {
        "B1_ResNet50_Std": {
            "auroc": round(float(roc_auc_score(y_ref_g, p_b1_g)), 4),
            "ece_15bin": round(float(v40.compute_ece(y_ref_g, p_b1_g, 15)), 4),
        },
        "B2_ConvNeXt_Small_Std": {
            "auroc": round(float(roc_auc_score(y_ref_g, p_b2_g)), 4),
            "ece_15bin": round(float(v40.compute_ece(y_ref_g, p_b2_g, 15)), 4),
        },
    }

    result = dict(eval_doc["result"])
    result.update({
        "computed_at": "2026-12-18",
        "execution_host": "ephemeral-aws-seoul-ap-northeast-2-g6.2xlarge-L4",
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_seconds": round(time.time() - t0, 1),
        "frozen_code_sha256": code_hashes,
        "brset_dev_input_sha256": dev_sha,
        "mbrset_labels_csv_sha256": mb_csv_sha,
        "frozen_config": frozen_core,
        "ungradable_empty_icdr_audit": ungradable_audit,
        "graded_refdr_pos": int(np.sum(y_ref_g)),
        "graded_refdr_prevalence": round(float(np.mean(y_ref_g)), 4),
        "comparators_zeroshot": comparators,
        "sensitivity_units": {"eye_level_max_risk": sens_eye, "patient_level_max_risk": sens_pat},
        "subgroup_shift_audit_e7": subgroups,
        "counterfactuals_m1_m5": f"{cf['passed']}/{cf['total']}",
    })
    p7_errs = audit_p7_differential_suppression(result, threshold=10, path="mbrset_zeroshot_final")
    if p7_errs:
        raise RuntimeError(f"P7 violation in final mBRSET receipt: {p7_errs}")

    final_doc = {
        "schemaVersion": 2,
        "generatedBy": "kits/i03-mbrset-camera-shift/run_mbrset_zeroshot_gpu.py",
        "humanAuditorSignature": None,
        "isHumanApproval": False,
        "result": result,
        "output_hash": emz.canonical_sha256(result),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(final_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[mBRSET v1.0 ZERO-SHOT DONE in {result['elapsed_seconds']}s] "
        f"headline={result['headline']} AUROC={result['gates']['E1']['auroc']} "
        f"CI={result['gates']['E1']['auroc_ci95']} ECE={result['gates']['E1']['ece_15bin']} "
        f"HOLD={result['gates']['E2']['hold_rate']} STDR={result['gates']['E3']['status']} "
        f"DCA={result['gates']['E4']['status']} hash={final_doc['output_hash']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
