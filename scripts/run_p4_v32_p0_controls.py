#!/usr/bin/env python3
"""P4 v3.5 Complete End-to-End Mechanistic & Three-Class VUS-Aware Controls Suite.

Produces 100% of `p4_v32_p0_controls.json` deterministically from scratch (zero disconnected keys):
1) Order-independent deduplicated pre-cutoff control (<= 2022-12-20) vs evaluation (2024-01-01 to 2025-12-31)
   Difference-in-Differences across the paired common genes (2,000-replicate gene-cluster bootstrap 95% CIs)
   plus Vocabulary-Fixed HPO v2026-09-01 (2022-resolvable query terms only).
2) Direct exact-term convergence forensics (`back_ingestion_forensics`): 100% exact-term coverage, case-weighted
   and gene-macro direct hit rates across paired pre-cutoff/evaluation genes and the 24 common genes without
   eligible pre-2022-12-21 cases, plus per-gene direct annotation growth across all background HPO genes.
3) 3-Class Multinomial & Proportional-Odds Ordinal 7-Feature Logistic Regression trained on all 3,817 development
   variants (including all 1,020 development reference VUS) with 2,000-replicate gene-cluster bootstrap 95% CIs
   and exhaustive unique-cutpoint (`+ 1.01` sentinel) exact integer oracle Pareto ceilings unified with the
   Platt-calibrated L2 = 0.002 binary 7-feature logistic model.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

GALENOS_ROOT = Path(os.environ.get("GALENOS_ROOT", "/Volumes/RISCON Labs/GALENOS")).resolve()
RAW_DIR = GALENOS_ROOT / "raw_public" / "rare19_v2"
OUT_DIR = GALENOS_ROOT / "rare19_v2" / "journal_upgrade_v3"

for _p in (str(GALENOS_ROOT), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_p4_journal_benchmark as bench
from rare19_v2.acmg_ledger import (
    BENIGN_NONCODING_SOS,
    LOF_CONSEQUENCES,
    derive_locked_gene_partition,
)


def configure_paths(galenos_root: str | Path | None = None) -> None:
    global GALENOS_ROOT, RAW_DIR, OUT_DIR
    if galenos_root is not None:
        GALENOS_ROOT = Path(galenos_root).expanduser().resolve()
        RAW_DIR = GALENOS_ROOT / "raw_public" / "rare19_v2"
        OUT_DIR = GALENOS_ROOT / "rare19_v2" / "journal_upgrade_v3"
        bench.configure_paths(GALENOS_ROOT)
    for p in (str(GALENOS_ROOT), str(OUT_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_common61_pre_and_vocabfixed_cohorts(
    c22: dict[str, Any],
    c26: dict[str, Any],
    s22: dict[str, Any],
    s26: dict[str, Any],
    common61_genes_22: set[str],
) -> dict[str, Any]:
    """Build matched order-independent deduplicated pre-cutoff (<= 2022-12-20) and vocabulary-fixed
    2024-2025 cohorts on the exact 61 common indexed genes."""
    pre22_by_cid = {x[4]: x for x in c22["pre_2022_12_20"] if x[0] in common61_genes_22}
    pre26_by_cid = {x[4]: x for x in c26["pre_2022_12_20"]}
    missing_pre_in_26 = sorted(set(pre22_by_cid) - set(pre26_by_cid))
    if missing_pre_in_26:
        raise RuntimeError(f"Expected strict pre-cutoff nesting in v2026, missing: {missing_pre_in_26[:5]}")

    matched_pre_cids = [x[4] for x in c22["pre_2022_12_20"] if x[4] in pre22_by_cid]
    pre23_22 = [pre22_by_cid[cid] for cid in matched_pre_cids]
    pre23_26 = [pre26_by_cid[cid] for cid in matched_pre_cids]

    test22_c61 = [x for x in c22["test_2024_2025"] if x[0] in common61_genes_22]
    test26_by_cid = {x[4]: x for x in c26["test_2024_2025"]}
    test61_22terms_on_26 = []
    test61_full26_terms = []
    dropped_term_cases = 0
    total_dropped_terms = 0

    for g22, p22, n22, pmid, cid in test22_c61:
        g26, p26, n26, _, _ = test26_by_cid[cid]
        p22_in_26 = tuple(sorted({s26["altMap"].get(t, t) for t in p22 if s26["altMap"].get(t, t) in s26["ancCache"]}))
        n22_in_26 = tuple(sorted({s26["altMap"].get(t, t) for t in n22 if s26["altMap"].get(t, t) in s26["ancCache"]} - set(p22_in_26)))
        if len(p26) > len(p22_in_26):
            dropped_term_cases += 1
            total_dropped_terms += (len(p26) - len(p22_in_26))
        test61_22terms_on_26.append((g26, p22_in_26, n22_in_26, pmid, cid))
        test61_full26_terms.append((g26, p26, n26, pmid, cid))

    return {
        "pre23_22": pre23_22,
        "pre23_26": pre23_26,
        "test22_c61": test22_c61,
        "test61_22terms_on_26": test61_22terms_on_26,
        "test61_full26_terms": test61_full26_terms,
        "test61_cases_with_post2022_hpo_terms": dropped_term_cases,
        "test61_total_post2022_hpo_terms": total_dropped_terms,
    }


def compute_back_ingestion_forensics(
    s22: dict[str, Any],
    s26: dict[str, Any],
    common61_genes_22: set[str],
    paired37_genes_22: list[str],
    pre23_22: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]],
    pre23_26: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]],
    test22_c61: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]],
    test26_c61: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]],
    r22_c61_m1: list[int],
    r26_c61_m1: list[int],
) -> dict[str, Any]:
    """Compute direct exact-term coverage, 24-gene recall surge, and background HPO annotation growth."""
    # Map v2022 gene symbol to v2026 gene symbol via shared case IDs (handles TRNV -> MT-TV deterministically)
    g22_to_g26: dict[str, str] = {}
    for (g22, _, _, _, _), (g26, _, _, _, _) in zip(test22_c61, test26_c61):
        g22_to_g26[g22] = g26

    p37_set22 = set(paired37_genes_22)
    p37_set26 = {g22_to_g26[g] for g in paired37_genes_22}
    g24_genes_22 = sorted(common61_genes_22 - p37_set22)
    g24_set22 = set(g24_genes_22)
    g24_set26 = {g22_to_g26[g] for g in g24_genes_22}

    gd22: dict[str, frozenset[str]] = s22["geneDirect"]
    gd26: dict[str, frozenset[str]] = s26["geneDirect"]

    def _cov_stats(cases: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]], gd: dict[str, frozenset[str]]) -> dict[str, Any]:
        exact_100 = 0
        case_fracs: list[float] = []
        by_g: dict[str, list[float]] = collections.defaultdict(list)
        for g, pos_t, _, _, _ in cases:
            dset = gd[g]
            hits = sum(1 for t in pos_t if t in dset)
            frac = 100.0 * hits / len(pos_t)
            if hits == len(pos_t):
                exact_100 += 1
            case_fracs.append(frac)
            by_g[g].append(frac)
        gm = float(np.mean([np.mean(v) for v in by_g.values()])) if by_g else 0.0
        return {
            "n_cases": len(cases),
            "n_genes": len(by_g),
            "exact_100pct_cases": exact_100,
            "exact_100pct_rate_pct": round(100.0 * exact_100 / max(1, len(cases)), 2),
            "cw_direct_hit_pct": round(float(np.mean(case_fracs)) if case_fracs else 0.0, 2),
            "gm_direct_hit_pct": round(gm, 2),
        }

    # Hybrid BMA Top-5 recall on the 24 common genes without eligible pre-2022-12-21 cases
    g24_idx = [i for i, x in enumerate(test22_c61) if x[0] in g24_set22]
    g24_t5_22_by_g: dict[str, list[float]] = collections.defaultdict(list)
    g24_t5_26_by_g: dict[str, list[float]] = collections.defaultdict(list)
    t5_22_hits = 0
    t5_26_hits = 0
    for i in g24_idx:
        g = test22_c61[i][0]
        h22 = 100.0 if 1 <= r22_c61_m1[i] <= 5 else 0.0
        h26 = 100.0 if 1 <= r26_c61_m1[i] <= 5 else 0.0
        t5_22_hits += int(h22 > 0)
        t5_26_hits += int(h26 > 0)
        g24_t5_22_by_g[g].append(h22)
        g24_t5_26_by_g[g].append(h26)
    cw22 = round(100.0 * t5_22_hits / max(1, len(g24_idx)), 2)
    cw26 = round(100.0 * t5_26_hits / max(1, len(g24_idx)), 2)
    gm22 = round(float(np.mean([np.mean(v) for v in g24_t5_22_by_g.values()])), 2)
    gm26 = round(float(np.mean([np.mean(v) for v in g24_t5_26_by_g.values()])), 2)

    # Per-gene direct HPO annotation count growth across background HPO genes vs 37 paired vs 24 genes
    other_hpo_genes = sorted(
        (set(s22["allGenes"]) & set(s26["allGenes"]))
        - common61_genes_22
        - {g22_to_g26[g] for g in common61_genes_22}
    )

    def _growth_block(genes_22: list[str], map_fn) -> dict[str, Any]:
        m22 = float(np.mean([len(gd22[g]) for g in genes_22]))
        m26 = float(np.mean([len(gd26[map_fn(g)]) for g in genes_22]))
        return {
            "n_genes": len(genes_22),
            "mean_direct_terms_2022": round(m22, 2),
            "mean_direct_terms_2026": round(m26, 2),
            "ratio_2026_over_2022": round(m26 / max(1e-9, m22), 2),
        }

    return {
        "direct_exact_term_coverage": {
            "pre2023_37g_hpo2022": _cov_stats(pre23_22, gd22),
            "pre2023_37g_hpo2026": _cov_stats(pre23_26, gd26),
            "post2024_37g_hpo2022": _cov_stats([x for x in test22_c61 if x[0] in p37_set22], gd22),
            "post2024_37g_hpo2026": _cov_stats([x for x in test26_c61 if x[0] in p37_set26], gd26),
            "post2024_24g_hpo2022": _cov_stats([x for x in test22_c61 if x[0] in g24_set22], gd22),
            "post2024_24g_hpo2026": _cov_stats([x for x in test26_c61 if x[0] in g24_set26], gd26),
        },
        "g24_hybrid_bma_top5": {
            "n_cases": len(g24_idx),
            "n_genes": len(g24_genes_22),
            "genes": g24_genes_22,
            "cw_2022_pct": cw22,
            "cw_2026_pct": cw26,
            "cw_delta_pp": round(cw26 - cw22, 2),
            "gm_2022_pct": gm22,
            "gm_2026_pct": gm26,
            "gm_delta_pp": round(gm26 - gm22, 2),
        },
        "gene_direct_term_count_growth": {
            "g24_post24_only_in_pstore": _growth_block(g24_genes_22, lambda g: g22_to_g26[g]),
            "g37_pre23_and_post24": _growth_block(paired37_genes_22, lambda g: g22_to_g26[g]),
            "other_4700_hpo_genes": _growth_block(other_hpo_genes, lambda g: g),
        },
    }


def exact_integer_oracle_pareto_ceiling(P: np.ndarray, y_held: np.ndarray) -> dict[str, Any]:
    """Exhaustive unique-cutpoint (+ 1.01 abstention sentinel) oracle Pareto search under exact integer
    constraints matching ACMG-28 (VUS->P/LP <= 144, called accuracy >= 2,253/2,282 [98.73%] or >= 97.5%,
    and minimum VUS->P/LP at grouped concordant calls >= 2,253; P_PLP >= t_p prioritized on ties)."""
    is_p = y_held == 2
    is_b = y_held == 0
    is_v = y_held == 1
    n_def = int((is_p | is_b).sum())
    n_vus = int(is_v.sum())

    tps = np.append(np.unique(P[:, 2]), 1.01)
    tbs = np.append(np.unique(P[:, 0]), 1.01)

    ord_b = np.argsort(-P[:, 0], kind="mergesort")
    p0_sorted = P[ord_b, 0]
    p2_sorted = P[ord_b, 2]
    isp_s = is_p[ord_b].astype(np.int32)
    isb_s = is_b[ord_b].astype(np.int32)
    cut_idx = np.searchsorted(-p0_sorted, -tbs, side="right")

    best_acmg = {"conc_n": 0, "conc_pct": 0.0, "called_acc_pct": 0.0, "discordant_n": 0, "vus_plp_n": 0, "vus_plp_pct": 0.0, "t_plp": 0.0, "t_blb": 0.0}
    best_975 = {"conc_n": 0, "conc_pct": 0.0, "called_acc_pct": 0.0, "discordant_n": 0, "vus_plp_n": 0, "vus_plp_pct": 0.0, "t_plp": 0.0, "t_blb": 0.0}
    minv_acmg = {"conc_n": 0, "conc_pct": 0.0, "called_acc_pct": 0.0, "discordant_n": 0, "vus_plp_n": 9999, "vus_plp_pct": 100.0, "t_plp": 0.0, "t_blb": 0.0}
    minv_975 = {"conc_n": 0, "conc_pct": 0.0, "called_acc_pct": 0.0, "discordant_n": 0, "vus_plp_n": 9999, "vus_plp_pct": 100.0, "t_plp": 0.0, "t_blb": 0.0}

    for tp in tps:
        pp_orig = P[:, 2] >= tp
        vus_n = int((pp_orig & is_v).sum())
        tp_p = int((pp_orig & is_p).sum())
        fp_p = int((pp_orig & is_b).sum())

        not_pp_s = (p2_sorted < tp).astype(np.int32)
        cs_tp_b = np.concatenate(([0], np.cumsum(isb_s * not_pp_s)))
        cs_fp_b = np.concatenate(([0], np.cumsum(isp_s * not_pp_s)))
        tp_b_arr = cs_tp_b[cut_idx]
        fp_b_arr = cs_fp_b[cut_idx]

        conc_n_arr = tp_p + tp_b_arr
        disc_arr = fp_p + fp_b_arr
        called_arr = conc_n_arr + disc_arr

        ok_acmg = (called_arr > 0) & (conc_n_arr * 2282 >= 2253 * called_arr)
        ok_975 = (called_arr > 0) & (conc_n_arr * 1000 >= 975 * called_arr)

        if vus_n <= 144:
            if np.any(ok_acmg):
                j = int(np.argmax(np.where(ok_acmg, conc_n_arr, -1)))
                cn = int(conc_n_arr[j])
                if cn > best_acmg["conc_n"]:
                    cl = int(called_arr[j])
                    dc = int(disc_arr[j])
                    best_acmg = {
                        "conc_n": cn, "conc_pct": round(100.0 * cn / n_def, 2),
                        "called_acc_pct": round(100.0 * cn / cl, 2), "discordant_n": dc,
                        "vus_plp_n": vus_n, "vus_plp_pct": round(100.0 * vus_n / n_vus, 2),
                        "t_plp": round(float(tp), 5), "t_blb": round(float(tbs[j]), 5),
                    }
            if np.any(ok_975):
                j = int(np.argmax(np.where(ok_975, conc_n_arr, -1)))
                cn = int(conc_n_arr[j])
                if cn > best_975["conc_n"]:
                    cl = int(called_arr[j])
                    dc = int(disc_arr[j])
                    best_975 = {
                        "conc_n": cn, "conc_pct": round(100.0 * cn / n_def, 2),
                        "called_acc_pct": round(100.0 * cn / cl, 2), "discordant_n": dc,
                        "vus_plp_n": vus_n, "vus_plp_pct": round(100.0 * vus_n / n_vus, 2),
                        "t_plp": round(float(tp), 5), "t_blb": round(float(tbs[j]), 5),
                    }

        if vus_n < minv_acmg["vus_plp_n"]:
            m_ge = ok_acmg & (conc_n_arr >= 2253)
            if np.any(m_ge):
                j = int(np.argmax(np.where(m_ge, conc_n_arr, -1)))
                cn = int(conc_n_arr[j])
                cl = int(called_arr[j])
                dc = int(disc_arr[j])
                minv_acmg = {
                    "conc_n": cn, "conc_pct": round(100.0 * cn / n_def, 2),
                    "called_acc_pct": round(100.0 * cn / cl, 2), "discordant_n": dc,
                    "vus_plp_n": vus_n, "vus_plp_pct": round(100.0 * vus_n / n_vus, 2),
                    "t_plp": round(float(tp), 5), "t_blb": round(float(tbs[j]), 5),
                }

        if vus_n < minv_975["vus_plp_n"]:
            m_ge975 = ok_975 & (conc_n_arr >= 2253)
            if np.any(m_ge975):
                j = int(np.argmax(np.where(m_ge975, conc_n_arr, -1)))
                cn = int(conc_n_arr[j])
                cl = int(called_arr[j])
                dc = int(disc_arr[j])
                minv_975 = {
                    "conc_n": cn, "conc_pct": round(100.0 * cn / n_def, 2),
                    "called_acc_pct": round(100.0 * cn / cl, 2), "discordant_n": dc,
                    "vus_plp_n": vus_n, "vus_plp_pct": round(100.0 * vus_n / n_vus, 2),
                    "t_plp": round(float(tp), 5), "t_blb": round(float(tbs[j]), 5),
                }

    return {
        "n_unique_tp": int(len(tps)),
        "n_unique_tb": int(len(tbs)),
        "max_conc_at_vus_le_144_acc_ge_acmg": best_acmg,
        "max_conc_at_vus_le_144_acc_ge_975": best_975,
        "min_vus_at_conc_ge_2253_acc_ge_acmg": minv_acmg,
        "min_vus_at_conc_ge_2253_acc_ge_975": minv_975,
    }


def run_3class_vus_aware_clingen_comparators(base: Path, n_boot: int = 2000, seed: int = 20261221) -> dict[str, Any]:
    """Train 3-class Multinomial Logistic Regression (P/LP, VUS, B/LB) and Ordinal Logistic Regression
    on ALL 3,817 development variants (INCLUDING all 1,020 development ClinGen reference VUS!)
    and evaluate on ALL 4,850 held-out variants (3,214 definitive + 1,636 held-out reference VUS)
    with 2,000-replicate gene-cluster bootstrap 95% CIs and exact integer oracle Pareto ceilings."""
    kn = json.loads(gzip.open(base / "knowledge.json.gz", "rt").read())
    lit = json.loads(gzip.open(base / "literature.json.gz", "rt").read())
    ct = json.loads(gzip.open(base / "clingen-truth.json.gz", "rt").read())
    dev_genes, held_genes = derive_locked_gene_partition(kn["genes"], lit, kn["variants"])
    dev_set, held_set = set(dev_genes), set(held_genes)
    dev_vkeys = sorted(vk for vk in ct if kn["variants"][vk]["gene"] in dev_set)
    held_vkeys = sorted(vk for vk in ct if kn["variants"][vk]["gene"] in held_set)

    # Labels: 0 = B/LB, 1 = VUS, 2 = P/LP
    def lbl3(asn: str) -> int:
        if asn in ("Benign", "Likely benign"):
            return 0
        if asn in ("Pathogenic", "Likely pathogenic"):
            return 2
        return 1

    def featurize(vkey: str) -> np.ndarray:
        vi = kn["variants"][vkey]
        freq = vi.get("freq") or {}
        found = 1.0 if freq.get("found") else 0.0
        af = float(freq.get("af", 0.0)) if found else 0.0
        log_af = math.log10(af + 1e-6) if found else -6.5
        rv = float(vi["revel"]) if vi.get("revel") is not None else 0.5
        rv_pres = 1.0 if vi.get("revel") is not None else 0.0
        sp = float(vi["spliceai"]) if vi.get("spliceai") is not None else 0.0
        so = str(vi.get("so") or "")
        is_lof = 1.0 if so in LOF_CONSEQUENCES else 0.0
        is_ben_nc = 1.0 if so in BENIGN_NONCODING_SOS else 0.0
        return np.array([1.0, log_af, found, rv * rv_pres, rv_pres, sp, is_lof, is_ben_nc], dtype=np.float64)

    X_dev = np.asarray([featurize(vk) for vk in dev_vkeys])
    y_dev = np.asarray([lbl3(ct[vk]["assertion"]) for vk in dev_vkeys], dtype=np.int32)
    g_dev = np.asarray([str(kn["variants"][vk]["gene"]) for vk in dev_vkeys])

    X_held = np.asarray([featurize(vk) for vk in held_vkeys])
    y_held = np.asarray([lbl3(ct[vk]["assertion"]) for vk in held_vkeys], dtype=np.int32)
    g_held = np.asarray([str(kn["variants"][vk]["gene"]) for vk in held_vkeys])

    # Full-development (n = 3,817) standardization for 3-class models
    mu = X_dev[:, 1:].mean(axis=0)
    sd = np.maximum(1e-6, X_dev[:, 1:].std(axis=0))

    def std_X(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 1:] = (out[:, 1:] - mu) / sd
        return out

    Xd, Xh = std_X(X_dev), std_X(X_held)
    d = Xd.shape[1]

    def fit_multinomial(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 0.005) -> np.ndarray:
        def loss(params: np.ndarray) -> float:
            W = params.reshape(2, d)
            logits = np.column_stack([np.zeros(len(X_tr)), X_tr @ W[0], X_tr @ W[1]])
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits)
            probs = ex / ex.sum(axis=1, keepdims=True)
            nll = -np.mean(np.log(np.maximum(1e-12, probs[np.arange(len(y_tr)), y_tr])))
            reg = l2 * float(np.sum(W[:, 1:] ** 2))
            return float(nll + reg)
        res = minimize(loss, np.zeros(2 * d), method="BFGS")
        return res.x.reshape(2, d)

    def predict_multinomial(X: np.ndarray, W: np.ndarray) -> np.ndarray:
        logits = np.column_stack([np.zeros(len(X)), X @ W[0], X @ W[1]])
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)

    def fit_ordinal(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 0.005) -> tuple[np.ndarray, float, float]:
        def loss(params: np.ndarray) -> float:
            beta = params[: d - 1]
            c0 = params[d - 1]
            c1 = c0 + math.exp(min(10.0, params[d]))
            eta = X_tr[:, 1:] @ beta
            q0 = 1.0 / (1.0 + np.exp(-np.clip(c0 - eta, -25.0, 25.0)))
            q1 = 1.0 / (1.0 + np.exp(-np.clip(c1 - eta, -25.0, 25.0)))
            p0 = q0
            p1 = np.maximum(1e-12, q1 - q0)
            p2 = np.maximum(1e-12, 1.0 - q1)
            probs = np.column_stack([p0, p1, p2])
            nll = -np.mean(np.log(np.maximum(1e-12, probs[np.arange(len(y_tr)), y_tr])))
            return float(nll + l2 * float(np.sum(beta ** 2)))
        res = minimize(loss, np.zeros(d + 1), method="BFGS")
        beta = res.x[: d - 1]
        c0 = float(res.x[d - 1])
        c1 = c0 + math.exp(min(10.0, float(res.x[d])))
        return beta, c0, c1

    def predict_ordinal(X: np.ndarray, beta: np.ndarray, c0: float, c1: float) -> np.ndarray:
        eta = X[:, 1:] @ beta
        q0 = 1.0 / (1.0 + np.exp(-np.clip(c0 - eta, -25.0, 25.0)))
        q1 = 1.0 / (1.0 + np.exp(-np.clip(c1 - eta, -25.0, 25.0)))
        return np.column_stack([q0, np.maximum(0.0, q1 - q0), np.maximum(0.0, 1.0 - q1)])

    W_mn = fit_multinomial(Xd, y_dev, l2=0.005)
    P_mn_held = predict_multinomial(Xh, W_mn)

    beta_ord, c0_ord, c1_ord = fit_ordinal(Xd, y_dev, l2=0.005)
    P_ord_held = predict_ordinal(Xh, beta_ord, c0_ord, c1_ord)

    # 5-fold gene-grouped OOF for multinomial safe-cutoff tuning (>=98.5% called accuracy, <=10% dev VUS->P/LP)
    uniq_dg = sorted(dev_set)
    oof_mn = np.zeros((len(y_dev), 3), dtype=np.float64)
    for fold in range(5):
        vg = set(uniq_dg[fold::5])
        vm = np.array([gg in vg for gg in g_dev])
        wf = fit_multinomial(Xd[~vm], y_dev[~vm], l2=0.005)
        oof_mn[vm] = predict_multinomial(Xd[vm], wf)

    best_tp, best_tb, best_score = 0.80, 0.80, -1.0
    def_m_dev = y_dev != 1
    vus_m_dev = y_dev == 1
    for tp in np.linspace(0.50, 0.96, 24):
        for tb in np.linspace(0.50, 0.96, 24):
            pred = np.ones(len(y_dev), dtype=np.int32)
            pred[oof_mn[:, 2] >= tp] = 2
            pred[(oof_mn[:, 0] >= tb) & (pred == 1)] = 0
            called_def = pred[def_m_dev] != 1
            if called_def.sum() == 0:
                continue
            ok_def = (pred[def_m_dev] == y_dev[def_m_dev]) & called_def
            call_acc = ok_def.sum() / called_def.sum()
            vus_over = (pred[vus_m_dev] == 2).mean()
            conc = ok_def.sum() / def_m_dev.sum()
            if call_acc >= 0.985 and vus_over <= 0.10 and conc > best_score:
                best_score = float(conc)
                best_tp, best_tb = float(tp), float(tb)

    # 5-fold gene-grouped OOF for ordinal safe-cutoff tuning (>=98.0% called accuracy, <=10% dev VUS->P/LP)
    oof_ord = np.zeros((len(y_dev), 3), dtype=np.float64)
    for fold in range(5):
        vg = set(uniq_dg[fold::5])
        vm = np.array([gg in vg for gg in g_dev])
        bf, c0f, c1f = fit_ordinal(Xd[~vm], y_dev[~vm], l2=0.005)
        oof_ord[vm] = predict_ordinal(Xd[vm], bf, c0f, c1f)

    best_ord_tp, best_ord_tb, best_ord_score = 0.80, 0.80, -1.0
    for tp in np.linspace(0.30, 0.96, 34):
        for tb in np.linspace(0.30, 0.96, 34):
            pred = np.ones(len(y_dev), dtype=np.int32)
            pred[oof_ord[:, 2] >= tp] = 2
            pred[(oof_ord[:, 0] >= tb) & (pred == 1)] = 0
            vus_plp = float((pred[vus_m_dev] == 2).mean())
            called_def = pred[def_m_dev] != 1
            if not called_def.any():
                continue
            acc_def = float((pred[def_m_dev][called_def] == y_dev[def_m_dev][called_def]).mean())
            conc_def = float((pred[def_m_dev] == y_dev[def_m_dev]).mean())
            if vus_plp <= 0.10 and acc_def >= 0.980 and conc_def > best_ord_score:
                best_ord_score = conc_def
                best_ord_tp, best_ord_tb = float(tp), float(tb)

    def summarize_3class(name: str, P: np.ndarray, pred_cls: np.ndarray) -> dict[str, Any]:
        def_m = y_held != 1
        vus_m = y_held == 1
        y_def = (y_held[def_m] == 2).astype(np.int32)
        s_def = P[def_m, 2] / np.maximum(1e-12, P[def_m, 2] + P[def_m, 0])
        g_def = g_held[def_m]
        g_vus = g_held[vus_m]
        auroc = bench._auroc(y_def, s_def)
        auprc = bench._auprc(y_def, s_def)

        g_aucs = []
        for g in sorted(held_set):
            gm = (g_held == g) & def_m
            yg = (y_held[gm] == 2).astype(np.int32)
            if yg.sum() > 0 and (1 - yg).sum() > 0:
                sg = P[gm, 2] / np.maximum(1e-12, P[gm, 2] + P[gm, 0])
                g_aucs.append(bench._auroc(yg, sg))

        called_vec = (pred_cls[def_m] != 1).astype(np.int32)
        ok_vec = ((pred_cls[def_m] == y_held[def_m]) & (pred_cls[def_m] != 1)).astype(np.int32)
        vus_plp_vec = (pred_cls[vus_m] == 2).astype(np.int32)

        # 2,000-replicate gene-cluster bootstrap 95% CIs (seed 20261221)
        rng = np.random.default_rng(seed)
        g_list = sorted(held_set)
        g_def_map = {g: [i for i, gg in enumerate(g_def) if gg == g] for g in g_list}
        g_vus_map = {g: [i for i, gg in enumerate(g_vus) if gg == g] for g in g_list}
        b_aurocs, b_concs, b_accs, b_vus_ov = [], [], [], []
        for _ in range(n_boot):
            sampled_g = rng.choice(g_list, size=len(g_list), replace=True)
            d_idxs = [i for gg in sampled_g for i in g_def_map[gg]]
            v_idxs = [i for gg in sampled_g for i in g_vus_map[gg]]
            if d_idxs:
                yy, ss = y_def[d_idxs], s_def[d_idxs]
                if yy.sum() > 0 and (1 - yy).sum() > 0:
                    b_aurocs.append(bench._auroc(yy, ss))
                ok_s = int(ok_vec[d_idxs].sum())
                cl_s = int(called_vec[d_idxs].sum())
                b_concs.append(100.0 * ok_s / len(d_idxs))
                if cl_s > 0:
                    b_accs.append(100.0 * ok_s / cl_s)
            if v_idxs:
                b_vus_ov.append(100.0 * float(vus_plp_vec[v_idxs].mean()))

        strict_ok = int(ok_vec.sum())
        called_n = int(called_vec.sum())
        def_wrong = called_n - strict_ok
        vus_plp = int(vus_plp_vec.sum())
        vus_blb = int((pred_cls[vus_m] == 0).sum())
        vus_kept = int((pred_cls[vus_m] == 1).sum())

        cm = {}
        for ti, tn in [(2, "P/LP"), (1, "VUS"), (0, "B/LB")]:
            m_t = y_held == ti
            cm[tn] = {
                "P/LP": int((pred_cls[m_t] == 2).sum()),
                "VUS": int((pred_cls[m_t] == 1).sum()),
                "B/LB": int((pred_cls[m_t] == 0).sum()),
            }

        return {
            "name": name,
            "auroc_definitive": round(auroc, 4),
            "auroc_ci95": [round(float(np.percentile(b_aurocs, 2.5)), 4), round(float(np.percentile(b_aurocs, 97.5)), 4)],
            "gene_macro_auroc": round(float(np.mean(g_aucs)), 4),
            "auprc_definitive": round(auprc, 4),
            "strict_definitive_concordance_pct": round(100.0 * strict_ok / int(def_m.sum()), 2),
            "conc_ci95": [round(float(np.percentile(b_concs, 2.5)), 2), round(float(np.percentile(b_concs, 97.5)), 2)],
            "definitive_call_rate_pct": round(100.0 * called_n / int(def_m.sum()), 2),
            "definitive_called_accuracy_pct": round(100.0 * strict_ok / max(1, called_n), 2),
            "called_acc_ci95": [round(float(np.percentile(b_accs, 2.5)), 2), round(float(np.percentile(b_accs, 97.5)), 2)],
            "definitive_discordant_n": def_wrong,
            "ref_vus_kept_vus_pct": round(100.0 * vus_kept / int(vus_m.sum()), 2),
            "ref_vus_overcalled_plp_n": vus_plp,
            "ref_vus_overcalled_plp_pct": round(100.0 * vus_plp / int(vus_m.sum()), 2),
            "vus_overcalled_plp_ci95": [round(float(np.percentile(b_vus_ov, 2.5)), 2), round(float(np.percentile(b_vus_ov, 97.5)), 2)],
            "ref_vus_called_blb_n": vus_blb,
            "ref_vus_called_blb_pct": round(100.0 * vus_blb / int(vus_m.sum()), 2),
            "confusion_3x3": cm,
        }

    # Unified Binary 7-Feature LogReg matching C2b in `run_p4_journal_benchmark.py`:
    # standardized on the 2,797 definitive development variants, fitted with L2 = 0.002,
    # and calibrated via 5-fold gene-grouped OOF Platt scaling!
    dm_bin = y_dev != 1
    X_dev_def = X_dev[dm_bin]
    y_dev_def = (y_dev[dm_bin] == 2).astype(np.float64)
    g_dev_def = g_dev[dm_bin]
    mu_bin = X_dev_def[:, 1:].mean(axis=0)
    sd_bin = np.maximum(1e-6, X_dev_def[:, 1:].std(axis=0))
    Xdb_bin = X_dev_def.copy()
    Xdb_bin[:, 1:] = (Xdb_bin[:, 1:] - mu_bin) / sd_bin
    Xhb_bin = X_held.copy()
    Xhb_bin[:, 1:] = (Xhb_bin[:, 1:] - mu_bin) / sd_bin

    def _fit_bin_l2(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 0.002) -> np.ndarray:
        def _nll(w: np.ndarray) -> float:
            z = np.clip(X_tr @ w, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(y_tr * np.log(np.maximum(1e-12, p)) + (1.0 - y_tr) * np.log(np.maximum(1e-12, 1.0 - p))) + l2 * float(np.sum(w[1:] ** 2)))
        return minimize(_nll, np.zeros(X_tr.shape[1]), method="BFGS").x

    wb_bin = _fit_bin_l2(Xdb_bin, y_dev_def, l2=0.002)
    oof_bin_logits = np.zeros(len(y_dev_def), dtype=np.float64)
    for fold in range(5):
        vg = set(uniq_dg[fold::5])
        vm = np.array([gg in vg for gg in g_dev_def])
        wf = _fit_bin_l2(Xdb_bin[~vm], y_dev_def[~vm], l2=0.002)
        oof_bin_logits[vm] = Xdb_bin[vm] @ wf

    def _platt_nll(ab: np.ndarray) -> float:
        z = np.clip(ab[0] + ab[1] * oof_bin_logits, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(y_dev_def * np.log(np.maximum(1e-12, p)) + (1.0 - y_dev_def) * np.log(np.maximum(1e-12, 1.0 - p))))

    platt_ab = minimize(_platt_nll, np.array([0.0, 1.0]), method="BFGS").x
    p_bin_h = 1.0 / (1.0 + np.exp(-np.clip(float(platt_ab[0]) + float(platt_ab[1]) * (Xhb_bin @ wb_bin), -25.0, 25.0)))
    P_bin_held = np.column_stack([1.0 - p_bin_h, np.zeros_like(p_bin_h), p_bin_h])

    pred_mn_argmax = np.argmax(P_mn_held, axis=1)
    pred_mn_safe = np.ones(len(y_held), dtype=np.int32)
    pred_mn_safe[P_mn_held[:, 2] >= best_tp] = 2
    pred_mn_safe[(P_mn_held[:, 0] >= best_tb) & (pred_mn_safe == 1)] = 0
    pred_mn_90 = np.ones(len(y_held), dtype=np.int32)
    pred_mn_90[P_mn_held[:, 2] >= 0.90] = 2
    pred_mn_90[(P_mn_held[:, 0] >= 0.90) & (pred_mn_90 == 1)] = 0
    pred_ord_argmax = np.argmax(P_ord_held, axis=1)
    pred_ord_safe = np.ones(len(y_held), dtype=np.int32)
    pred_ord_safe[P_ord_held[:, 2] >= best_ord_tp] = 2
    pred_ord_safe[(P_ord_held[:, 0] >= best_ord_tb) & (pred_ord_safe == 1)] = 0

    return {
        "bootstrap_replicates": n_boot,
        "bootstrap_seed": seed,
        "dev_training_n_all_3classes": int(len(y_dev)),
        "dev_training_counts": {"B/LB": int((y_dev == 0).sum()), "VUS": int((y_dev == 1).sum()), "P/LP": int((y_dev == 2).sum())},
        "binary_oracle_model_config": {
            "dev_definitive_n": int(len(y_dev_def)),
            "standardization_scope": "2,797 development definitive variants (matching C2b)",
            "l2_regularization": 0.002,
            "calibration": "5-fold gene-grouped OOF Platt scaling",
        },
        "three_class_model_config": {
            "dev_all_3class_n": int(len(y_dev)),
            "standardization_scope": "all 3,817 development variants (in-fold preprocessing fixed at full-dev mean/SD)",
            "l2_regularization": 0.005,
            "multinomial_oof_safe_constraints": {"min_called_acc": 0.985, "max_dev_vus_plp": 0.10},
            "ordinal_oof_safe_constraints": {"min_called_acc": 0.980, "max_dev_vus_plp": 0.10},
        },
        "dev_tuned_safe_cutoffs": {"p_plp_min": round(best_tp, 3), "p_blb_min": round(best_tb, 3), "dev_oof_conc": round(best_score, 4)},
        "dev_tuned_ordinal_safe_cutoffs": {"p_plp_min": round(best_ord_tp, 3), "p_blb_min": round(best_ord_tb, 3), "dev_oof_conc": round(best_ord_score, 4)},
        "oracle_pareto_bounds_exact_integer": {
            "Binary_LogReg": exact_integer_oracle_pareto_ceiling(P_bin_held, y_held),
            "Multinomial_3Class": exact_integer_oracle_pareto_ceiling(P_mn_held, y_held),
            "Ordinal_3Class": exact_integer_oracle_pareto_ceiling(P_ord_held, y_held),
        },
        "models": {
            "M3a_Multinomial3Class_Argmax": summarize_3class("M3a_Multinomial3Class_Argmax", P_mn_held, pred_mn_argmax),
            "M3b_Multinomial3Class_SafeTuned": summarize_3class("M3b_Multinomial3Class_SafeTuned", P_mn_held, pred_mn_safe),
            "M3c_Multinomial3Class_P90": summarize_3class("M3c_Multinomial3Class_P90", P_mn_held, pred_mn_90),
            "M3d_Ordinal3Class_Argmax": summarize_3class("M3d_Ordinal3Class_Argmax", P_ord_held, pred_ord_argmax),
            "M3e_Ordinal3Class_SafeTuned": summarize_3class("M3e_Ordinal3Class_SafeTuned", P_ord_held, pred_ord_safe),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GALENOS P4 v3.5 mechanistic & 3-class VUS-aware controls.")
    parser.add_argument("--galenos-root", type=str, default=None, help="Path to GALENOS root directory (or set GALENOS_ROOT).")
    args = parser.parse_args()
    configure_paths(args.galenos_root)

    t0 = time.time()
    main_json = json.loads((OUT_DIR / "p4_journal_benchmark_v3.json").read_text(encoding="utf-8"))

    print("[1/4] Loading HPO 2022 & 2026 snapshots and order-independent deduplicated cohorts...", flush=True)
    s22 = bench.load_unified_hpo_snapshot(RAW_DIR / "hp.obo", RAW_DIR / "genes_to_phenotype.txt", "v2022-12-15")
    s26 = bench.load_unified_hpo_snapshot(RAW_DIR / "hpo_2026_09_01/hp.obo", RAW_DIR / "hpo_2026_09_01/genes_to_phenotype.txt", "v2026-09-01")

    c22 = bench.extract_phenopackets_with_negated(RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv", s22, use_ncbi_id_map=True)
    c26 = bench.extract_phenopackets_with_negated(RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv", s26, use_ncbi_id_map=True)

    test22 = c22["test_2024_2025"]
    common61_genes_22 = {x[0] for x in test22 if x[0] in s22["geneToIdx"]}
    print(f"  Common indexed genes count={len(common61_genes_22)}", flush=True)

    print("[2/4] Running deduplicated Pre-Cutoff (<= 2022-12-20) DiD control & Vocabulary-Fixed split...", flush=True)
    ext = build_common61_pre_and_vocabfixed_cohorts(c22, c26, s22, s26, common61_genes_22)
    print(f"  Deduplicated pre-cutoff (<= 2022-12-20) control on same 61 genes: n={len(ext['pre23_22'])} cases across {len({x[0] for x in ext['pre23_22']})} genes", flush=True)
    print(f"  2024-2025 Common-61 cases with >=1 post-2022 HPO term: {ext['test61_cases_with_post2022_hpo_terms']}/{len(ext['test61_full26_terms'])} (total new terms={ext['test61_total_post2022_hpo_terms']})", flush=True)

    r_pre22 = bench.compute_all_ranks_for_cohort(ext["pre23_22"], s22)
    r_pre26 = bench.compute_all_ranks_for_cohort(ext["pre23_26"], s26)
    s_pre22 = bench.summarize_ranks_with_cluster_bootstrap(ext["pre23_22"], r_pre22)
    s_pre26 = bench.summarize_ranks_with_cluster_bootstrap(ext["pre23_26"], r_pre26)

    r_t61_22terms26 = bench.compute_all_ranks_for_cohort(ext["test61_22terms_on_26"], s26)
    s_t61_22terms26 = bench.summarize_ranks_with_cluster_bootstrap(ext["test61_22terms_on_26"], r_t61_22terms26)

    # Full 61-gene ranks for exact 24-gene forensics
    r_t61_22 = bench.compute_all_ranks_for_cohort(ext["test22_c61"], s22)
    r_t61_26 = bench.compute_all_ranks_for_cohort(ext["test61_full26_terms"], s26)

    # Exact paired 37-gene DiD with 2,000-replicate paired gene-cluster bootstrap 95% CIs (seed 20261221)
    paired37_genes_22 = sorted({x[0] for x in ext["pre23_22"]})
    paired37_set_22 = set(paired37_genes_22)
    g22_to_g26 = {x22[0]: x26[0] for x22, x26 in zip(ext["test22_c61"], ext["test61_full26_terms"])}
    paired37_genes_26 = [g22_to_g26[g] for g in paired37_genes_22]
    paired37_set_26 = set(paired37_genes_26)

    test22_p37 = [x for x in ext["test22_c61"] if x[0] in paired37_set_22]
    test26_p37 = [x for x in ext["test61_full26_terms"] if x[0] in paired37_set_26]
    r_p37_post22 = bench.compute_all_ranks_for_cohort(test22_p37, s22)
    r_p37_post26 = bench.compute_all_ranks_for_cohort(test26_p37, s26)

    def _per_gene_top5(cohort: list, ranks_arr: np.ndarray, genes_list: list[str]) -> np.ndarray:
        by_g: dict[str, list[float]] = {g: [] for g in genes_list}
        for i, item in enumerate(cohort):
            g = item[0]
            if g in by_g:
                by_g[g].append(100.0 if 1 <= int(ranks_arr[i]) <= 5 else 0.0)
        return np.array([float(np.mean(by_g[g])) for g in genes_list], dtype=np.float64)

    paired37_did: dict[str, Any] = {}
    rng_did = np.random.default_rng(20261221)
    boot_idx = rng_did.integers(0, len(paired37_genes_22), size=(2000, len(paired37_genes_22)))
    for m in r_pre22:
        g_pre22 = _per_gene_top5(ext["pre23_22"], np.asarray(r_pre22[m]), paired37_genes_22)
        g_pre26 = _per_gene_top5(ext["pre23_26"], np.asarray(r_pre26[m]), paired37_genes_26)
        g_post22 = _per_gene_top5(test22_p37, np.asarray(r_p37_post22[m]), paired37_genes_22)
        g_post26 = _per_gene_top5(test26_p37, np.asarray(r_p37_post26[m]), paired37_genes_26)
        d_pre = g_pre26 - g_pre22
        d_post = g_post26 - g_post22
        did_vec = d_post - d_pre
        boot_did = did_vec[boot_idx].mean(axis=1)
        boot_dpre = d_pre[boot_idx].mean(axis=1)
        boot_dpost = d_post[boot_idx].mean(axis=1)
        paired37_did[m] = {
            "pre23_gm_2022": round(float(g_pre22.mean()), 2),
            "pre23_gm_2026": round(float(g_pre26.mean()), 2),
            "pre23_delta_gm": round(float(d_pre.mean()), 2),
            "pre23_delta_ci95": [round(float(np.quantile(boot_dpre, 0.025)), 2), round(float(np.quantile(boot_dpre, 0.975)), 2)],
            "post24_p37_gm_2022": round(float(g_post22.mean()), 2),
            "post24_p37_gm_2026": round(float(g_post26.mean()), 2),
            "post24_p37_delta_gm": round(float(d_post.mean()), 2),
            "post24_p37_delta_ci95": [round(float(np.quantile(boot_dpost, 0.025)), 2), round(float(np.quantile(boot_dpost, 0.975)), 2)],
            "paired37_did_gm_pp": round(float(did_vec.mean()), 2),
            "paired37_did_gm_ci95": [round(float(np.quantile(boot_did, 0.025)), 2), round(float(np.quantile(boot_did, 0.975)), 2)],
        }

    did_table = {}
    c61_22 = main_json["hpo_common61_v2022"]["methods"]
    c61_26 = main_json["hpo_common61_v2026"]["methods"]
    for m in c61_22:
        pre_cw22 = s_pre22["methods"][m]["all_cases"]["top5_pct"]
        pre_cw26 = s_pre26["methods"][m]["all_cases"]["top5_pct"]
        pre_gm22 = s_pre22["methods"][m]["all_cases"]["gene_macro_top5_pct"]
        pre_gm26 = s_pre26["methods"][m]["all_cases"]["gene_macro_top5_pct"]

        post_cw22 = c61_22[m]["all_cases"]["top5_pct"]
        post_cw26_v22q = s_t61_22terms26["methods"][m]["all_cases"]["top5_pct"]
        post_cw26_full = c61_26[m]["all_cases"]["top5_pct"]

        post_gm22 = c61_22[m]["all_cases"]["gene_macro_top5_pct"]
        post_gm26_v22q = s_t61_22terms26["methods"][m]["all_cases"]["gene_macro_top5_pct"]
        post_gm26_full = c61_26[m]["all_cases"]["gene_macro_top5_pct"]

        did_table[m] = {
            "pre23_cw_2022": pre_cw22, "pre23_cw_2026": pre_cw26, "pre23_cw_delta": round(pre_cw26 - pre_cw22, 2),
            "pre23_gm_2022": pre_gm22, "pre23_gm_2026": pre_gm26, "pre23_gm_delta": round(pre_gm26 - pre_gm22, 2),
            "post24_cw_2022": post_cw22, "post24_cw_2026_vocabfixed": post_cw26_v22q, "post24_cw_2026_full": post_cw26_full,
            "post24_cw_annot_only": round(post_cw26_v22q - post_cw22, 2),
            "post24_cw_vocab_only": round(post_cw26_full - post_cw26_v22q, 2),
            "post24_gm_2022": post_gm22, "post24_gm_2026_vocabfixed": post_gm26_v22q, "post24_gm_2026_full": post_gm26_full,
            "post24_gm_annot_only": round(post_gm26_v22q - post_gm22, 2),
            "post24_gm_vocab_only": round(post_gm26_full - post_gm26_v22q, 2),
            "did_cw_pp": round((post_cw26_full - post_cw22) - (pre_cw26 - pre_cw22), 2),
            "did_gm_pp": round((post_gm26_full - post_gm22) - (pre_gm26 - pre_gm22), 2),
        }

    print("[3/4] Computing direct exact-term convergence forensics & 24-gene breakdown...", flush=True)
    forensics = compute_back_ingestion_forensics(
        s22, s26, common61_genes_22, paired37_genes_22,
        ext["pre23_22"], ext["pre23_26"],
        ext["test22_c61"], ext["test61_full26_terms"],
        r_t61_22["M1_GALENOS_v3_Hybrid_BMA"], r_t61_26["M1_GALENOS_v3_Hybrid_BMA"],
    )

    print("[4/4] Running 3-Class (VUS-Aware) Multinomial & Ordinal ClinGen Comparators + Exact Integer Oracles...", flush=True)
    vus_aware = run_3class_vus_aware_clingen_comparators(RAW_DIR, n_boot=2000, seed=20261221)

    out = {
        "schema": "galenos-p4-v35-p0-controls",
        "bootstrap_replicates": 2000,
        "bootstrap_seed": 20261221,
        "runtime_seconds": round(time.time() - t0, 2),
        "pre2023_common61_n_cases": len(ext["pre23_22"]),
        "pre2023_common61_n_genes": len(paired37_genes_22),
        "post2024_paired37_n_cases": len(test22_p37),
        "post2024_paired37_n_genes": len(paired37_genes_22),
        "test61_cases_with_post2022_hpo_terms": ext["test61_cases_with_post2022_hpo_terms"],
        "test61_total_post2022_hpo_terms": ext["test61_total_post2022_hpo_terms"],
        "did_and_vocab_split": did_table,
        "paired37_did_with_ci": paired37_did,
        "back_ingestion_forensics": forensics,
        "clingen_3class_vus_aware_comparators": vus_aware,
    }
    p_out = OUT_DIR / "p4_v32_p0_controls.json"
    p_out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"SAVED: {p_out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
