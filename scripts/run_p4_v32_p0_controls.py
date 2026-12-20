#!/usr/bin/env python3
"""P4 v3.2 P0 Controls:
1) Difference-in-Differences (pre-2023 control vs 2024-2025 on the EXACT same 61 common genes)
   plus Vocabulary-Controlled HPO 2026 (2022-resolvable query terms only -> separates term-resolution
   loss from within-gene annotation growth).
2) 3-Class Multinomial & Ordinal 7-Feature Logistic Regression trained on ALL 3,817 development
   variants INCLUDING the 1,020 development ClinGen reference VUS (eliminating binary-only bias).
"""
from __future__ import annotations

import collections
import gzip
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

GALENOS_ROOT = Path(str(Path(__file__).resolve().parents[1] / "data" / "rare19"))
RAW_DIR = GALENOS_ROOT / "raw_public" / "rare19_v2"
OUT_DIR = GALENOS_ROOT / "rare19_v2" / "journal_upgrade_v3"

sys.path.insert(0, str(GALENOS_ROOT))
sys.path.insert(0, str(OUT_DIR))
import run_p4_journal_benchmark as bench
from rare19_v2.acmg_ledger import (
    BENIGN_NONCODING_SOS,
    LOF_CONSEQUENCES,
    build_gene_mechanism_catalog,
    derive_locked_gene_partition,
    score_acmg_variant,
    tune_on_development_genes_only,
)


def extract_pre2023_and_24_25_for_common61(
    zip_path: Path,
    pub_dates_path: Path,
    hgnc_path: Path,
    s22: dict[str, Any],
    s26: dict[str, Any],
    common61_genes: set[str],
    matched_test_cids: set[str],
) -> dict[str, Any]:
    """Extract pre-2023 control cases on the same 61 genes + exact vocabulary-restricted 2024-2025 queries."""
    hgnc_by_id, hgnc_symbols, hgnc_ncbi = {}, set(), {}
    alias_cand: dict[str, set[str]] = collections.defaultdict(set)
    with hgnc_path.open("rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        i_id, i_sym, i_st, i_nc = hdr.index("hgnc_id"), hdr.index("symbol"), hdr.index("status"), hdr.index("entrez_id")
        i_al, i_pr = hdr.index("alias_symbol"), hdr.index("prev_symbol")
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) > max(i_id, i_sym, i_st) and p[i_st] == "Approved":
                sym = p[i_sym]
                hgnc_by_id[p[i_id]] = sym
                hgnc_symbols.add(sym)
                hgnc_ncbi[sym] = p[i_nc].strip() if len(p) > i_nc else ""
                for ci in (i_al, i_pr):
                    if len(p) > ci and p[ci]:
                        for tok in p[ci].strip('"').split("|"):
                            if tok.strip():
                                alias_cand[tok.strip()].add(sym)
    fb_aliases = {t: next(iter(s)) for t, s in alias_cand.items() if t not in hgnc_symbols and len(s) == 1}

    sym22 = {sym: s22["geneByNcbi"].get(nc, sym) if nc else sym for sym, nc in hgnc_ncbi.items()}
    sym26 = {sym: s26["geneByNcbi"].get(nc, sym) if nc else sym for sym, nc in hgnc_ncbi.items()}

    pub_dates = {}
    with pub_dates_path.open("rt", encoding="utf-8") as f:
        f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 2:
                pub_dates[p[0].replace("PMID:", "").strip()] = p[1].strip()

    pre23_22, pre23_26 = [], []
    test61_22terms_on_26 = []  # EXACT 2022-resolvable terms scored against 2026 G2P (zero vocabulary gain!)
    test61_full26_terms = []
    dropped_term_cases = 0
    total_dropped_terms = 0

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".json"):
                continue
            doc = json.loads(zf.read(info))
            pmids = {str(er.get("id", ""))[5:].strip() for er in doc.get("metaData", {}).get("externalReferences", []) if str(er.get("id", "")).startswith("PMID:")}
            if len(pmids) != 1:
                continue
            pmid = next(iter(pmids))
            pdate = pub_dates.get(pmid, "")
            if not pdate:
                continue

            solved_genes: set[str] = set()
            is_solved = False
            for interp in doc.get("interpretations", []):
                if interp.get("progressStatus") == "SOLVED":
                    is_solved = True
                diag = interp.get("diagnosis") or {}
                for gi in diag.get("genomicInterpretations", []):
                    if gi.get("interpretationStatus") in ("CAUSATIVE", "CONTRIBUTORY", None):
                        vd = (gi.get("variantInterpretation") or {}).get("variationDescriptor") or {}
                        gc = vd.get("geneContext") or gi.get("gene") or {}
                        gid, gsym = str(gc.get("valueId", "")), str(gc.get("symbol", ""))
                        if gid in hgnc_by_id:
                            solved_genes.add(hgnc_by_id[gid])
                        elif gsym in hgnc_symbols:
                            solved_genes.add(gsym)
                        elif gsym in fb_aliases:
                            solved_genes.add(fb_aliases[gsym])
            if not is_solved or len(solved_genes) != 1:
                continue
            canon_g = next(iter(solved_genes))
            g22 = sym22.get(canon_g, canon_g)
            g26 = sym26.get(canon_g, canon_g)
            if g22 not in common61_genes:
                continue

            pos22, neg22, pos26, neg26 = [], [], [], []
            for pf in doc.get("phenotypicFeatures", []):
                raw_tid = str((pf.get("type") or {}).get("id", ""))
                c22 = s22["altMap"].get(raw_tid, raw_tid)
                c26 = s26["altMap"].get(raw_tid, raw_tid)
                is_ex = bool(pf.get("excluded"))
                if c22 in s22["ancCache"]:
                    (neg22 if is_ex else pos22).append(c22)
                if c26 in s26["ancCache"]:
                    (neg26 if is_ex else pos26).append(c26)
            p22 = tuple(sorted(set(pos22)))
            n22 = tuple(sorted(set(neg22) - set(p22)))
            p26 = tuple(sorted(set(pos26)))
            n26 = tuple(sorted(set(neg26) - set(p26)))
            if not p22 or not p26:
                continue

            if pdate <= "2022-12-20":
                pre23_22.append((g22, p22, n22, pmid, info.filename))
                pre23_26.append((g26, p26, n26, pmid, info.filename))
            elif info.filename in matched_test_cids:
                # Map p22 terms into 2026 canonical IDs ONLY (no newly introduced 2023-2026 HPO terms!)
                p22_in_26 = tuple(sorted({s26["altMap"].get(t, t) for t in p22 if s26["altMap"].get(t, t) in s26["ancCache"]}))
                n22_in_26 = tuple(sorted({s26["altMap"].get(t, t) for t in n22 if s26["altMap"].get(t, t) in s26["ancCache"]} - set(p22_in_26)))
                if len(p26) > len(p22_in_26):
                    dropped_term_cases += 1
                    total_dropped_terms += (len(p26) - len(p22_in_26))
                test61_22terms_on_26.append((g26, p22_in_26, n22_in_26, pmid, info.filename))
                test61_full26_terms.append((g26, p26, n26, pmid, info.filename))

    return {
        "pre23_22": pre23_22,
        "pre23_26": pre23_26,
        "test61_22terms_on_26": test61_22terms_on_26,
        "test61_full26_terms": test61_full26_terms,
        "test61_cases_with_post2022_hpo_terms": dropped_term_cases,
        "test61_total_post2022_hpo_terms": total_dropped_terms,
    }


def run_3class_vus_aware_clingen_comparators(base: Path) -> dict[str, Any]:
    """Train 3-class Multinomial Logistic Regression (P/LP, VUS, B/LB) and Ordinal Logistic Regression
    on ALL 3,817 development variants (INCLUDING all 1,020 development ClinGen reference VUS!)
    and evaluate on ALL 4,850 held-out variants (3,214 definitive + 1,636 held-out reference VUS)."""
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

    mu = X_dev[:, 1:].mean(axis=0)
    sd = np.maximum(1e-6, X_dev[:, 1:].std(axis=0))

    def std_X(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 1:] = (out[:, 1:] - mu) / sd
        return out

    Xd, Xh = std_X(X_dev), std_X(X_held)
    d = Xd.shape[1]

    # 1) 3-Class Multinomial Softmax Logistic Regression (class-0 reference W_0 = 0, fit W_1 and W_2)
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

    # 2) Proportional-Odds Ordinal Logistic Regression (B/LB < VUS < P/LP)
    def fit_ordinal(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 0.005) -> tuple[np.ndarray, float, float]:
        # params: [beta (d-1), c0, log_gap] so c1 = c0 + exp(log_gap)
        def loss(params: np.ndarray) -> float:
            beta = params[: d - 1]
            c0 = params[d - 1]
            c1 = c0 + math.exp(min(10.0, params[d]))
            eta = X_tr[:, 1:] @ beta
            q0 = 1.0 / (1.0 + np.exp(-np.clip(c0 - eta, -25.0, 25.0)))  # P(Y <= 0)
            q1 = 1.0 / (1.0 + np.exp(-np.clip(c1 - eta, -25.0, 25.0)))  # P(Y <= 1)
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

    # Also compute 5-fold gene-grouped OOF for multinomial to tune high-confidence P(PLP)>=t_p, P(BLB)>=t_b cutoffs
    uniq_dg = sorted(dev_set)
    oof_mn = np.zeros((len(y_dev), 3), dtype=np.float64)
    for fold in range(5):
        vg = set(uniq_dg[fold::5])
        vm = np.array([gg in vg for gg in g_dev])
        wf = fit_multinomial(Xd[~vm], y_dev[~vm], l2=0.005)
        oof_mn[vm] = predict_multinomial(Xd[vm], wf)

    # Dev-tune strict safety thresholds matching ACMG-28 (~98.5% definitive called accuracy AND <=10% dev VUS overcall!)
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

    def summarize_3class(name: str, P: np.ndarray, pred_cls: np.ndarray) -> dict[str, Any]:
        # Definitive binary score: P(PLP) / (P(PLP) + P(BLB))
        def_m = y_held != 1
        y_def = (y_held[def_m] == 2).astype(np.int32)
        s_def = P[def_m, 2] / np.maximum(1e-12, P[def_m, 2] + P[def_m, 0])
        auroc = bench._auroc(y_def, s_def)
        auprc = bench._auprc(y_def, s_def)

        # Gene-macro AUROC
        g_aucs = []
        for g in sorted(held_set):
            gm = (g_held == g) & def_m
            yg = (y_held[gm] == 2).astype(np.int32)
            if yg.sum() > 0 and (1 - yg).sum() > 0:
                sg = P[gm, 2] / np.maximum(1e-12, P[gm, 2] + P[gm, 0])
                g_aucs.append(bench._auroc(yg, sg))

        called = pred_cls[def_m] != 1
        strict_ok = int(((pred_cls[def_m] == y_held[def_m]) & called).sum())
        def_wrong = int(((pred_cls[def_m] != y_held[def_m]) & called).sum())
        vus_m = y_held == 1
        vus_plp = int((pred_cls[vus_m] == 2).sum())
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
            "gene_macro_auroc": round(float(np.mean(g_aucs)), 4),
            "auprc_definitive": round(auprc, 4),
            "strict_definitive_concordance_pct": round(100.0 * strict_ok / int(def_m.sum()), 2),
            "definitive_call_rate_pct": round(100.0 * int(called.sum()) / int(def_m.sum()), 2),
            "definitive_called_accuracy_pct": round(100.0 * strict_ok / max(1, int(called.sum())), 2),
            "definitive_discordant_n": def_wrong,
            "ref_vus_kept_vus_pct": round(100.0 * vus_kept / int(vus_m.sum()), 2),
            "ref_vus_overcalled_plp_n": vus_plp,
            "ref_vus_overcalled_plp_pct": round(100.0 * vus_plp / int(vus_m.sum()), 2),
            "ref_vus_called_blb_n": vus_blb,
            "ref_vus_called_blb_pct": round(100.0 * vus_blb / int(vus_m.sum()), 2),
            "confusion_3x3": cm,
        }

    # Also compute 5-fold gene-grouped OOF for Ordinal 3-Class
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

    # Binary LogReg (dev definitive only) for oracle Pareto upper-bound comparison
    dm_bin = y_dev != 1
    Xdb, ydb = Xd[dm_bin], (y_dev[dm_bin] == 2).astype(np.float64)

    def _loss_bin(w: np.ndarray) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(Xdb @ w, -25.0, 25.0)))
        return float(-np.mean(ydb * np.log(p + 1e-12) + (1.0 - ydb) * np.log(1.0 - p + 1e-12)) + 0.005 * float(np.sum(w[1:] ** 2)))

    wb_bin = minimize(_loss_bin, np.zeros(d), method="BFGS").x
    p_bin_h = 1.0 / (1.0 + np.exp(-np.clip(Xh @ wb_bin, -25.0, 25.0)))
    P_bin_held = np.column_stack([1.0 - p_bin_h, np.zeros_like(p_bin_h), p_bin_h])

    def oracle_pareto_ceiling(P: np.ndarray) -> dict[str, Any]:
        is_p, is_b, is_v = (y_held == 2), (y_held == 0), (y_held == 1)
        best_conc = {"conc_pct": 0.0, "vus_plp_pct": 0.0, "called_acc_pct": 0.0, "discordant_n": 0, "t_plp": 0.0, "t_blb": 0.0}
        min_vus = {"vus_plp_pct": 100.0, "conc_pct": 0.0, "called_acc_pct": 0.0, "t_plp": 0.0, "t_blb": 0.0}
        for tp in np.linspace(0.30, 0.995, 140):
            pp = P[:, 2] >= tp
            vp = 100.0 * int((pp & is_v).sum()) / int(is_v.sum())
            tp_p = int((pp & is_p).sum())
            fp_p = int((pp & is_b).sum())
            for tb in np.linspace(0.30, 0.995, 140):
                pb_ = (P[:, 0] >= tb) & (~pp)
                tp_b = int((pb_ & is_b).sum())
                fp_b = int((pb_ & is_p).sum())
                conc = 100.0 * (tp_p + tp_b) / int((is_p | is_b).sum())
                called = tp_p + tp_b + fp_p + fp_b
                acc = 100.0 * (tp_p + tp_b) / called if called else 0.0
                if vp <= 8.802 and acc >= 97.5 and conc > best_conc["conc_pct"]:
                    best_conc = {
                        "conc_pct": round(conc, 2), "vus_plp_pct": round(vp, 2), "called_acc_pct": round(acc, 2),
                        "discordant_n": fp_p + fp_b, "t_plp": round(float(tp), 3), "t_blb": round(float(tb), 3),
                    }
                if conc >= 70.10 and acc >= 97.5 and vp < min_vus["vus_plp_pct"]:
                    min_vus = {
                        "vus_plp_pct": round(vp, 2), "conc_pct": round(conc, 2), "called_acc_pct": round(acc, 2),
                        "t_plp": round(float(tp), 3), "t_blb": round(float(tb), 3),
                    }
        return {"max_conc_at_vus_le_880_acc_ge_975": best_conc, "min_vus_at_conc_ge_7010_acc_ge_975": min_vus}

    # Evaluate: (a) 3-class Multinomial argmax, (b) 3-class Multinomial dev-tuned VUS-safe cutoffs,
    # (c) 3-class Multinomial Tavtigian 0.90 cutoff, (d) Ordinal argmax, (e) Ordinal dev-tuned VUS-safe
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
        "dev_training_n_all_3classes": int(len(y_dev)),
        "dev_training_counts": {"B/LB": int((y_dev == 0).sum()), "VUS": int((y_dev == 1).sum()), "P/LP": int((y_dev == 2).sum())},
        "dev_tuned_safe_cutoffs": {"p_plp_min": round(best_tp, 3), "p_blb_min": round(best_tb, 3), "dev_oof_conc": round(best_score, 4)},
        "dev_tuned_ordinal_safe_cutoffs": {"p_plp_min": round(best_ord_tp, 3), "p_blb_min": round(best_ord_tb, 3), "dev_oof_conc": round(best_ord_score, 4)},
        "oracle_pareto_bounds": {
            "Binary_LogReg": oracle_pareto_ceiling(P_bin_held),
            "Multinomial_3Class": oracle_pareto_ceiling(P_mn_held),
            "Ordinal_3Class": oracle_pareto_ceiling(P_ord_held),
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
    t0 = time.time()
    main_json = json.loads((OUT_DIR / "p4_journal_benchmark_v3.json").read_text())

    print("[1/3] Loading HPO 2022 & 2026 snapshots...", flush=True)
    s22 = bench.load_unified_hpo_snapshot(RAW_DIR / "hp.obo", RAW_DIR / "genes_to_phenotype.txt", "v2022-12-15")
    s26 = bench.load_unified_hpo_snapshot(RAW_DIR / "hpo_2026_09_01/hp.obo", RAW_DIR / "hpo_2026_09_01/genes_to_phenotype.txt", "v2026-09-01")

    c22 = bench.extract_phenopackets_with_negated(RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv", s22, use_ncbi_id_map=True)
    test22 = c22["test_2024_2025"]
    matched_cids = {x[4] for x in test22}
    common61_genes = {x[0] for x in test22 if x[0] in s22["geneToIdx"]}
    print(f"  Common 61 genes count={len(common61_genes)}", flush=True)

    print("[2/3] Running Pre-2023 DiD control & Vocabulary-Fixed (2022-terms-only on 2026 G2P) split...", flush=True)
    ext = extract_pre2023_and_24_25_for_common61(
        RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv",
        s22, s26, common61_genes, matched_cids
    )
    print(f"  Pre-2023 control on same 61 genes: n={len(ext['pre23_22'])} cases across {len({x[0] for x in ext['pre23_22']})} genes", flush=True)
    print(f"  2024-2025 Common-61 cases with >=1 post-2022 HPO term: {ext['test61_cases_with_post2022_hpo_terms']}/{len(ext['test61_full26_terms'])} (total new terms={ext['test61_total_post2022_hpo_terms']})", flush=True)

    r_pre22 = bench.compute_all_ranks_for_cohort(ext["pre23_22"], s22)
    r_pre26 = bench.compute_all_ranks_for_cohort(ext["pre23_26"], s26)
    s_pre22 = bench.summarize_ranks_with_cluster_bootstrap(ext["pre23_22"], r_pre22)
    s_pre26 = bench.summarize_ranks_with_cluster_bootstrap(ext["pre23_26"], r_pre26)

    r_t61_22terms26 = bench.compute_all_ranks_for_cohort(ext["test61_22terms_on_26"], s26)
    s_t61_22terms26 = bench.summarize_ranks_with_cluster_bootstrap(ext["test61_22terms_on_26"], r_t61_22terms26)

    # Exact paired 37-gene DiD (exact same 37 genes appearing in BOTH Pre-2023 AND 2024-2025)
    # with 1,000 paired gene-cluster bootstrap 95% CIs!
    paired37_genes = sorted({x[0] for x in ext["pre23_22"]})
    paired37_set = set(paired37_genes)
    test22_c61 = [x for x in test22 if x[0] in common61_genes]
    test22_p37_idx = [i for i, x in enumerate(test22_c61) if x[0] in paired37_set]
    test26_p37_idx = [i for i, x in enumerate(ext["test61_full26_terms"]) if x[0] in paired37_set]
    test22_p37 = [test22_c61[i] for i in test22_p37_idx]
    test26_p37 = [ext["test61_full26_terms"][i] for i in test26_p37_idx]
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
    boot_idx = rng_did.integers(0, len(paired37_genes), size=(1000, len(paired37_genes)))
    for m in r_pre22:
        g_pre22 = _per_gene_top5(ext["pre23_22"], np.asarray(r_pre22[m]), paired37_genes)
        g_pre26 = _per_gene_top5(ext["pre23_26"], np.asarray(r_pre26[m]), paired37_genes)
        g_post22 = _per_gene_top5(test22_p37, np.asarray(r_p37_post22[m]), paired37_genes)
        g_post26 = _per_gene_top5(test26_p37, np.asarray(r_p37_post26[m]), paired37_genes)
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

    print("[3/3] Running 3-Class (VUS-Aware) Multinomial & Ordinal ClinGen Comparators...", flush=True)
    vus_aware = run_3class_vus_aware_clingen_comparators(RAW_DIR)

    out = {
        "schema": "galenos-p4-v32-p0-controls",
        "runtime_seconds": round(time.time() - t0, 2),
        "pre2023_common61_n_cases": len(ext["pre23_22"]),
        "pre2023_common61_n_genes": len({x[0] for x in ext["pre23_22"]}),
        "post2024_paired37_n_cases": len(test22_p37),
        "post2024_paired37_n_genes": len(paired37_genes),
        "test61_cases_with_post2022_hpo_terms": ext["test61_cases_with_post2022_hpo_terms"],
        "test61_total_post2022_hpo_terms": ext["test61_total_post2022_hpo_terms"],
        "did_and_vocab_split": did_table,
        "paired37_did_with_ci": paired37_did,
        "clingen_3class_vus_aware_comparators": vus_aware,
    }
    p_out = OUT_DIR / "p4_v32_p0_controls.json"
    p_out.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"SAVED: {p_out} ({time.time()-t0:.1f}s)")

    print("\n=== P0 #1: PRE-2023 CONTROL vs 2024-2025 (EXACT PAIRED 37 GENES) — DiD WITH 95% BOOTSTRAP CI ===")
    print(f"  Paired 37 genes: Pre-2023 n={len(ext['pre23_22'])}, 2024-2025 n={len(test22_p37)}")
    for m in ["M1_GALENOS_v3_Hybrid_BMA", "B3_Resnik_Sym_BMA", "B4_Lin_Sym_BMA", "B2_Phenomizer_Resnik_Asym", "B5a_Phrank_Gene", "B5b_Phrank_Disease", "B6a_LIRICAL_Bayes_PosOnly", "B6b_LIRICAL_Bayes_PosNeg"]:
        p37 = paired37_did[m]
        print(f"  {m:28s} | Pre37: {p37['pre23_gm_2022']:5.1f}->{p37['pre23_gm_2026']:5.1f} ({p37['pre23_delta_gm']:+5.1f}) | Post37: {p37['post24_p37_gm_2022']:5.1f}->{p37['post24_p37_gm_2026']:5.1f} ({p37['post24_p37_delta_gm']:+5.1f}) | Paired37 DiD: {p37['paired37_did_gm_pp']:+6.2f} {p37['paired37_did_gm_ci95']}")

    print("\n=== P0 #1: PRE-2023 CONTROL vs 2024-2025 (SAME 61 GENES) — DiD & VOCABULARY SPLIT ===")
    print(f"{'Method':28s} | {'Pre23GM 22->26 (d)':>18s} | {'Post24GM 22->26vf->26f':>22s} | {'Annot+':>6s} {'Vocab+':>6s} | {'DiD-GM':>7s}")
    print("-" * 102)
    for m in ["M1_GALENOS_v3_Hybrid_BMA", "B3_Resnik_Sym_BMA", "B4_Lin_Sym_BMA", "B2_Phenomizer_Resnik_Asym", "B5a_Phrank_Gene", "B5b_Phrank_Disease", "B6a_LIRICAL_Bayes_PosOnly", "B6b_LIRICAL_Bayes_PosNeg"]:
        d = did_table[m]
        print(f"{m:28s} | {d['pre23_gm_2022']:5.1f}->{d['pre23_gm_2026']:5.1f} ({d['pre23_gm_delta']:+5.1f}) | {d['post24_gm_2022']:5.1f}->{d['post24_gm_2026_vocabfixed']:5.1f}->{d['post24_gm_2026_full']:5.1f} | {d['post24_gm_annot_only']:+6.2f} {d['post24_gm_vocab_only']:+6.2f} | {d['did_gm_pp']:+7.2f}")

    print("\n=== P0 #2: 3-CLASS VUS-AWARE COMPARATORS (TRAINED ON ALL 3,817 DEV INCL. 1,020 VUS!) ===")
    print("Dev-tuned safe cutoffs:", vus_aware["dev_tuned_safe_cutoffs"])
    print(f"{'Model':34s} | {'AUROC':>6s} {'GM-AUC':>6s} {'Strict%':>7s} {'CallAcc':>7s} {'VUS>PLP':>12s} {'VUS>BLB':>12s} {'VUSKept':>7s}")
    print("-" * 108)
    for m, r in vus_aware["models"].items():
        print(f"{m:34s} | {r['auroc_definitive']:6.4f} {r['gene_macro_auroc']:6.4f} {r['strict_definitive_concordance_pct']:7.2f} {r['definitive_called_accuracy_pct']:7.2f} {r['ref_vus_overcalled_plp_n']:4d} ({r['ref_vus_overcalled_plp_pct']:5.2f}%) {r['ref_vus_called_blb_n']:4d} ({r['ref_vus_called_blb_pct']:5.2f}%) {r['ref_vus_kept_vus_pct']:6.2f}%")


if __name__ == "__main__":
    main()
