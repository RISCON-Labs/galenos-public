#!/usr/bin/env python3
"""GALENOS P4 (RARE19) Journal-Grade Benchmark, External Baselines & Ablation Suite (CSR-Optimized).

Implements strict temporal evaluation (HPO v2022-12-15 vs HPO v2026-09-01) across
13 phenotype ranking methods (annotation-breadth prior, direct HPO Jaccard, Phenomizer
asymmetric Resnik, symmetric Resnik BMA, symmetric Lin BMA, Phrank-Gene, Phrank-Disease,
LIRICAL-style Bayesian LR positive-only and positive+excluded, GALENOS v3 Hybrid BMA,
and 3 v3 ablations), with exact case-ID matched 2022/2026 denominators, case-weighted
and gene-macro metrics, and 2,000-replicate gene-cluster bootstrap 95% CIs.

Also runs full 40-gene (20-dev / 20-blind, n=8,667) ClinGen variant auditing:
complete 3x5 confusion matrices including all 1,636 blind Reference VUS variants,
external/simple comparators (gnomAD AF-only, Pejaver REVEL-only, 4-feature dev-trained
logistic regression), circularity ablations (no ClinVar codons, no in-silico scores,
no gene-mechanism filter), calibration slope / O:E / decision-curve analysis (DCA),
and exhaustive 37-LoF-gene PVS1 false-positive forensics.

Zero raw hospital PHI. 100% deterministic lightweight CPU execution (~10-20s).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import rankdata

GALENOS_ROOT = Path(os.environ.get("GALENOS_ROOT", "/Volumes/RISCON Labs/GALENOS")).resolve()
RAW_DIR = GALENOS_ROOT / "raw_public" / "rare19_v2"
OUT_DIR = GALENOS_ROOT / "rare19_v2" / "journal_upgrade_v3"


def configure_paths(galenos_root: str | Path | None = None) -> None:
    global GALENOS_ROOT, RAW_DIR, OUT_DIR
    if galenos_root is not None:
        GALENOS_ROOT = Path(galenos_root).expanduser().resolve()
        RAW_DIR = GALENOS_ROOT / "raw_public" / "rare19_v2"
        OUT_DIR = GALENOS_ROOT / "rare19_v2" / "journal_upgrade_v3"
    if str(GALENOS_ROOT) not in sys.path:
        sys.path.insert(0, str(GALENOS_ROOT))


def compute_input_sha256_digests(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute exact SHA-256 hex digests and byte sizes of all raw public input files."""
    files = {
        "phenopackets_v0_1_27_zip": raw_dir / "phenopackets.zip",
        "publication_dates_tsv": raw_dir / "publication-dates.tsv",
        "hgnc_2022_10_01_tsv": raw_dir / "hgnc-20221001.tsv",
        "hpo_v2022_12_15_obo": raw_dir / "hp.obo",
        "hpo_v2022_12_15_g2p": raw_dir / "genes_to_phenotype.txt",
        "hpo_v2026_09_01_obo": raw_dir / "hpo_2026_09_01" / "hp.obo",
        "hpo_v2026_09_01_g2p": raw_dir / "hpo_2026_09_01" / "genes_to_phenotype.txt",
        "clingen_truth_json_gz": raw_dir / "clingen-truth.json.gz",
        "clingen_knowledge_json_gz": raw_dir / "knowledge.json.gz",
        "clingen_literature_json_gz": raw_dir / "literature.json.gz",
    }
    out: dict[str, dict[str, Any]] = {}
    for key, path in files.items():
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[key] = {
            "relative_path": path.relative_to(raw_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": h.hexdigest(),
        }
    return out

sys.path.insert(0, str(GALENOS_ROOT))
from rare19_v2.acmg_ledger import (
    BENIGN_NONCODING_SOS,
    LOF_CONSEQUENCES,
    build_gene_mechanism_catalog,
    classify_acmg_points,
    derive_locked_gene_partition,
    score_acmg_variant,
    tune_on_development_genes_only,
)

HPO_FREQ_MAP = {
    "HP:0040280": 0.99,   # Obligate (100%)
    "HP:0040281": 0.895,  # Very frequent (80-99%)
    "HP:0040282": 0.545,  # Frequent (30-79%)
    "HP:0040283": 0.17,   # Occasional (5-29%)
    "HP:0040284": 0.025,  # Very rare (1-4%)
    "HP:0040285": 0.0,    # Excluded (0%)
}


def parse_frequency(raw: str) -> float:
    s = raw.strip()
    if not s or s == "-":
        return 0.50
    if s in HPO_FREQ_MAP:
        return HPO_FREQ_MAP[s]
    if "/" in s:
        try:
            num_s, den_s = s.split("/", 1)
            num, den = float(num_s), float(den_s)
            if den > 0:
                return max(0.01, min(0.99, (num + 0.5) / (den + 1.0)))
        except ValueError:
            return 0.50
    if s.endswith("%"):
        try:
            pct = float(s[:-1]) / 100.0
            return max(0.01, min(0.99, pct))
        except ValueError:
            return 0.50
    return 0.50


def _csr_row_max(csr: sparse.csr_matrix, col_vals: np.ndarray) -> np.ndarray:
    """Fast exact row-wise max of col_vals[csr.indices] with zero padding overhead."""
    n_rows = csr.shape[0]
    out = np.zeros(n_rows, dtype=np.float32)
    indptr = csr.indptr
    non_empty = indptr[:-1] < indptr[1:]
    if not np.any(non_empty):
        return out
    starts = indptr[:-1][non_empty]
    out[non_empty] = np.maximum.reduceat(col_vals[csr.indices], starts)
    return out


def load_unified_hpo_snapshot(obo_path: Path, g2p_path: Path, label: str) -> dict[str, Any]:
    """Schema-aware parser supporting both HPO 2022 (9-col) and HPO 2026 (6-col) G2P files."""
    parents: dict[str, list[str]] = {}
    alt_map: dict[str, str] = {}
    cur_id: str | None = None
    obsolete = False

    with obo_path.open("rt", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line == "[Term]":
                cur_id = None
                obsolete = False
            elif line.startswith("[") and line.endswith("]"):
                cur_id = None
            elif line.startswith("id: HP:"):
                cur_id = line[4:].strip()
                parents.setdefault(cur_id, [])
            elif cur_id and line == "is_obsolete: true":
                obsolete = True
                parents.pop(cur_id, None)
            elif cur_id and not obsolete and line.startswith("is_a: HP:"):
                parents[cur_id].append(line[6:].split("!")[0].strip())
            elif cur_id and line.startswith("alt_id: HP:"):
                alt_map[line[8:].strip()] = cur_id

    anc_cache: dict[str, frozenset[str]] = {}

    def get_ancestors(tid: str) -> frozenset[str]:
        cached = anc_cache.get(tid)
        if cached is not None:
            return cached
        acc = {tid}
        for p in parents.get(tid, ()):
            if p in parents:
                acc |= get_ancestors(p)
        res = frozenset(acc)
        anc_cache[tid] = res
        return res

    for tid in list(parents.keys()):
        get_ancestors(tid)

    gene_direct: dict[str, set[str]] = collections.defaultdict(set)
    dis_direct: dict[str, set[str]] = collections.defaultdict(set)
    dis_term_freq: dict[str, dict[str, float]] = collections.defaultdict(dict)
    gene_diseases: dict[str, set[str]] = collections.defaultdict(set)
    gene_by_ncbi: dict[str, str] = {}
    g2p_rows = 0
    schema_cols = 0

    with g2p_path.open("rt", encoding="utf-8") as f:
        for raw in f:
            if raw.startswith("#") or raw.startswith("ncbi_gene_id\t"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            g2p_rows += 1
            if schema_cols == 0:
                schema_cols = len(parts)
            ncbi_id = parts[0].strip()
            gsym = parts[1].strip()
            canon = alt_map.get(parts[2].strip(), parts[2].strip())
            if canon not in anc_cache:
                continue
            gene_by_ncbi[ncbi_id] = gsym
            if len(parts) >= 9:
                f_raw = parts[5].strip() or parts[4].strip()
                did = parts[8].strip() or f"GENE:{gsym}"
            elif len(parts) >= 6:
                f_raw = parts[4].strip()
                did = parts[5].strip() or f"GENE:{gsym}"
            else:
                f_raw = ""
                did = f"GENE:{gsym}"

            if f_raw == "HP:0040285":
                continue
            freq_val = parse_frequency(f_raw)
            gene_direct[gsym].add(canon)
            dis_direct[did].add(canon)
            if freq_val > dis_term_freq[did].get(canon, 0.0):
                dis_term_freq[did][canon] = freq_val
            gene_diseases[gsym].add(did)

    all_genes = sorted(gene_direct.keys())
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    n_genes = len(all_genes)

    dis_list = sorted(dis_direct.keys())
    dis_to_idx = {d: i for i, d in enumerate(dis_list)}
    n_dis = len(dis_list)

    gene_anc: list[frozenset[str]] = []
    term_df_gene: dict[str, int] = collections.defaultdict(int)
    for g in all_genes:
        aset: set[str] = set()
        for t in gene_direct[g]:
            aset |= anc_cache[t]
        fset = frozenset(aset)
        gene_anc.append(fset)
        for a in fset:
            term_df_gene[a] += 1

    dis_anc: list[frozenset[str]] = []
    term_df_dis: dict[str, int] = collections.defaultdict(int)
    dis_anc_freq: list[dict[str, float]] = []
    for d in dis_list:
        aset = set()
        afreq: dict[str, float] = {}
        for t, fv in dis_term_freq[d].items():
            for a in anc_cache[t]:
                aset.add(a)
                if fv > afreq.get(a, 0.0):
                    afreq[a] = fv
        fset = frozenset(aset)
        dis_anc.append(fset)
        dis_anc_freq.append(afreq)
        for a in fset:
            term_df_dis[a] += 1

    max_ic_g = math.log10((n_genes + 1.0) / 0.5)
    term_ic_g = {t: -math.log10((df + 0.5) / (n_genes + 1.0)) for t, df in term_df_gene.items()}
    max_ic_d = math.log((n_dis + 1.0) / 0.5)
    term_ic_d = {t: -math.log((df + 0.5) / (n_dis + 1.0)) for t, df in term_df_dis.items()}

    def compute_phrank_marginal_ic(entity_anc: list[frozenset[str]], term_df: dict[str, int]) -> dict[str, float]:
        term_entities: dict[str, set[int]] = collections.defaultdict(set)
        for idx, aset in enumerate(entity_anc):
            for t in aset:
                term_entities[t].add(idx)
        n_ent = len(entity_anc)
        marg_ic: dict[str, float] = {}
        for t, df in term_df.items():
            ps = [p for p in parents.get(t, ()) if p in term_entities]
            if not ps:
                p_count = n_ent
            elif len(ps) == 1:
                p_count = len(term_entities[ps[0]])
            else:
                inter = set(term_entities[ps[0]])
                for p in ps[1:]:
                    inter &= term_entities[p]
                p_count = max(df, len(inter))
            ratio = (df + 0.5) / (p_count + 0.5)
            marg_ic[t] = max(0.0, -math.log(min(1.0, ratio)))
        return marg_ic

    phrank_ic_gene = compute_phrank_marginal_ic(gene_anc, term_df_gene)
    phrank_ic_dis = compute_phrank_marginal_ic(dis_anc, term_df_dis)

    direct_terms = sorted({t for g in all_genes for t in gene_direct[g]})
    dt_to_idx = {t: i for i, t in enumerate(direct_terms)}
    n_dt = len(direct_terms)
    dt_ic_g = np.array([term_ic_g.get(dt, max_ic_g) for dt in direct_terms], dtype=np.float32)
    dt_ic_d = np.array([term_ic_d.get(dt, max_ic_d) for dt in direct_terms], dtype=np.float32)

    anc_to_dt_lists: dict[str, list[int]] = collections.defaultdict(list)
    for di, dt in enumerate(direct_terms):
        for a in anc_cache[dt]:
            anc_to_dt_lists[a].append(di)
    anc_to_dt = {a: np.asarray(v, dtype=np.int32) for a, v in anc_to_dt_lists.items()}

    # Build sparse CSR matrices for genes x direct_terms and diseases x direct_terms
    g_rows, g_cols = [], []
    for gi, g in enumerate(all_genes):
        for t in sorted(gene_direct[g]):
            g_rows.append(gi)
            g_cols.append(dt_to_idx[t])
    gene_csr = sparse.csr_matrix(
        (np.ones(len(g_rows), dtype=np.float64), (g_rows, g_cols)),
        shape=(n_genes, n_dt),
    )
    gene_dt_lens = np.asarray(gene_csr.sum(axis=1)).ravel()

    d_rows, d_cols = [], []
    for di, d in enumerate(dis_list):
        for t in sorted(dis_direct[d]):
            d_rows.append(di)
            d_cols.append(dt_to_idx[t])
    dis_csr = sparse.csr_matrix(
        (np.ones(len(d_rows), dtype=np.float64), (d_rows, d_cols)),
        shape=(n_dis, n_dt),
    )
    dis_dt_lens = np.asarray(dis_csr.sum(axis=1)).ravel()

    pair_g, pair_d = [], []
    for gi, g in enumerate(all_genes):
        for d in sorted(gene_diseases[g]):
            pair_g.append(gi)
            pair_d.append(dis_to_idx[d])
    pair_g_arr = np.asarray(pair_g, dtype=np.int32)
    pair_d_arr = np.asarray(pair_d, dtype=np.int32)

    anc_to_genes: dict[str, np.ndarray] = {}
    tmp_g: dict[str, list[int]] = collections.defaultdict(list)
    for gi, aset in enumerate(gene_anc):
        for a in aset:
            tmp_g[a].append(gi)
    for a, lst in tmp_g.items():
        anc_to_genes[a] = np.asarray(lst, dtype=np.int32)

    anc_to_dis: dict[str, np.ndarray] = {}
    anc_to_dis_freq: dict[str, np.ndarray] = {}
    tmp_d: dict[str, list[int]] = collections.defaultdict(list)
    tmp_df: dict[str, list[float]] = collections.defaultdict(list)
    for di, afreq in enumerate(dis_anc_freq):
        for a, fv in afreq.items():
            tmp_d[a].append(di)
            tmp_df[a].append(fv)
    for a, lst in tmp_d.items():
        anc_to_dis[a] = np.asarray(lst, dtype=np.int32)
        anc_to_dis_freq[a] = np.asarray(tmp_df[a], dtype=np.float64)

    direct_to_dis: dict[str, np.ndarray] = {}
    tmp_dd: dict[str, list[int]] = collections.defaultdict(list)
    for di, d in enumerate(dis_list):
        for t in dis_direct[d]:
            tmp_dd[t].append(di)
    for t, lst in tmp_dd.items():
        direct_to_dis[t] = np.asarray(lst, dtype=np.int32)

    bg_prob_dis = {t: (df + 0.5) / (n_dis + 1.0) for t, df in term_df_dis.items()}

    return {
        "label": label,
        "schemaCols": schema_cols,
        "activeTerms": len(parents),
        "g2pRows": g2p_rows,
        "allGenes": all_genes,
        "geneToIdx": gene_to_idx,
        "geneByNcbi": gene_by_ncbi,
        "disList": dis_list,
        "nGenes": n_genes,
        "nDis": n_dis,
        "nDt": n_dt,
        "ancCache": anc_cache,
        "altMap": alt_map,
        "termIcG": term_ic_g,
        "maxIcG": max_ic_g,
        "termIcD": term_ic_d,
        "maxIcD": max_ic_d,
        "phrankIcG": phrank_ic_gene,
        "phrankIcD": phrank_ic_dis,
        "dtIcG": dt_ic_g,
        "dtIcD": dt_ic_d,
        "ancToDt": anc_to_dt,
        "geneCsr": gene_csr,
        "geneDtLens": gene_dt_lens,
        "disCsr": dis_csr,
        "disDtLens": dis_dt_lens,
        "pairG": pair_g_arr,
        "pairD": pair_d_arr,
        "ancToGenes": anc_to_genes,
        "ancToDis": anc_to_dis,
        "ancToDisFreq": anc_to_dis_freq,
        "directToDis": direct_to_dis,
        "bgProbDis": bg_prob_dis,
        "geneDirect": {g: frozenset(gene_direct[g]) for g in all_genes},
    }


def extract_phenopackets_with_negated(
    zip_path: Path,
    pub_dates_path: Path,
    hgnc_path: Path,
    snap: dict[str, Any],
    use_ncbi_id_map: bool = True,
) -> dict[str, Any]:
    """Extract solved phenopackets preserving case_id, positive HPOs, and excluded(negated) HPOs."""
    hgnc_by_id: dict[str, str] = {}
    hgnc_symbols: set[str] = set()
    hgnc_ncbi: dict[str, str] = {}
    alias_cand: dict[str, set[str]] = collections.defaultdict(set)
    with hgnc_path.open("rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        i_id, i_sym, i_st, i_nc = hdr.index("hgnc_id"), hdr.index("symbol"), hdr.index("status"), hdr.index("entrez_id")
        i_al = hdr.index("alias_symbol") if "alias_symbol" in hdr else -1
        i_pr = hdr.index("prev_symbol") if "prev_symbol" in hdr else -1
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) > max(i_id, i_sym, i_st) and p[i_st] == "Approved":
                sym = p[i_sym]
                hgnc_by_id[p[i_id]] = sym
                hgnc_symbols.add(sym)
                hgnc_ncbi[sym] = p[i_nc].strip() if len(p) > i_nc else ""
                for ci in (i_al, i_pr):
                    if ci >= 0 and len(p) > ci and p[ci]:
                        for tok in p[ci].strip('"').split("|"):
                            if tok.strip():
                                alias_cand[tok.strip()].add(sym)
    fb_aliases = {t: next(iter(s)) for t, s in alias_cand.items() if t not in hgnc_symbols and len(s) == 1}

    gene_by_ncbi = snap["geneByNcbi"]
    sym_to_snap: dict[str, str] = {}
    for sym, nc in hgnc_ncbi.items():
        if use_ncbi_id_map and nc and nc in gene_by_ncbi:
            sym_to_snap[sym] = gene_by_ncbi[nc]
        else:
            sym_to_snap[sym] = sym

    pub_dates: dict[str, str] = {}
    with pub_dates_path.open("rt", encoding="utf-8") as f:
        f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 2:
                pub_dates[p[0].replace("PMID:", "").strip()] = p[1].strip()

    alt_map = snap["altMap"]
    anc_cache = snap["ancCache"]
    # Record format: (pdate, pmid, cid, snap_gene, canon_gene, calls, pos_t, neg_t)
    eligible: list[tuple[str, str, str, str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    zip_total_entries = 0
    zip_json_cases = 0
    cases_with_excluded_raw = 0
    total_excluded_raw = 0
    single_pmid_with_date = 0

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            zip_total_entries += 1
            if not info.filename.endswith(".json"):
                continue
            zip_json_cases += 1
            doc = json.loads(zf.read(info))
            ex_cnt = sum(1 for pf in doc.get("phenotypicFeatures", []) if pf.get("excluded"))
            if ex_cnt > 0:
                cases_with_excluded_raw += 1
                total_excluded_raw += ex_cnt
            pmids = {
                str(er.get("id", ""))[5:].strip()
                for er in doc.get("metaData", {}).get("externalReferences", [])
                if str(er.get("id", "")).startswith("PMID:")
            }
            if len(pmids) != 1:
                continue
            pmid = next(iter(pmids))
            pdate = pub_dates.get(pmid, "")
            if not pdate:
                continue
            single_pmid_with_date += 1

            pos_terms, neg_terms = [], []
            for pf in doc.get("phenotypicFeatures", []):
                raw_tid = str((pf.get("type") or {}).get("id", ""))
                canon = alt_map.get(raw_tid, raw_tid)
                if canon not in anc_cache:
                    continue
                if pf.get("excluded"):
                    neg_terms.append(canon)
                else:
                    pos_terms.append(canon)
            pos_t = tuple(sorted(set(pos_terms)))
            neg_t = tuple(sorted(set(neg_terms) - set(pos_terms)))
            if not pos_t:
                continue

            solved_genes: set[str] = set()
            calls: list[str] = []
            is_solved = False
            for interp in doc.get("interpretations", []):
                if interp.get("progressStatus") == "SOLVED":
                    is_solved = True
                diag = interp.get("diagnosis") or {}
                for gi in diag.get("genomicInterpretations", []):
                    if gi.get("interpretationStatus") in ("CAUSATIVE", "CONTRIBUTORY", None):
                        vd = (gi.get("variantInterpretation") or {}).get("variationDescriptor") or {}
                        calls.append(str(vd.get("id", "")))
                        gc = vd.get("geneContext") or gi.get("gene") or {}
                        gid = str(gc.get("valueId", ""))
                        gsym = str(gc.get("symbol", ""))
                        if gid in hgnc_by_id:
                            solved_genes.add(hgnc_by_id[gid])
                        elif gsym in hgnc_symbols:
                            solved_genes.add(gsym)
                        elif gsym in fb_aliases:
                            solved_genes.add(fb_aliases[gsym])
            if not is_solved or len(solved_genes) != 1:
                continue
            canon_gene = next(iter(solved_genes))
            snap_gene = sym_to_snap.get(canon_gene, canon_gene)
            eligible.append((pdate, pmid, info.filename, snap_gene, canon_gene, tuple(sorted(calls)), pos_t, neg_t))

    # Strictly order-independent period-set deduplication:
    # 1) Canonical sort by (pub_date, pmid, case_id) so output is 100% independent of ZIP archive entry order.
    eligible.sort(key=lambda r: (r[0], r[1], r[2]))

    period_specs = [
        ("pre_cutoff_le_2022_12_20", "<= 2022-12-20", lambda d: d <= "2022-12-20"),
        ("dev_2022_12_21_to_2023_12_31", "2022-12-21 to 2023-12-31", lambda d: "2022-12-21" <= d <= "2023-12-31"),
        ("eval_2024_01_01_to_2025_12_31", "2024-01-01 to 2025-12-31", lambda d: "2024-01-01" <= d <= "2025-12-31"),
        ("post_2025_gt_2025_12_31", "> 2025-12-31", lambda d: d > "2025-12-31"),
    ]
    period_records: dict[str, list[tuple[str, str, str, str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]]] = {}
    period_full_sigs: dict[str, set[tuple[str, tuple[str, ...], tuple[str, ...]]]] = {}
    assigned_total = 0
    for pkey, _, pred in period_specs:
        recs = [r for r in eligible if pred(r[0])]
        period_records[pkey] = recs
        period_full_sigs[pkey] = {(r[4], r[5], r[6]) for r in recs}
        assigned_total += len(recs)
    if assigned_total != len(eligible):
        raise RuntimeError(f"Period partition mismatch: assigned {assigned_total} vs eligible {len(eligible)}")

    prior_sigs: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    kept_by_period: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]]] = {}
    period_audit: dict[str, dict[str, Any]] = {}

    for pkey, date_range, _ in period_specs:
        recs = period_records[pkey]
        seen_within: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
        kept: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]] = []
        cross_prior_dup = 0
        within_dup = 0
        for pdate, pmid, cid, snap_gene, canon_gene, calls, pos_t, neg_t in recs:
            sig = (canon_gene, calls, pos_t)
            if sig in prior_sigs:
                cross_prior_dup += 1
                continue
            if sig in seen_within:
                within_dup += 1
                continue
            seen_within.add(sig)
            kept.append((snap_gene, pos_t, neg_t, pmid, cid))
        kept_by_period[pkey] = kept
        period_audit[pkey] = {
            "date_window": date_range,
            "raw_eligible_cases": len(recs),
            "unique_signatures_in_period": len(period_full_sigs[pkey]),
            "excluded_cross_period_prior_cases": cross_prior_dup,
            "excluded_within_period_duplicate_cases": within_dup,
            "kept_deduplicated_cases": len(kept),
            "kept_unique_genes": len({x[0] for x in kept}),
        }
        prior_sigs |= period_full_sigs[pkey]

    pkeys = [p[0] for p in period_specs]
    cross_overlaps: dict[str, int] = {}
    for i in range(len(pkeys)):
        for j in range(i + 1, len(pkeys)):
            cross_overlaps[f"{pkeys[i]}__vs__{pkeys[j]}"] = len(period_full_sigs[pkeys[i]] & period_full_sigs[pkeys[j]])

    return {
        "pre_2022_12_20": kept_by_period["pre_cutoff_le_2022_12_20"],
        "dev_2023": kept_by_period["dev_2022_12_21_to_2023_12_31"],
        "test_2024_2025": kept_by_period["eval_2024_01_01_to_2025_12_31"],
        "after_2025": kept_by_period["post_2025_gt_2025_12_31"],
        "dedup_audit": {
            "signature_definition": "(hgnc_canonical_gene, sorted_variant_descriptor_ids, sorted_canonical_positive_hpo_terms)",
            "canonical_sort_key": "(pub_date_iso, pmid, zip_entry_path)",
            "order_independent": True,
            "zip_total_entries": zip_total_entries,
            "zip_json_cases": zip_json_cases,
            "cases_with_excluded_hpo_terms": cases_with_excluded_raw,
            "total_excluded_hpo_annotations": total_excluded_raw,
            "single_pmid_with_pubdate_cases": single_pmid_with_date,
            "total_eligible_cases": len(eligible),
            "periods": period_audit,
            "pairwise_signature_overlaps": cross_overlaps,
        },
    }


def _agg_dis_to_gene(dis_scores: np.ndarray, pair_g: np.ndarray, pair_d: np.ndarray, n_genes: int, fill: float = -1e18) -> np.ndarray:
    out = np.full(n_genes, fill, dtype=np.float64)
    np.maximum.at(out, pair_g, dis_scores[pair_d])
    return out


def compute_all_ranks_for_cohort(
    cohort: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]],
    snap: dict[str, Any],
) -> dict[str, list[int]]:
    """CSR-accelerated exact evaluation of 13 phenotype ranking methods."""
    gene_to_idx = snap["geneToIdx"]
    n_genes = snap["nGenes"]
    n_dis = snap["nDis"]
    n_dt = snap["nDt"]
    anc_cache = snap["ancCache"]
    term_ic_g = snap["termIcG"]
    max_ic_g = snap["maxIcG"]
    term_ic_d = snap["termIcD"]
    max_ic_d = snap["maxIcD"]
    dt_ic_g = snap["dtIcG"]
    dt_ic_d = snap["dtIcD"]
    anc_to_dt = snap["ancToDt"]
    gene_csr: sparse.csr_matrix = snap["geneCsr"]
    g_lens = snap["geneDtLens"]
    dis_csr: sparse.csr_matrix = snap["disCsr"]
    d_lens = snap["disDtLens"]
    pair_g = snap["pairG"]
    pair_d = snap["pairD"]
    phrank_ic_g = snap["phrankIcG"]
    phrank_ic_d = snap["phrankIcD"]
    anc_to_genes = snap["ancToGenes"]
    anc_to_dis = snap["ancToDis"]
    anc_to_dis_freq = snap["ancToDisFreq"]
    direct_to_dis = snap["directToDis"]
    bg_prob_dis = snap["bgProbDis"]

    methods = [
        "B0_Annotation_Breadth_Prior",
        "B1_Direct_HPO_Jaccard",
        "B2_Phenomizer_Resnik_Asym",
        "B3_Resnik_Sym_BMA",
        "B4_Lin_Sym_BMA",
        "B5a_Phrank_Gene",
        "B5b_Phrank_Disease",
        "B6a_LIRICAL_Bayes_PosOnly",
        "B6b_LIRICAL_Bayes_PosNeg",
        "M1_GALENOS_v3_Hybrid_BMA",
        "A1_v3_Ablation_NoDisease",
        "A2_v3_Ablation_NoReverseBMA",
        "A3_v3_Ablation_NoPrune",
    ]

    term_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_term_arrays(qn: str):
        cached = term_cache.get(qn)
        if cached is not None:
            return cached
        mdt_d = np.zeros(n_dt, dtype=np.float32)
        fwd_res_d = np.zeros(n_dis, dtype=np.float32)
        for anc in sorted(anc_cache[qn], key=lambda a: term_ic_d.get(a, 0.0)):
            icv = term_ic_d.get(anc, 0.0)
            if icv > 0.0:
                if anc in anc_to_dt:
                    mdt_d[anc_to_dt[anc]] = icv
                if anc in anc_to_dis:
                    fwd_res_d[anc_to_dis[anc]] = icv
        q_ic_d = float(term_ic_d.get(qn, max_ic_d))
        lin_d = (2.0 * mdt_d) / np.maximum(1e-6, q_ic_d + dt_ic_d)

        mdt_g = np.zeros(n_dt, dtype=np.float32)
        for anc in sorted(anc_cache[qn], key=lambda a: term_ic_g.get(a, 0.0)):
            icv = term_ic_g.get(anc, 0.0)
            if icv > 0.0 and anc in anc_to_dt:
                mdt_g[anc_to_dt[anc]] = icv
        q_ic_g = float(term_ic_g.get(qn, max_ic_g))
        lin_g = (2.0 * mdt_g) / np.maximum(1e-6, q_ic_g + dt_ic_g)
        sv_v3 = (0.70 * mdt_g + 0.30 * lin_g * np.float32(max_ic_g)).astype(np.float32)

        fwd_lin_d = _csr_row_max(dis_csr, lin_d)
        fwd_v3_g = _csr_row_max(gene_csr, sv_v3)
        fwd_v3_d = _csr_row_max(dis_csr, sv_v3)

        val = (mdt_d, lin_d, sv_v3, fwd_res_d, fwd_lin_d, fwd_v3_g, fwd_v3_d)
        term_cache[qn] = val
        return val

    lirical_pos_cache: dict[str, np.ndarray] = {}
    lirical_neg_cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    EPS_UNMATCHED = 0.005

    def get_lirical_pos_vec(qn: str) -> np.ndarray:
        v = lirical_pos_cache.get(qn)
        if v is not None:
            return v
        bg_q = bg_prob_dis.get(qn, 0.5 / (n_dis + 1.0))
        base_lr = math.log(EPS_UNMATCHED / max(EPS_UNMATCHED, bg_q))
        arr = np.full(n_dis, base_lr, dtype=np.float64)
        for anc in sorted(anc_cache[qn], key=lambda a: term_ic_d.get(a, 0.0)):
            if anc in anc_to_dis and anc != "HP:0000001":
                didxs = anc_to_dis[anc]
                freqs = anc_to_dis_freq[anc]
                bg_a = bg_prob_dis[anc]
                lrs = np.log(np.maximum(EPS_UNMATCHED, freqs) / max(1e-6, bg_a))
                arr[didxs] = np.maximum(arr[didxs], lrs)
        lirical_pos_cache[qn] = arr
        return arr

    def get_lirical_neg_sparse(qn: str) -> tuple[np.ndarray, np.ndarray] | None:
        if qn in lirical_neg_cache:
            return lirical_neg_cache[qn]
        if qn in anc_to_dis and qn != "HP:0000001":
            didxs = anc_to_dis[qn]
            freqs = anc_to_dis_freq[qn]
            bg_q = bg_prob_dis[qn]
            lrs = np.log(np.maximum(0.01, 1.0 - freqs) / max(0.01, 1.0 - bg_q))
            res = (didxs, lrs)
        else:
            res = None
        lirical_neg_cache[qn] = res
        return res

    unique_queries: dict[tuple[tuple[str, ...], tuple[str, ...]], set[str]] = collections.defaultdict(set)
    for gene, pos_t, neg_t, _, _ in cohort:
        if gene in gene_to_idx:
            unique_queries[(pos_t, neg_t)].add(gene)

    breadth_scores = g_lens.copy()

    def rank_target(scores: np.ndarray, target_idx: int, allow_nonpos: bool = False) -> int:
        ts = float(scores[target_idx])
        if not allow_nonpos and ts <= 0.0:
            return 0
        return int(np.sum(scores >= ts - 1e-9))

    q_ranks: dict[tuple[str, tuple[str, ...], tuple[str, ...]], dict[str, int]] = {}

    for (pos_t, neg_t), genes in unique_queries.items():
        valid = list(pos_t)
        pruned = [q for q in valid if not any(q != o and q in anc_cache[o] for o in valid)] or valid
        term_arrs = {q: get_term_arrays(q) for q in valid}

        # B1: Direct HPO Jaccard
        inter_d = np.zeros(n_dis, dtype=np.float64)
        for q in valid:
            if q in direct_to_dis:
                inter_d[direct_to_dis[q]] += 1.0
        jacc_d = inter_d / np.maximum(1.0, d_lens + len(valid) - inter_d)
        sc_b1 = _agg_dis_to_gene(jacc_d, pair_g, pair_d, n_genes, fill=0.0)

        # B2 & B3: Phenomizer Resnik Asym & Symmetric Resnik BMA (CSR matvec!)
        fwd_res_d = np.mean([term_arrs[q][3] for q in valid], axis=0, dtype=np.float64)
        res_dts = [term_arrs[q][0] for q in valid]
        best_res_dt = (res_dts[0] if len(res_dts) == 1 else np.maximum.reduce(res_dts)).astype(np.float64)
        rev_res_d = (dis_csr @ best_res_dt) / np.maximum(1.0, d_lens)
        sc_b2 = _agg_dis_to_gene(fwd_res_d, pair_g, pair_d, n_genes, fill=0.0)
        sc_b3 = _agg_dis_to_gene(0.5 * (fwd_res_d + rev_res_d), pair_g, pair_d, n_genes, fill=0.0)

        # B4: Symmetric Lin BMA (CSR matvec!)
        fwd_lin_d = np.mean([term_arrs[q][4] for q in valid], axis=0, dtype=np.float64)
        lin_dts = [term_arrs[q][1] for q in valid]
        best_lin_dt = (lin_dts[0] if len(lin_dts) == 1 else np.maximum.reduce(lin_dts)).astype(np.float64)
        rev_lin_d = (dis_csr @ best_lin_dt) / np.maximum(1.0, d_lens)
        sc_b4 = _agg_dis_to_gene(0.5 * (fwd_lin_d + rev_lin_d), pair_g, pair_d, n_genes, fill=0.0)

        # B5a & B5b: Phrank (Gene & Disease exact DAG marginal IC sum)
        q_anc_union: set[str] = set()
        for q in valid:
            q_anc_union |= anc_cache[q]
        sc_b5a = np.zeros(n_genes, dtype=np.float64)
        sc_b5b_d = np.zeros(n_dis, dtype=np.float64)
        for a in q_anc_union:
            wg = phrank_ic_g.get(a, 0.0)
            if wg > 0.0 and a in anc_to_genes:
                sc_b5a[anc_to_genes[a]] += wg
            wd = phrank_ic_d.get(a, 0.0)
            if wd > 0.0 and a in anc_to_dis:
                sc_b5b_d[anc_to_dis[a]] += wd
        sc_b5b = _agg_dis_to_gene(sc_b5b_d, pair_g, pair_d, n_genes, fill=0.0)

        # B6a & B6b: LIRICAL-style Bayes LR (Pos-only & Pos+Excluded)
        lir_pos_d = np.zeros(n_dis, dtype=np.float64)
        for q in pruned:
            lir_pos_d += get_lirical_pos_vec(q)
        sc_b6a = _agg_dis_to_gene(lir_pos_d, pair_g, pair_d, n_genes, fill=-1e18)

        lir_posneg_d = lir_pos_d.copy()
        if neg_t:
            neg_pruned = [q for q in neg_t if not any(q != o and o in anc_cache[q] for o in neg_t)] or list(neg_t)
            for q in neg_pruned:
                sp_neg = get_lirical_neg_sparse(q)
                if sp_neg is not None:
                    didxs, lrs = sp_neg
                    lir_posneg_d[didxs] += lrs
        sc_b6b = _agg_dis_to_gene(lir_posneg_d, pair_g, pair_d, n_genes, fill=-1e18)

        # M1: GALENOS v3 Hybrid BMA + 3 Ablations (CSR matvec!)
        qw_raw = np.array([max(0.1, float(term_ic_g.get(q, max_ic_g))) ** 0.5 for q in pruned], dtype=np.float64)
        qw = qw_raw / float(qw_raw.sum())
        fwd_g = qw @ np.asarray([term_arrs[q][5] for q in pruned], dtype=np.float64)
        fwd_d = qw @ np.asarray([term_arrs[q][6] for q in pruned], dtype=np.float64)
        sdts = [term_arrs[q][2] for q in pruned]
        best_v3_dt = (sdts[0] if len(sdts) == 1 else np.maximum.reduce(sdts)).astype(np.float64)
        rev_d = (dis_csr @ best_v3_dt) / (d_lens + 16.0)
        rev_g = (gene_csr @ best_v3_dt) / (g_lens + 16.0)
        gene_dis_sc = _agg_dis_to_gene(0.65 * fwd_d + 0.35 * rev_d, pair_g, pair_d, n_genes, fill=0.0)
        gene_sc = 0.65 * fwd_g + 0.35 * rev_g
        sc_m1 = 0.75 * gene_dis_sc + 0.25 * gene_sc

        sc_a1 = gene_sc
        sc_a2 = 0.75 * _agg_dis_to_gene(fwd_d, pair_g, pair_d, n_genes, fill=0.0) + 0.25 * fwd_g

        qw_raw_np = np.array([max(0.1, float(term_ic_g.get(q, max_ic_g))) ** 0.5 for q in valid], dtype=np.float64)
        qw_np = qw_raw_np / float(qw_raw_np.sum())
        fwd_g_np = qw_np @ np.asarray([term_arrs[q][5] for q in valid], dtype=np.float64)
        fwd_d_np = qw_np @ np.asarray([term_arrs[q][6] for q in valid], dtype=np.float64)
        sdts_np = [term_arrs[q][2] for q in valid]
        best_v3_np = (sdts_np[0] if len(sdts_np) == 1 else np.maximum.reduce(sdts_np)).astype(np.float64)
        rev_d_np = (dis_csr @ best_v3_np) / (d_lens + 16.0)
        rev_g_np = (gene_csr @ best_v3_np) / (g_lens + 16.0)
        sc_a3 = 0.75 * _agg_dis_to_gene(0.65 * fwd_d_np + 0.35 * rev_d_np, pair_g, pair_d, n_genes, fill=0.0) + 0.25 * (0.65 * fwd_g_np + 0.35 * rev_g_np)

        score_map = {
            "B0_Annotation_Breadth_Prior": (breadth_scores, False),
            "B1_Direct_HPO_Jaccard": (sc_b1, False),
            "B2_Phenomizer_Resnik_Asym": (sc_b2, False),
            "B3_Resnik_Sym_BMA": (sc_b3, False),
            "B4_Lin_Sym_BMA": (sc_b4, False),
            "B5a_Phrank_Gene": (sc_b5a, False),
            "B5b_Phrank_Disease": (sc_b5b, False),
            "B6a_LIRICAL_Bayes_PosOnly": (sc_b6a, True),
            "B6b_LIRICAL_Bayes_PosNeg": (sc_b6b, True),
            "M1_GALENOS_v3_Hybrid_BMA": (sc_m1, False),
            "A1_v3_Ablation_NoDisease": (sc_a1, False),
            "A2_v3_Ablation_NoReverseBMA": (sc_a2, False),
            "A3_v3_Ablation_NoPrune": (sc_a3, False),
        }

        for g in genes:
            ti = gene_to_idx[g]
            q_ranks[(g, pos_t, neg_t)] = {
                m: rank_target(arr, ti, allow_nonpos=anp) for m, (arr, anp) in score_map.items()
            }

    out_ranks: dict[str, list[int]] = {m: [] for m in methods}
    for gene, pos_t, neg_t, _, _ in cohort:
        if gene not in gene_to_idx:
            for m in methods:
                out_ranks[m].append(-1)
        else:
            rmap = q_ranks[(gene, pos_t, neg_t)]
            for m in methods:
                out_ranks[m].append(rmap[m])
    return out_ranks


def summarize_ranks_with_cluster_bootstrap(
    cohort: list[tuple[str, tuple[str, ...], tuple[str, ...], str, str]],
    ranks_by_method: dict[str, list[int]],
    n_boot: int = 2000,
    seed: int = 20261221,
) -> dict[str, Any]:
    genes = [c[0] for c in cohort]
    methods = list(ranks_by_method.keys())
    n_total = len(cohort)
    first_r = np.asarray(ranks_by_method[methods[0]], dtype=np.int32)
    idx_mask = first_r != -1
    n_indexed = int(idx_mask.sum())

    gene_to_cases_all: dict[str, list[int]] = collections.defaultdict(list)
    gene_to_cases_idx: dict[str, list[int]] = collections.defaultdict(list)
    for i, g in enumerate(genes):
        gene_to_cases_all[g].append(i)
        if idx_mask[i]:
            gene_to_cases_idx[g].append(i)

    uniq_all = sorted(gene_to_cases_all.keys())
    uniq_idx = sorted(gene_to_cases_idx.keys())
    g_all_n = np.array([len(gene_to_cases_all[g]) for g in uniq_all], dtype=np.float64)
    g_idx_n = np.array([len(gene_to_cases_idx[g]) for g in uniq_idx], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_w_all = rng.multinomial(len(uniq_all), np.full(len(uniq_all), 1.0 / len(uniq_all)), size=n_boot).astype(np.float64)
    boot_w_idx = rng.multinomial(len(uniq_idx), np.full(len(uniq_idx), 1.0 / len(uniq_idx)), size=n_boot).astype(np.float64)

    summary: dict[str, Any] = {
        "n_total_cases": n_total,
        "n_indexed_cases": n_indexed,
        "n_unindexed_cases": n_total - n_indexed,
        "indexed_coverage_pct": round(100.0 * n_indexed / max(1, n_total), 2),
        "n_unique_genes_all": len(uniq_all),
        "n_unique_genes_indexed": len(uniq_idx),
        "n_unique_genes_unindexed": len(uniq_all) - len(uniq_idx),
        "methods": {},
        "paired_vs_best_indexed": {},
    }

    gene_idx_top5_hits: dict[str, np.ndarray] = {}
    gene_idx_top5_rate: dict[str, np.ndarray] = {}
    gene_idx_mrr_rate: dict[str, np.ndarray] = {}

    for m in methods:
        r = np.asarray(ranks_by_method[m], dtype=np.int32)
        t1 = (r == 1).astype(np.float64)
        t5 = ((r >= 1) & (r <= 5)).astype(np.float64)
        t10 = ((r >= 1) & (r <= 10)).astype(np.float64)
        rr = np.where(r >= 1, 1.0 / np.maximum(1, r), 0.0)

        gi_t1 = np.array([t1[gene_to_cases_idx[g]].sum() for g in uniq_idx])
        gi_t5 = np.array([t5[gene_to_cases_idx[g]].sum() for g in uniq_idx])
        gi_t10 = np.array([t10[gene_to_cases_idx[g]].sum() for g in uniq_idx])
        gi_rr = np.array([rr[gene_to_cases_idx[g]].sum() for g in uniq_idx])

        ga_t5 = np.array([t5[gene_to_cases_all[g]].sum() for g in uniq_all])
        ga_rr = np.array([rr[gene_to_cases_all[g]].sum() for g in uniq_all])

        gene_idx_top5_hits[m] = gi_t5
        gene_idx_top5_rate[m] = gi_t5 / g_idx_n
        gene_idx_mrr_rate[m] = gi_rr / g_idx_n

        denom_all = boot_w_all @ g_all_n
        b_all_t5_cw = 100.0 * (boot_w_all @ ga_t5) / np.maximum(1.0, denom_all)
        b_all_t5_gm = 100.0 * (boot_w_all @ (ga_t5 / g_all_n)) / len(uniq_all)

        denom_idx = boot_w_idx @ g_idx_n
        b_idx_t5_cw = 100.0 * (boot_w_idx @ gi_t5) / np.maximum(1.0, denom_idx)
        b_idx_t1_cw = 100.0 * (boot_w_idx @ gi_t1) / np.maximum(1.0, denom_idx)
        b_idx_mrr_cw = (boot_w_idx @ gi_rr) / np.maximum(1.0, denom_idx)
        b_idx_t5_gm = 100.0 * (boot_w_idx @ (gi_t5 / g_idx_n)) / len(uniq_idx)
        b_idx_t1_gm = 100.0 * (boot_w_idx @ (gi_t1 / g_idx_n)) / len(uniq_idx)
        b_idx_mrr_gm = (boot_w_idx @ (gi_rr / g_idx_n)) / len(uniq_idx)

        idx_valid_ranks = r[idx_mask]
        med_rank_idx = float(np.median(np.where(idx_valid_ranks >= 1, idx_valid_ranks, 999999)))

        def ci(arr: np.ndarray, dec: int = 2) -> list[float]:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            return [round(float(lo), dec), round(float(hi), dec)]

        summary["methods"][m] = {
            "all_cases": {
                "top1_pct": round(100.0 * float(t1.sum()) / max(1, n_total), 2),
                "top5_pct": round(100.0 * float(t5.sum()) / max(1, n_total), 2),
                "top5_cluster_ci95": ci(b_all_t5_cw, 2),
                "top10_pct": round(100.0 * float(t10.sum()) / max(1, n_total), 2),
                "mrr": round(float(rr.sum()) / max(1, n_total), 4),
                "gene_macro_top5_pct": round(100.0 * float((ga_t5 / g_all_n).mean()), 2),
                "gene_macro_top5_ci95": ci(b_all_t5_gm, 2),
                "gene_macro_mrr": round(float((ga_rr / g_all_n).mean()), 4),
            },
            "indexed_cases": {
                "top1_hits": int(t1[idx_mask].sum()),
                "top5_hits": int(t5[idx_mask].sum()),
                "top10_hits": int(t10[idx_mask].sum()),
                "top1_pct": round(100.0 * float(t1[idx_mask].sum()) / max(1, n_indexed), 2),
                "top1_cluster_ci95": ci(b_idx_t1_cw, 2),
                "top5_pct": round(100.0 * float(t5[idx_mask].sum()) / max(1, n_indexed), 2),
                "top5_cluster_ci95": ci(b_idx_t5_cw, 2),
                "top10_pct": round(100.0 * float(t10[idx_mask].sum()) / max(1, n_indexed), 2),
                "mrr": round(float(rr[idx_mask].sum()) / max(1, n_indexed), 4),
                "mrr_cluster_ci95": ci(b_idx_mrr_cw, 4),
                "median_rank": med_rank_idx,
                "gene_macro_top1_pct": round(100.0 * float((gi_t1 / g_idx_n).mean()), 2),
                "gene_macro_top1_ci95": ci(b_idx_t1_gm, 2),
                "gene_macro_top5_pct": round(100.0 * float((gi_t5 / g_idx_n).mean()), 2),
                "gene_macro_top5_ci95": ci(b_idx_t5_gm, 2),
                "gene_macro_top10_pct": round(100.0 * float((gi_t10 / g_idx_n).mean()), 2),
                "gene_macro_mrr": round(float((gi_rr / g_idx_n).mean()), 4),
                "gene_macro_mrr_ci95": ci(b_idx_mrr_gm, 4),
            },
        }

    best_m = max(methods, key=lambda mm: summary["methods"][mm]["indexed_cases"]["top5_pct"])
    best_gm = max(methods, key=lambda mm: summary["methods"][mm]["indexed_cases"]["gene_macro_top5_pct"])
    summary["best_indexed_case_weighted_method"] = best_m
    summary["best_indexed_gene_macro_method"] = best_gm

    denom_idx = boot_w_idx @ g_idx_n
    for ref_key, ref_m in [("vs_M1_GALENOS_v3", "M1_GALENOS_v3_Hybrid_BMA"), ("vs_best_gm", best_gm)]:
        comp = {}
        ref_cw = 100.0 * (boot_w_idx @ gene_idx_top5_hits[ref_m]) / np.maximum(1.0, denom_idx)
        ref_gm = 100.0 * (boot_w_idx @ gene_idx_top5_rate[ref_m]) / len(uniq_idx)
        ref_mrr_gm = (boot_w_idx @ gene_idx_mrr_rate[ref_m]) / len(uniq_idx)
        for m in methods:
            if m == ref_m:
                continue
            m_cw = 100.0 * (boot_w_idx @ gene_idx_top5_hits[m]) / np.maximum(1.0, denom_idx)
            m_gm = 100.0 * (boot_w_idx @ gene_idx_top5_rate[m]) / len(uniq_idx)
            m_mrr_gm = (boot_w_idx @ gene_idx_mrr_rate[m]) / len(uniq_idx)
            d_cw = m_cw - ref_cw
            d_gm = m_gm - ref_gm
            d_mrr_gm = m_mrr_gm - ref_mrr_gm
            pt_cw = summary["methods"][m]["indexed_cases"]["top5_pct"] - summary["methods"][ref_m]["indexed_cases"]["top5_pct"]
            pt_gm = summary["methods"][m]["indexed_cases"]["gene_macro_top5_pct"] - summary["methods"][ref_m]["indexed_cases"]["gene_macro_top5_pct"]
            pt_mrr = summary["methods"][m]["indexed_cases"]["gene_macro_mrr"] - summary["methods"][ref_m]["indexed_cases"]["gene_macro_mrr"]
            comp[m] = {
                "delta_idx_top5_cw_pp": round(pt_cw, 2),
                "delta_idx_top5_cw_ci95": [round(float(np.percentile(d_cw, 2.5)), 2), round(float(np.percentile(d_cw, 97.5)), 2)],
                "delta_idx_top5_gm_pp": round(pt_gm, 2),
                "delta_idx_top5_gm_ci95": [round(float(np.percentile(d_gm, 2.5)), 2), round(float(np.percentile(d_gm, 97.5)), 2)],
                "delta_idx_mrr_gm": round(pt_mrr, 4),
                "delta_idx_mrr_gm_ci95": [round(float(np.percentile(d_mrr_gm, 2.5)), 4), round(float(np.percentile(d_mrr_gm, 97.5)), 4)],
            }
        summary["paired_vs_best_indexed"][ref_key] = {"reference": ref_m, "deltas": comp}

    return summary


# ==================== PART B: CLINGEN 40-GENE AUDIT ====================

def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n_p = int(pos.sum())
    n_n = len(y) - n_p
    if n_p == 0 or n_n == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[pos].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def _auprc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    n_pos = int(y_ord.sum())
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y_ord)
    return float((tp / np.arange(1, len(y_ord) + 1, dtype=np.float64))[y_ord == 1].sum() / n_pos)


def _calibration_and_dca(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Compute Brier, O:E ratio, logistic calibration intercept/slope, and DCA net benefit."""
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    brier = float(np.mean((p_clip - y) ** 2))
    oe = float(y.mean() / max(1e-9, p_clip.mean()))

    def cal_nll(theta: np.ndarray) -> float:
        a, b = theta
        z = np.clip(a + b * logit_p, -25.0, 25.0)
        q = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(y * np.log(np.maximum(1e-12, q)) + (1.0 - y) * np.log(np.maximum(1e-12, 1.0 - q))))

    res_both = minimize(cal_nll, np.array([0.0, 1.0]), method="BFGS")
    cal_intercept, cal_slope = float(res_both.x[0]), float(res_both.x[1])
    res_citl = minimize(lambda a: cal_nll(np.array([float(a[0]), 1.0])), np.array([0.0]), method="BFGS")
    citl = float(res_citl.x[0])

    # Decision Curve Analysis at standard clinical thresholds
    dca_rows = []
    n = len(y)
    prev = float(y.mean())
    for pt in (0.10, 0.25, 0.50, 0.75, 0.90):
        pred_pos = p_clip >= pt
        tp = int(np.sum(pred_pos & (y == 1)))
        fp = int(np.sum(pred_pos & (y == 0)))
        nb_model = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        dca_rows.append({
            "threshold": pt,
            "nb_model": round(nb_model, 4),
            "nb_treat_all": round(nb_all, 4),
            "nb_treat_none": 0.0,
            "gain_vs_best_default": round(nb_model - max(0.0, nb_all), 4),
        })
    return {
        "brier": round(brier, 4),
        "oe_ratio": round(oe, 4),
        "calibration_in_the_large": round(citl, 4),
        "calibration_intercept": round(cal_intercept, 4),
        "calibration_slope": round(cal_slope, 4),
        "dca": dca_rows,
    }


def score_acmg_ablation(
    vkey: str,
    vinfo: dict[str, Any],
    genes_dict: dict[str, Any],
    mech_catalog: dict[str, Any],
    revel_scale: float = 1.0,
    disable_codon: bool = False,
    disable_insilico: bool = False,
    disable_mech_filter: bool = False,
) -> dict[str, Any]:
    gene = str(vinfo["gene"])
    ginfo = genes_dict[gene]
    so = str(vinfo.get("so") or "")
    flags = set(vinfo.get("flags") or ())
    freq = vinfo.get("freq") or {}
    found = bool(freq.get("found", False))
    af = float(freq.get("af", 0.0)) if found else 0.0
    hom = int(freq.get("hom", 0)) if found else 0
    revel = vinfo.get("revel")
    spliceai = vinfo.get("spliceai")
    cadd = vinfo.get("cadd")
    prot = vinfo.get("protein")
    mois = set(ginfo.get("moi") or ["AD"])
    is_ar_only = mois == {"AR"}
    is_lof_gene = True if disable_mech_filter else bool(mech_catalog["lofMechanism"].get(gene, False))

    pts = 0
    criteria: list[str] = []

    if af >= 0.05:
        pts -= 8; criteria.append("BA1")
    elif (not is_ar_only and af >= 0.002) or (is_ar_only and af >= 0.01) or (not is_ar_only and hom >= 3):
        pts -= 4; criteria.append("BS1")
    elif (not is_ar_only and af >= 0.0002) or (is_ar_only and af >= 0.003):
        pts -= 2; criteria.append("BS1_Supporting")
    elif (not found) or (not is_ar_only and af <= 1e-5) or (is_ar_only and af <= 1e-4):
        pts += 1; criteria.append("PM2_Supporting")

    if so in LOF_CONSEQUENCES:
        if is_lof_gene:
            if "lc_lof" in flags or "lof_flag" in flags or vinfo.get("lof") == "LC":
                pts += 4; criteria.append("PVS1_Strong")
            else:
                pts += 8; criteria.append("PVS1")
        else:
            pts += 1; criteria.append("PM4_Supporting")
    elif so == "start_lost" and is_lof_gene:
        pts += 2; criteria.append("PVS1_Moderate")
    elif so in ("inframe_deletion", "inframe_insertion", "stop_lost"):
        if "lcr" in flags or "segdup" in flags:
            pts -= 1; criteria.append("BP3")
        else:
            pts += 2; criteria.append("PM4")

    if not disable_codon and so == "missense_variant" and prot and len(prot) == 3 and isinstance(prot[1], int):
        codon = int(prot[1])
        alt_aa = str(prot[2])
        other_aa = [aa for k, aa in mech_catalog["codonPlp"][gene].get(codon, ()) if k != vkey]
        if alt_aa in other_aa:
            pts += 4; criteria.append("PS1")
        elif other_aa:
            pts += 2; criteria.append("PM5")
        nearby_hits = sum(
            1 for k, cpos in mech_catalog["hotspotCodons"][gene] if k != vkey and abs(cpos - codon) <= 12
        )
        if nearby_hits >= 4:
            pts += 2; criteria.append("PM1")
        elif nearby_hits >= 2:
            pts += 1; criteria.append("PM1_Supporting")
        mis_z = (ginfo.get("constraint") or {}).get("mis_z")
        if mis_z is not None and float(mis_z) >= 3.09:
            pts += 1; criteria.append("PP2")
    elif disable_codon and so == "missense_variant":
        mis_z = (ginfo.get("constraint") or {}).get("mis_z")
        if mis_z is not None and float(mis_z) >= 3.09:
            pts += 1; criteria.append("PP2")

    if not disable_insilico:
        comp_applied = False
        if spliceai is not None and float(spliceai) >= 0.50 and so not in LOF_CONSEQUENCES:
            pts += 2; criteria.append("PP3_Moderate"); comp_applied = True
        elif revel is not None:
            rv = float(revel)
            sp = float(spliceai) if spliceai is not None else 0.0
            if rv >= 0.932:
                pts += 4; criteria.append("PP3_Strong"); comp_applied = True
            elif rv >= 0.773:
                pts += 2; criteria.append("PP3_Moderate"); comp_applied = True
            elif rv >= 0.644:
                pts += 1; criteria.append("PP3"); comp_applied = True
            elif rv <= 0.016 and sp < 0.10:
                pts -= 4; criteria.append("BP4_Strong"); comp_applied = True
            elif rv <= 0.183 and sp < 0.10:
                pts -= 2; criteria.append("BP4_Moderate"); comp_applied = True
            elif rv <= 0.290 and sp < 0.10:
                pts -= 1; criteria.append("BP4"); comp_applied = True
        if not comp_applied:
            if spliceai is not None and float(spliceai) >= 0.20 and so not in LOF_CONSEQUENCES:
                pts += 1; criteria.append("PP3")
            elif cadd is not None and float(cadd) >= 28.0 and so not in LOF_CONSEQUENCES:
                pts += 1; criteria.append("PP3")
            elif so in BENIGN_NONCODING_SOS and (float(spliceai) if spliceai is not None else 0.0) < 0.10:
                pts -= 2; criteria.append("BP4_BP7")

    rv_tie = 0.0 if disable_insilico else ((float(revel) - 0.50) * revel_scale if revel is not None else 0.0)
    af_tie = -0.08 * math.log10(af + 1e-6) if found else 0.48
    cont = float(pts) + rv_tie + 0.15 * af_tie
    return {
        "acmgPoints": pts,
        "continuousScore": round(cont, 6),
        "acmgClass": classify_acmg_points(pts),
        "criteria": criteria,
    }


def run_clingen_full_audit(base: Path) -> dict[str, Any]:
    kn = json.loads(gzip.open(base / "knowledge.json.gz", "rt").read())
    lit = json.loads(gzip.open(base / "literature.json.gz", "rt").read())
    ct = json.loads(gzip.open(base / "clingen-truth.json.gz", "rt").read())
    dev_genes, blind_genes = derive_locked_gene_partition(kn["genes"], lit, kn["variants"])
    dev_set, blind_set = set(dev_genes), set(blind_genes)
    mech = build_gene_mechanism_catalog(kn["genes"], excluded_variant_keys=set(ct.keys()))
    dev_vkeys = sorted(vk for vk in ct if kn["variants"][vk]["gene"] in dev_set)
    blind_vkeys = sorted(vk for vk in ct if kn["variants"][vk]["gene"] in blind_set)
    w_rv = tune_on_development_genes_only(dev_vkeys, ct, kn["variants"], kn["genes"], mech)

    def truth_grp(asn: str) -> str:
        if asn in ("Pathogenic", "Likely pathogenic"):
            return "P/LP"
        if asn in ("Benign", "Likely benign"):
            return "B/LB"
        return "VUS"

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

    X_dev, y_dev, g_dev = [], [], []
    for vk in dev_vkeys:
        tg = truth_grp(ct[vk]["assertion"])
        if tg == "VUS":
            continue
        X_dev.append(featurize(vk))
        y_dev.append(1.0 if tg == "P/LP" else 0.0)
        g_dev.append(str(kn["variants"][vk]["gene"]))
    X_dev_arr = np.asarray(X_dev)
    y_dev_arr = np.asarray(y_dev)
    g_dev_arr = np.asarray(g_dev)
    mu = X_dev_arr[:, 1:].mean(axis=0)
    sd = np.maximum(1e-6, X_dev_arr[:, 1:].std(axis=0))

    def std_X(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, 1:] = (out[:, 1:] - mu) / sd
        return out

    Xd = std_X(X_dev_arr)

    def fit_logreg(X_tr: np.ndarray, y_tr: np.ndarray, l2: float) -> np.ndarray:
        def nll(w: np.ndarray) -> float:
            z = np.clip(X_tr @ w, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(y_tr * np.log(np.maximum(1e-12, p)) + (1.0 - y_tr) * np.log(np.maximum(1e-12, 1.0 - p))) + l2 * float(np.sum(w[1:] ** 2)))
        return minimize(nll, np.zeros(X_tr.shape[1]), method="BFGS").x

    # Uncalibrated L2=0.05 (legacy baseline) + Fair weakly-regularized (L2=0.002) with 5-fold gene-grouped OOF Platt calibration & dev-tuned tier cutoffs!
    w_lr_raw = fit_logreg(Xd, y_dev_arr, l2=0.05)
    w_lr_fair = fit_logreg(Xd, y_dev_arr, l2=0.002)

    # 5-fold gene-grouped OOF logits on 20-dev for fair Platt calibration & tier threshold selection
    uniq_dev_g = sorted(dev_set)
    oof_logits = np.zeros(len(y_dev_arr), dtype=np.float64)
    for fold in range(5):
        val_g = set(uniq_dev_g[fold::5])
        vm = np.array([gg in val_g for gg in g_dev_arr])
        wf = fit_logreg(Xd[~vm], y_dev_arr[~vm], l2=0.002)
        oof_logits[vm] = Xd[vm] @ wf

    def fit_platt_1d(scores: np.ndarray, y_bin: np.ndarray) -> tuple[float, float]:
        def pnll(ab: np.ndarray) -> float:
            z = np.clip(ab[0] + ab[1] * scores, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(y_bin * np.log(np.maximum(1e-12, p)) + (1.0 - y_bin) * np.log(np.maximum(1e-12, 1.0 - p))))
        r = minimize(pnll, np.array([0.0, 1.0]), method="BFGS")
        return float(r.x[0]), float(r.x[1])

    lr_platt_a, lr_platt_b = fit_platt_1d(oof_logits, y_dev_arr)
    oof_probs = 1.0 / (1.0 + np.exp(-np.clip(lr_platt_a + lr_platt_b * oof_logits, -25.0, 25.0)))

    # Tune symmetric/asymmetric probability cutoffs strictly on 20-dev OOF to maximize strict concordance
    # subject to >=98.5% called-variant accuracy (matching ACMG-28 safety standard!)
    best_lo, best_hi, best_dev_conc = 0.10, 0.90, -1.0
    for cand_lo in np.linspace(0.02, 0.45, 44):
        for cand_hi in np.linspace(0.55, 0.98, 44):
            called = (oof_probs >= cand_hi) | (oof_probs <= cand_lo)
            if called.sum() == 0:
                continue
            ok = ((oof_probs >= cand_hi) & (y_dev_arr == 1)) | ((oof_probs <= cand_lo) & (y_dev_arr == 0))
            acc = ok.sum() / called.sum()
            conc = ok.sum() / len(y_dev_arr)
            if acc >= 0.985 and conc > best_dev_conc:
                best_dev_conc = float(conc)
                best_lo, best_hi = float(cand_lo), float(cand_hi)

    # Also compute exact 20-dev ACMG-28 OOF/in-sample Platt & revel_scale sensitivity (unbounded)
    dev_acmg_s, dev_acmg_y = [], []
    dev_items_raw = []
    for vk in dev_vkeys:
        tg = truth_grp(ct[vk]["assertion"])
        if tg == "VUS":
            continue
        vi = kn["variants"][vk]
        sc = score_acmg_variant(vk, vi, kn["genes"], mech, revel_scale=w_rv)
        dev_acmg_s.append(sc["continuousScore"])
        dev_acmg_y.append(1.0 if tg == "P/LP" else 0.0)
        sc0 = score_acmg_variant(vk, vi, kn["genes"], mech, revel_scale=0.0)
        rv_c = (float(vi["revel"]) - 0.50) if vi.get("revel") is not None else 0.0
        freq = vi.get("freq") or {}
        af_t = -0.08 * math.log10(float(freq.get("af", 0.0)) + 1e-6) if freq.get("found") else 0.48
        dev_items_raw.append((1 if tg == "P/LP" else 0, int(sc0["acmgPoints"]), rv_c, af_t))
    platt_a, platt_b = fit_platt_1d(np.asarray(dev_acmg_s), np.asarray(dev_acmg_y))

    def _brier_w(w: float) -> float:
        tot = 0.0
        for yv, pts, rvc, aft in dev_items_raw:
            logit = 0.62 * (pts + w * rvc + 0.15 * aft - 3.2)
            pr = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, logit))))
            tot += (pr - yv) ** 2
        return tot / max(1, len(dev_items_raw))

    w_rv_unbounded = round(float(minimize_scalar(_brier_w, bounds=(0.0, 20.0), method="bounded").x), 4)

    def eval_variant_model(name: str, score_fn, pred_tier_fn, prob_fn=None) -> dict[str, Any]:
        cm = {tg: collections.Counter() for tg in ("P/LP", "VUS", "B/LB")}
        y_def, s_def, p_def, g_def = [], [], [], []
        per_gene = collections.defaultdict(lambda: {"n_def": 0, "n_plp": 0, "n_blb": 0, "n_vus": 0, "strict_ok": 0, "def_called": 0, "def_wrong": 0, "vus_over_plp": 0, "vus_over_blb": 0, "y": [], "s": []})
        for vk in blind_vkeys:
            tg = truth_grp(ct[vk]["assertion"])
            vi = kn["variants"][vk]
            gene = str(vi["gene"])
            sc_val = float(score_fn(vk, vi))
            tier = pred_tier_fn(vk, vi, sc_val)
            cm[tg][tier] += 1
            pg = per_gene[gene]
            if tg == "VUS":
                pg["n_vus"] += 1
                if tier in ("Pathogenic", "Likely pathogenic"):
                    pg["vus_over_plp"] += 1
                elif tier in ("Benign", "Likely benign"):
                    pg["vus_over_blb"] += 1
            else:
                y_val = 1 if tg == "P/LP" else 0
                y_def.append(y_val)
                s_def.append(sc_val)
                if prob_fn is not None:
                    p_def.append(float(prob_fn(vk, vi, sc_val)))
                g_def.append(gene)
                pg["n_def"] += 1
                pg["n_plp" if y_val == 1 else "n_blb"] += 1
                pg["y"].append(y_val)
                pg["s"].append(sc_val)
                if tier != "Uncertain significance":
                    pg["def_called"] += 1
                    is_plp_pred = tier in ("Pathogenic", "Likely pathogenic")
                    if (is_plp_pred and y_val == 1) or ((not is_plp_pred) and y_val == 0):
                        pg["strict_ok"] += 1
                    else:
                        pg["def_wrong"] += 1

        y_arr = np.asarray(y_def, dtype=np.int32)
        s_arr = np.asarray(s_def, dtype=np.float64)
        auroc = _auroc(y_arr, s_arr)
        auprc = _auprc(y_arr, s_arr)

        rng = np.random.default_rng(20261221)
        g_list = sorted(blind_set)
        g_idx_map = {g: [i for i, gg in enumerate(g_def) if gg == g] for g in g_list}
        b_aurocs, b_conc = [], []
        for _ in range(2000):
            sampled_g = rng.choice(g_list, size=len(g_list), replace=True)
            idxs = []
            ok_s = tot_s = 0
            for gg in sampled_g:
                idxs.extend(g_idx_map[gg])
                ok_s += per_gene[gg]["strict_ok"]
                tot_s += per_gene[gg]["n_def"]
            yy, ss = y_arr[idxs], s_arr[idxs]
            if yy.sum() > 0 and (1 - yy).sum() > 0:
                b_aurocs.append(_auroc(yy, ss))
            b_conc.append(ok_s / max(1, tot_s))

        n_def = len(y_arr)
        strict_ok = sum(pg["strict_ok"] for pg in per_gene.values())
        def_called = sum(pg["def_called"] for pg in per_gene.values())
        def_wrong = sum(pg["def_wrong"] for pg in per_gene.values())
        vus_n = sum(cm["VUS"].values())
        vus_plp = cm["VUS"]["Pathogenic"] + cm["VUS"]["Likely pathogenic"]
        vus_blb = cm["VUS"]["Benign"] + cm["VUS"]["Likely benign"]
        vus_hold = cm["VUS"]["Uncertain significance"]
        gene_aurocs = [
            _auroc(np.asarray(pg["y"]), np.asarray(pg["s"]))
            for pg in per_gene.values()
            if sum(pg["y"]) > 0 and (len(pg["y"]) - sum(pg["y"])) > 0
        ]

        out_m = {
            "name": name,
            "definitive_n": n_def,
            "auroc": round(auroc, 4),
            "auroc_gene_cluster_ci95": [round(float(np.percentile(b_aurocs, 2.5)), 4), round(float(np.percentile(b_aurocs, 97.5)), 4)],
            "gene_macro_auroc": round(float(np.mean(gene_aurocs)), 4),
            "auprc": round(auprc, 4),
            "strict_definitive_concordance_pct": round(100.0 * strict_ok / max(1, n_def), 2),
            "strict_concordance_cluster_ci95": [round(100.0 * float(np.percentile(b_conc, 2.5)), 2), round(100.0 * float(np.percentile(b_conc, 97.5)), 2)],
            "definitive_call_rate_pct": round(100.0 * def_called / max(1, n_def), 2),
            "definitive_called_accuracy_pct": round(100.0 * strict_ok / max(1, def_called), 2),
            "definitive_discordant_n": def_wrong,
            "definitive_vus_hold_rate_pct": round(100.0 * (n_def - def_called) / max(1, n_def), 2),
            "ref_vus_n": vus_n,
            "ref_vus_kept_vus_pct": round(100.0 * vus_hold / max(1, vus_n), 2),
            "ref_vus_overcalled_plp_n": vus_plp,
            "ref_vus_overcalled_plp_pct": round(100.0 * vus_plp / max(1, vus_n), 2),
            "ref_vus_called_blb_n": vus_blb,
            "ref_vus_called_blb_pct": round(100.0 * vus_blb / max(1, vus_n), 2),
            "confusion_3x5": {tg: dict(cm[tg]) for tg in ("P/LP", "VUS", "B/LB")},
            "per_gene": {
                g: {k: v for k, v in pg.items() if k not in ("y", "s")}
                | {"auroc": round(_auroc(np.asarray(pg["y"]), np.asarray(pg["s"])), 4) if sum(pg["y"]) > 0 and (len(pg["y"]) - sum(pg["y"])) > 0 else None}
                for g, pg in sorted(per_gene.items())
            },
        }
        if prob_fn is not None:
            out_m["calibration_and_dca"] = _calibration_and_dca(y_arr, np.asarray(p_def, dtype=np.float64))
        return out_m

    full_cache = {vk: score_acmg_variant(vk, kn["variants"][vk], kn["genes"], mech, revel_scale=w_rv) for vk in blind_vkeys}
    a1_cache = {vk: score_acmg_ablation(vk, kn["variants"][vk], kn["genes"], mech, revel_scale=w_rv, disable_codon=True) for vk in blind_vkeys}
    a2_cache = {vk: score_acmg_ablation(vk, kn["variants"][vk], kn["genes"], mech, revel_scale=0.0, disable_insilico=True) for vk in blind_vkeys}
    a3_cache = {vk: score_acmg_ablation(vk, kn["variants"][vk], kn["genes"], mech, revel_scale=0.0, disable_codon=True, disable_insilico=True) for vk in blind_vkeys}
    a4_cache = {vk: score_acmg_ablation(vk, kn["variants"][vk], kn["genes"], mech, revel_scale=w_rv, disable_mech_filter=True) for vk in blind_vkeys}

    def c0_af_score(vk, vi):
        freq = vi.get("freq") or {}
        return 6.5 if not freq.get("found") else -math.log10(float(freq.get("af", 0.0)) + 1e-6)

    def c0_af_tier(vk, vi, sc):
        freq = vi.get("freq") or {}
        af = float(freq.get("af", 0.0)) if freq.get("found") else 0.0
        return "Benign" if af >= 0.05 else ("Likely benign" if af >= 0.002 else "Uncertain significance")

    def c1_revel_score(vk, vi):
        return float(vi["revel"]) if vi.get("revel") is not None else 0.50

    def c1_revel_tier(vk, vi, sc):
        if vi.get("revel") is None:
            return "Uncertain significance"
        rv = float(vi["revel"])
        return "Likely pathogenic" if rv >= 0.932 else ("Likely benign" if rv <= 0.183 else "Uncertain significance")

    def c2_lr_raw_prob(vk, vi):
        x = std_X(featurize(vk).reshape(1, -1))[0]
        return float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, float(x @ w_lr_raw))))))

    def c2_lr_fair_prob(vk, vi):
        x = std_X(featurize(vk).reshape(1, -1))[0]
        z = lr_platt_a + lr_platt_b * float(x @ w_lr_fair)
        return float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z)))))

    def c2_lr_tav_tier(vk, vi, p):
        if p >= 0.99: return "Pathogenic"
        if p >= 0.90: return "Likely pathogenic"
        if p <= 0.001: return "Benign"
        if p <= 0.10: return "Likely benign"
        return "Uncertain significance"

    def c2_lr_devtuned_tier(vk, vi, p):
        if p >= 0.99: return "Pathogenic"
        if p >= best_hi: return "Likely pathogenic"
        if p <= 0.001: return "Benign"
        if p <= best_lo: return "Likely benign"
        return "Uncertain significance"

    def acmg_tav_strict_tier(pts: int) -> str:
        # Exact Tavtigian et al. (2020) benign cutoff: Benign <= -7, Likely benign -6..-1
        if pts >= 10: return "Pathogenic"
        if pts >= 6: return "Likely pathogenic"
        if pts >= 0: return "Uncertain significance"
        if pts >= -6: return "Likely benign"
        return "Benign"

    def acmg_platt_prob(vk, vi, sc):
        return float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, platt_a + platt_b * sc)))))

    def acmg_tavtigian_prob(vk, vi, sc):
        pts = full_cache[vk]["acmgPoints"]
        op = 350.0 ** (pts / 8.0)
        prior = 0.10
        return float((op * prior) / ((op - 1.0) * prior + 1.0))

    models_out = {
        "C0_gnomAD_AF_Only": eval_variant_model("C0_gnomAD_AF_Only", c0_af_score, c0_af_tier),
        "C1_REVEL_Pejaver_Only": eval_variant_model("C1_REVEL_Pejaver_Only", c1_revel_score, c1_revel_tier),
        "C2a_7Feature_LogReg_RawL2": eval_variant_model("C2a_7Feature_LogReg_RawL2", c2_lr_raw_prob, c2_lr_tav_tier, prob_fn=lambda vk, vi, s: s),
        "C2b_7Feature_LogReg_Platt_TavCutoffs": eval_variant_model("C2b_7Feature_LogReg_Platt_TavCutoffs", c2_lr_fair_prob, c2_lr_tav_tier, prob_fn=lambda vk, vi, s: s),
        "C2c_7Feature_LogReg_Platt_DevTunedCutoffs": eval_variant_model("C2c_7Feature_LogReg_Platt_DevTunedCutoffs", c2_lr_fair_prob, c2_lr_devtuned_tier, prob_fn=lambda vk, vi, s: s),
        "C3_ACMG28_Full_BayesianPoints": eval_variant_model("C3_ACMG28_Full_BayesianPoints", lambda vk, vi: full_cache[vk]["continuousScore"], lambda vk, vi, s: full_cache[vk]["acmgClass"], prob_fn=acmg_platt_prob),
        "C3_ACMG28_ExactTavtigianBenignLeMinus7": eval_variant_model("C3_ACMG28_ExactTavtigianBenignLeMinus7", lambda vk, vi: full_cache[vk]["continuousScore"], lambda vk, vi, s: acmg_tav_strict_tier(full_cache[vk]["acmgPoints"]), prob_fn=acmg_platt_prob),
        "C3_ACMG28_TavtigianPrior010": eval_variant_model("C3_ACMG28_TavtigianPrior010", lambda vk, vi: full_cache[vk]["acmgPoints"], lambda vk, vi, s: full_cache[vk]["acmgClass"], prob_fn=acmg_tavtigian_prob),
        "A1_ACMG_NoClinVarCodons": eval_variant_model("A1_ACMG_NoClinVarCodons", lambda vk, vi: a1_cache[vk]["continuousScore"], lambda vk, vi, s: a1_cache[vk]["acmgClass"]),
        "A2_ACMG_NoInSilico": eval_variant_model("A2_ACMG_NoInSilico", lambda vk, vi: a2_cache[vk]["continuousScore"], lambda vk, vi, s: a2_cache[vk]["acmgClass"]),
        "A3_ACMG_NoCodons_NoInSilico": eval_variant_model("A3_ACMG_NoCodons_NoInSilico", lambda vk, vi: a3_cache[vk]["continuousScore"], lambda vk, vi, s: a3_cache[vk]["acmgClass"]),
        "A4_ACMG_NoGeneMechFilter": eval_variant_model("A4_ACMG_NoGeneMechFilter", lambda vk, vi: a4_cache[vk]["continuousScore"], lambda vk, vi, s: a4_cache[vk]["acmgClass"]),
    }

    # Tie-breaker sensitivity on held-out 20 genes (w_rv = 0.0, 1.0, 2.5, unbounded)
    tiebreaker_sens = {}
    y_def_vec = np.array([1 if truth_grp(ct[vk]["assertion"]) == "P/LP" else 0 for vk in blind_vkeys if truth_grp(ct[vk]["assertion"]) != "VUS"])
    def_vks = [vk for vk in blind_vkeys if truth_grp(ct[vk]["assertion"]) != "VUS"]
    for lbl, wv in [("w_0.0_points_only", 0.0), ("w_1.0", 1.0), ("w_2.5_capped", w_rv), (f"w_{w_rv_unbounded}_unbounded", w_rv_unbounded)]:
        sc_w = np.array([score_acmg_variant(vk, kn["variants"][vk], kn["genes"], mech, revel_scale=wv)["continuousScore"] for vk in def_vks])
        tiebreaker_sens[lbl] = {"w_rv": wv, "auroc": round(_auroc(y_def_vec, sc_w), 4), "auprc": round(_auprc(y_def_vec, sc_w), 4)}

    # Paired gene-cluster bootstrap AUROC delta: model - C3_ACMG28_Full (negative = lower than C3)
    def paired_auroc_delta(m_other: str, score_other) -> dict[str, Any]:
        y_list, sa_list, sb_list, g_list_all = [], [], [], []
        for vk in blind_vkeys:
            tg = truth_grp(ct[vk]["assertion"])
            if tg == "VUS":
                continue
            vi = kn["variants"][vk]
            y_list.append(1 if tg == "P/LP" else 0)
            sa_list.append(float(score_other(vk, vi)))
            sb_list.append(float(full_cache[vk]["continuousScore"]))
            g_list_all.append(str(vi["gene"]))
        ya, saa, sbb = np.asarray(y_list), np.asarray(sa_list), np.asarray(sb_list)
        g_uniq = sorted(blind_set)
        g_map = {g: [i for i, gg in enumerate(g_list_all) if gg == g] for g in g_uniq}
        rng = np.random.default_rng(20261221)
        deltas = []
        for _ in range(2000):
            idxs = [idx for gg in rng.choice(g_uniq, size=len(g_uniq), replace=True) for idx in g_map[gg]]
            yy = ya[idxs]
            if yy.sum() > 0 and (1 - yy).sum() > 0:
                deltas.append(_auroc(yy, saa[idxs]) - _auroc(yy, sbb[idxs]))
        pt = _auroc(ya, saa) - _auroc(ya, sbb)
        return {
            "pair": f"{m_other} - C3_ACMG28_Full",
            "delta_auroc": round(pt, 4),
            "cluster_ci95": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)],
        }

    paired_deltas = [
        paired_auroc_delta("C2b_7Feature_LogReg_Platt", c2_lr_fair_prob),
        paired_auroc_delta("C2a_7Feature_LogReg_RawL2", c2_lr_raw_prob),
        paired_auroc_delta("C1_REVEL_Only", c1_revel_score),
        paired_auroc_delta("A1_NoClinVarCodons", lambda vk, vi: a1_cache[vk]["continuousScore"]),
        paired_auroc_delta("A2_NoInSilico", lambda vk, vi: a2_cache[vk]["continuousScore"]),
        paired_auroc_delta("A3_NoCodons_NoInSilico", lambda vk, vi: a3_cache[vk]["continuousScore"]),
    ]

    vus_plp_combos = collections.Counter()
    vus_plp_genes = collections.Counter()
    vus_blb_combos = collections.Counter()
    vus_blb_genes = collections.Counter()
    for vk in blind_vkeys:
        if truth_grp(ct[vk]["assertion"]) != "VUS":
            continue
        sc = full_cache[vk]
        gene = str(kn["variants"][vk]["gene"])
        combo = "+".join(sc["criteria"])
        if sc["acmgClass"] in ("Pathogenic", "Likely pathogenic"):
            vus_plp_combos[combo] += 1; vus_plp_genes[gene] += 1
        elif sc["acmgClass"] in ("Benign", "Likely benign"):
            vus_blb_combos[combo] += 1; vus_blb_genes[gene] += 1

    pvs1_by_split_tier = collections.defaultdict(collections.Counter)
    pvs1_blb_cases = []
    pvs1_vus_by_gene = collections.Counter()
    no_filter_gof_pvs1 = collections.Counter()
    for vk in sorted(ct.keys()):
        vi = kn["variants"][vk]
        gene = str(vi["gene"])
        tg = truth_grp(ct[vk]["assertion"])
        split_lbl = "blind" if gene in blind_set else "dev"
        sc = full_cache[vk] if split_lbl == "blind" else score_acmg_variant(vk, vi, kn["genes"], mech, revel_scale=w_rv)
        for c in sc["criteria"]:
            if c.startswith("PVS1"):
                pvs1_by_split_tier[f"{split_lbl}:{c}"][tg] += 1
                if tg == "B/LB":
                    pvs1_blb_cases.append({
                        "split": split_lbl, "gene": gene, "variant": vk, "so": vi.get("so"),
                        "hgvsp": vi.get("hgvsp"), "criterion": c, "points": sc["acmgPoints"],
                        "final_class": sc["acmgClass"], "criteria": sc["criteria"],
                        "af": (vi.get("freq") or {}).get("af", 0.0), "flags": vi.get("flags") or [],
                        "clingen_truth": ct[vk]["assertion"],
                    })
                elif tg == "VUS":
                    pvs1_vus_by_gene[gene] += 1
        if gene in mech["gofNonLofGenes"]:
            sc_nof = score_acmg_ablation(vk, vi, kn["genes"], mech, revel_scale=w_rv, disable_mech_filter=True)
            if any(c.startswith("PVS1") for c in sc_nof["criteria"]):
                no_filter_gof_pvs1[(gene, tg)] += 1

    n_lof_gene_variants = sum(1 for vk in ct if kn["variants"][vk]["gene"] not in set(mech["gofNonLofGenes"]))
    n_gof_gene_variants = len(ct) - n_lof_gene_variants

    return {
        "dev_genes": dev_genes,
        "blind_genes": blind_genes,
        "gof_non_lof_genes": mech["gofNonLofGenes"],
        "n_variants_in_37_lof_genes": n_lof_gene_variants,
        "n_variants_in_3_non_lof_genes": n_gof_gene_variants,
        "dev_tuned_revel_scale": w_rv,
        "dev_tuned_revel_scale_unbounded": w_rv_unbounded,
        "tiebreaker_sensitivity_heldout": tiebreaker_sens,
        "dev_platt_params": {"intercept": round(float(platt_a), 4), "slope": round(float(platt_b), 4)},
        "fair_logreg_platt_params": {"intercept": round(float(lr_platt_a), 4), "slope": round(float(lr_platt_b), 4)},
        "fair_logreg_dev_tuned_cutoffs": {"p_low": round(best_lo, 4), "p_high": round(best_hi, 4), "dev_oof_conc": round(best_dev_conc, 4)},
        "simple_logreg_fair_weights": {k: round(float(v), 4) for k, v in zip(["intercept", "log_af", "af_found", "revel", "revel_pres", "spliceai", "is_lof", "is_ben_nc"], w_lr_fair)},
        "blind_models": models_out,
        "paired_auroc_deltas": paired_deltas,
        "blind_ref_vus_overcall_forensics": {
            "total_ref_vus": 1636,
            "overcalled_plp_n": sum(vus_plp_genes.values()),
            "overcalled_plp_top_criteria": vus_plp_combos.most_common(12),
            "overcalled_plp_by_gene": vus_plp_genes.most_common(20),
            "called_blb_n": sum(vus_blb_genes.values()),
            "called_blb_top_criteria": vus_blb_combos.most_common(12),
            "called_blb_by_gene": vus_blb_genes.most_common(20),
        },
        "all_37_lof_gene_pvs1_audit": {
            "counts_by_split_and_strength": {k: dict(v) for k, v in sorted(pvs1_by_split_tier.items())},
            "blb_false_pvs1_cases": pvs1_blb_cases,
            "vus_pvs1_by_gene_top15": pvs1_vus_by_gene.most_common(15),
            "ablation_no_mech_filter_gof_pvs1_fires": {f"{g}:{t}": n for (g, t), n in sorted(no_filter_gof_pvs1.items())},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GALENOS P4 v3.5 journal benchmark suite.")
    parser.add_argument("--galenos-root", type=str, default=None, help="Path to GALENOS root directory (or set GALENOS_ROOT).")
    args = parser.parse_args()
    configure_paths(args.galenos_root)

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_digests = compute_input_sha256_digests(RAW_DIR)

    print("[1/5] Loading HPO v2022-12-15 (9-col) and HPO v2026-09-01 (6-col) with CSR matrices...", flush=True)
    s22 = load_unified_hpo_snapshot(RAW_DIR / "hp.obo", RAW_DIR / "genes_to_phenotype.txt", "v2022-12-15")
    s26 = load_unified_hpo_snapshot(RAW_DIR / "hpo_2026_09_01/hp.obo", RAW_DIR / "hpo_2026_09_01/genes_to_phenotype.txt", "v2026-09-01")
    print(f"  2022: terms={s22['activeTerms']}, genes={s22['nGenes']}, diseases={s22['nDis']}, cols={s22['schemaCols']} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  2026: terms={s26['activeTerms']}, genes={s26['nGenes']}, diseases={s26['nDis']}, cols={s26['schemaCols']} ({time.time()-t0:.1f}s)", flush=True)

    print("[2/5] Extracting order-independent deduplicated phenopacket cohorts & verifying strict set nesting...", flush=True)
    c22_ncbi = extract_phenopackets_with_negated(RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv", s22, use_ncbi_id_map=True)
    c22_sym = extract_phenopackets_with_negated(RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv", s22, use_ncbi_id_map=False)
    c26_ncbi = extract_phenopackets_with_negated(RAW_DIR / "phenopackets.zip", RAW_DIR / "publication-dates.tsv", RAW_DIR / "hgnc-20221001.tsv", s26, use_ncbi_id_map=True)

    cids_22 = {x[4] for x in c22_ncbi["test_2024_2025"]}
    cids_26 = {x[4] for x in c26_ncbi["test_2024_2025"]}
    extra_in_26 = sorted(cids_26 - cids_22)
    extra_in_22 = sorted(cids_22 - cids_26)
    c26_matched_1874 = [x for x in c26_ncbi["test_2024_2025"] if x[4] in cids_22]
    print(f"  Exact set nesting: 2022={len(cids_22)}, 2026={len(cids_26)}, matched={len(c26_matched_1874)}, extra_in_26={extra_in_26}, extra_in_22={extra_in_22}", flush=True)

    print("[3/5] Running 13 phenotype ranking methods on HPO v2022-12-15...", flush=True)
    r22_test = compute_all_ranks_for_cohort(c22_ncbi["test_2024_2025"], s22)
    sum22_test = summarize_ranks_with_cluster_bootstrap(c22_ncbi["test_2024_2025"], r22_test)
    r22_dev = compute_all_ranks_for_cohort(c22_ncbi["dev_2023"], s22)
    sum22_dev = summarize_ranks_with_cluster_bootstrap(c22_ncbi["dev_2023"], r22_dev)
    r22_sym = compute_all_ranks_for_cohort(c22_sym["test_2024_2025"], s22)
    sum22_sym = summarize_ranks_with_cluster_bootstrap(c22_sym["test_2024_2025"], r22_sym)
    print(f"  Done HPO 2022 ({time.time()-t0:.1f}s)", flush=True)

    print("[4/5] Running 13 phenotype ranking methods on HPO v2026-09-01 (exact matched evaluation + common 61-gene subset)...", flush=True)
    r26_matched = compute_all_ranks_for_cohort(c26_matched_1874, s26)
    sum26_matched = summarize_ranks_with_cluster_bootstrap(c26_matched_1874, r26_matched)

    # Exact Common 61-Gene Indexed Subset (cases whose causative gene was ALREADY indexed in HPO v2022-12-15!)
    idx22_cids = {c22_ncbi["test_2024_2025"][i][4] for i, rk in enumerate(r22_test["M1_GALENOS_v3_Hybrid_BMA"]) if rk != -1}
    c22_common701 = [x for x in c22_ncbi["test_2024_2025"] if x[4] in idx22_cids]
    c26_common701 = [x for x in c26_matched_1874 if x[4] in idx22_cids]
    r22_common701 = {m: [r22_test[m][i] for i, x in enumerate(c22_ncbi["test_2024_2025"]) if x[4] in idx22_cids] for m in r22_test}
    r26_common701 = {m: [r26_matched[m][i] for i, x in enumerate(c26_matched_1874) if x[4] in idx22_cids] for m in r26_matched}
    sum22_common701 = summarize_ranks_with_cluster_bootstrap(c22_common701, r22_common701)
    sum26_common701 = summarize_ranks_with_cluster_bootstrap(c26_common701, r26_common701)

    # Top gene counts in common 61-gene indexed subset and novel 2026-entered gene counts
    c61_gene_counts = collections.Counter(x[0] for x in c22_common701)
    unidx22_cids = {c22_ncbi["test_2024_2025"][i][4] for i, rk in enumerate(r22_test["M1_GALENOS_v3_Hybrid_BMA"]) if rk == -1}
    c26_absent_in_22 = [x for x in c26_matched_1874 if x[4] in unidx22_cids]
    c26_entered_in_26 = [x for x in c26_absent_in_22 if x[0] in s26["geneToIdx"]]
    novel26_gene_counts = collections.Counter(x[0] for x in c26_entered_in_26)

    r22_after25 = compute_all_ranks_for_cohort(c22_ncbi["after_2025"], s22)
    sum22_after25 = summarize_ranks_with_cluster_bootstrap(c22_ncbi["after_2025"], r22_after25)
    r26_after25 = compute_all_ranks_for_cohort(c26_ncbi["after_2025"], s26)
    sum26_after25 = summarize_ranks_with_cluster_bootstrap(c26_ncbi["after_2025"], r26_after25)
    print(f"  Done HPO 2026 ({time.time()-t0:.1f}s)", flush=True)

    leakage_decomp = {}
    for m in sum22_test["methods"]:
        all22 = sum22_test["methods"][m]["all_cases"]["top5_pct"]
        all26 = sum26_matched["methods"][m]["all_cases"]["top5_pct"]
        c61_cw22 = sum22_common701["methods"][m]["all_cases"]["top5_pct"]
        c61_cw26 = sum26_common701["methods"][m]["all_cases"]["top5_pct"]
        c61_gm22 = sum22_common701["methods"][m]["all_cases"]["gene_macro_top5_pct"]
        c61_gm26 = sum26_common701["methods"][m]["all_cases"]["gene_macro_top5_pct"]
        gm_all22 = sum22_test["methods"][m]["all_cases"]["gene_macro_top5_pct"]
        gm_all26 = sum26_matched["methods"][m]["all_cases"]["gene_macro_top5_pct"]
        # Exact orthogonal decomposition of total 1,874-case inflation (all26 - all22):
        #   = share_61_common * (c61_cw26 - c61_cw22)  [Annotation growth & curation circularity on already-indexed genes]
        #   + share_112_novel * (novel_26 - 0)         [Novel gene index expansion]
        share_c61 = len(c22_common701) / len(c22_ncbi["test_2024_2025"])
        annot_growth_contrib_pp = round(share_c61 * (c61_cw26 - c61_cw22), 2)
        index_expansion_contrib_pp = round((all26 - all22) - annot_growth_contrib_pp, 2)
        leakage_decomp[m] = {
            "all_top5_2022_pct": all22,
            "all_top5_2026_matched_pct": all26,
            "inflation_all_pp": round(all26 - all22, 2),
            "common61_cw_2022_pct": c61_cw22,
            "common61_cw_2026_pct": c61_cw26,
            "common61_cw_growth_pp": round(c61_cw26 - c61_cw22, 2),
            "common61_gm_2022_pct": c61_gm22,
            "common61_gm_2026_pct": c61_gm26,
            "common61_gm_growth_pp": round(c61_gm26 - c61_gm22, 2),
            "decomp_annot_growth_pp": annot_growth_contrib_pp,
            "decomp_index_expansion_pp": index_expansion_contrib_pp,
            "gm_all173_2022_pct": gm_all22,
            "gm_all173_2026_pct": gm_all26,
            "inflation_gm_all173_pp": round(gm_all26 - gm_all22, 2),
        }

    print("[5/5] Running ClinGen 40-gene (8,667 variants) comparators, ablations, calibration/DCA, VUS & PVS1 forensics...", flush=True)
    clingen_res = run_clingen_full_audit(RAW_DIR)
    print(f"  All finished in {time.time()-t0:.1f}s", flush=True)

    payload = {
        "schema": "galenos-p4-rare19-journal-upgrade-v3.5",
        "bootstrap_replicates": 2000,
        "bootstrap_seed": 20261221,
        "runtime_seconds": round(time.time() - t0, 2),
        "input_sha256_digests": input_digests,
        "deduplication_audit": {
            "v2022_12_15_ncbi": c22_ncbi["dedup_audit"],
            "v2026_09_01_ncbi": c26_ncbi["dedup_audit"],
            "common61_top_genes": c61_gene_counts.most_common(10),
            "absent_in_2022_n_cases": len(c26_absent_in_22),
            "absent_in_2022_n_genes": len({x[0] for x in c26_absent_in_22}),
            "entered_v2026_n_cases": len(c26_entered_in_26),
            "entered_v2026_n_genes": len({x[0] for x in c26_entered_in_26}),
            "entered_v2026_top_genes": novel26_gene_counts.most_common(10),
        },
        "hpo_snapshots": {
            "v2022_12_15": {"activeTerms": s22["activeTerms"], "genes": s22["nGenes"], "diseases": s22["nDis"], "g2pRows": s22["g2pRows"], "schemaCols": s22["schemaCols"]},
            "v2026_09_01": {"activeTerms": s26["activeTerms"], "genes": s26["nGenes"], "diseases": s26["nDis"], "g2pRows": s26["g2pRows"], "schemaCols": s26["schemaCols"]},
        },
        "exact_set_nesting_2022_vs_2026": {
            "n_2022": len(cids_22),
            "n_2026": len(cids_26),
            "exact_matched_n": len(c26_matched_1874),
            "extra_in_2026_only": extra_in_26,
            "extra_in_2022_only": extra_in_22,
        },
        "hpo_test_2024_2025_v2022_ncbi": sum22_test,
        "hpo_test_2024_2025_v2022_symbol_only_sensitivity": sum22_sym,
        "hpo_dev_2023_v2022_ncbi": sum22_dev,
        "hpo_test_2024_2025_v2026_matched_ncbi": sum26_matched,
        "hpo_common61_v2022": sum22_common701,
        "hpo_common61_v2026": sum26_common701,
        "hpo_after_2025_v2022_ncbi": sum22_after25,
        "hpo_after_2025_v2026_ncbi": sum26_after25,
        "temporal_leakage_inflation_by_method": leakage_decomp,
        "clingen_40gene_audit": clingen_res,
    }

    out_path = OUT_DIR / "p4_journal_benchmark_v3.json"
    out_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"SAVED: {out_path} ({len(out_bytes)} bytes, sha256={sha})", flush=True)

    print(f"\n=== HEADLINE: COMMON 61-GENE CROSS-RELEASE EFFECT (n={len(c22_common701)}) & ADDITIVE DECOMPOSITION (n={len(c26_matched_1874):,}) ===")
    print(f"{'Method':30s} | {'C61-CW22':>8s} {'C61-CW26':>8s} {'+C61CW':>7s} | {'C61-GM22':>8s} {'C61-GM26':>8s} {'+C61GM':>7s} | {'All22->26':>11s} | {'Annot+':>6s} {'Index+':>6s}")
    print("-" * 118)
    for m, d in leakage_decomp.items():
        print(f"{m:30s} | {d['common61_cw_2022_pct']:8.2f} {d['common61_cw_2026_pct']:8.2f} {d['common61_cw_growth_pp']:+7.2f} | {d['common61_gm_2022_pct']:8.2f} {d['common61_gm_2026_pct']:8.2f} {d['common61_gm_growth_pp']:+7.2f} | {d['all_top5_2022_pct']:5.2f}->{d['all_top5_2026_matched_pct']:5.2f} | {d['decomp_annot_growth_pp']:+6.2f} {d['decomp_index_expansion_pp']:+6.2f}")

    print("\n=== HEADLINE: CLINGEN HELD-OUT 20-GENE (FAIR CALIBRATED LOGREG vs ACMG-28, n=4,850) ===")
    print(f"{'Model':42s} | {'AUROC':>6s} {'GM-AUC':>6s} {'Strict%':>7s} {'CallAcc':>7s} {'VUS>PLP':>7s} {'Brier':>6s} {'Slope':>6s}")
    print("-" * 105)
    for m, r in clingen_res["blind_models"].items():
        cd = r.get("calibration_and_dca")
        br = f"{cd['brier']:.4f}" if cd else "  --  "
        sl = f"{cd['calibration_slope']:.2f}" if cd else "  --  "
        print(f"{m:42s} | {r['auroc']:6.4f} {r['gene_macro_auroc']:6.4f} {r['strict_definitive_concordance_pct']:7.2f} {r['definitive_called_accuracy_pct']:7.2f} {r['ref_vus_overcalled_plp_n']:7d} {br:>6s} {sl:>6s}")
    print("Tiebreaker sensitivity:", clingen_res["tiebreaker_sensitivity_heldout"])
    print("Fair LogReg dev-tuned cutoffs:", clingen_res["fair_logreg_dev_tuned_cutoffs"])
    print("37 LoF genes variants:", clingen_res["n_variants_in_37_lof_genes"], "| 3 non-LoF genes variants:", clingen_res["n_variants_in_3_non_lof_genes"])
    for pd_row in clingen_res["paired_auroc_deltas"]:
        print(" ", pd_row)


if __name__ == "__main__":
    main()
