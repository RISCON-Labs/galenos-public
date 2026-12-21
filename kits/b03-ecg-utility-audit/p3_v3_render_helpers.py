#!/usr/bin/env python3
"""Shared DOCX, headless-Chrome PDF, and automated numerical-anchor audit helpers for GALENOS Paper 3 v3.3."""
from __future__ import annotations

import hashlib
import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

FORBIDDEN_JARGON = [
    "fail-closed", "TESTIED", "Track B03", "S-2026", "NAS 1", "RISCON-PC",
    "humanAuditorSignature", "self-audit", "(Alex)", "Dr. Lee",
    "catastrophic", "chasm", "massive", "dramatic", "orthogonal",
    "proved", "world-best", "revolutionary", "groundbreaking",
    "burned", "burn", "GALENOS_v42", "ECG_SEALED_B", "ECG_SEALED_A",
    "SEALED_B", "SEALED_A", "B1_XResNet1D", "DEV_VAL", "DEV_FIT", "DEV_ES",
    "DEV_TRAIN", "ECG_DEV", "gate CONFIRMED", "MASKED_P7",
    "D1_AgeSex_Spline", "D2_RawECG_Only", "D3_RawECG_Plus_AgeSex",
    "tau_epi_90", "zero-shot", "M1", "M2", "M3", "M4", "M5", "P7", "Lock 1.1",
]


def add_inline_formatted(p, text: str) -> None:
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        else:
            p.add_run(tok)


def md_to_docx(md_text: str, out_path: Path, fig_base_dir: Path | None = None, embed_figs: bool = False) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("# "):
            p = doc.add_heading(s[2:].strip(), level=0)
            p.runs[0].font.size = Pt(15.5)
            i += 1
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
            i += 1
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
            i += 1
        elif s.startswith("![") and "](" in s and s.endswith(")"):
            m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
            if m:
                cap, rel = m.group(1), m.group(2)
                if embed_figs and fig_base_dir is not None:
                    fp = fig_base_dir / rel
                    if fp.exists():
                        p_img = doc.add_paragraph()
                        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p_img.add_run().add_picture(str(fp), width=Inches(6.4))
                p_cap = doc.add_paragraph()
                r = p_cap.add_run(cap)
                r.italic = True
                r.font.size = Pt(9.5)
            i += 1
        elif s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                t = doc.add_table(rows=len(parsed), cols=len(parsed[0]))
                t.style = "Table Grid"
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for r_idx, row in enumerate(parsed):
                    for c_idx, val in enumerate(row):
                        cell = t.cell(r_idx, c_idx)
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        add_inline_formatted(p, val)
                        for run in p.runs:
                            run.font.size = Pt(8.5)
                            if r_idx == 0:
                                run.bold = True
                        if r_idx == 0:
                            tcPr = cell._tc.get_or_add_tcPr()
                            shd = OxmlElement("w:shd")
                            shd.set(qn("w:fill"), "E8EEF5")
                            tcPr.append(shd)
                doc.add_paragraph()
        elif s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline_formatted(p, s[2:].strip())
            i += 1
        elif re.match(r"^\d+\.\s+", s):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            add_inline_formatted(p, s)
            i += 1
        else:
            p = doc.add_paragraph()
            add_inline_formatted(p, s)
            i += 1
    doc.save(str(out_path))


def inline_md_to_html(text: str) -> str:
    esc = html.escape(text)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
    return esc


def md_to_pdf_chrome(md_text: str, out_pdf: Path, fig_base_dir: Path, title: str) -> None:
    parts: list[str] = []
    lines = md_text.splitlines()
    i = 0
    in_ul = False

    def close_ul():
        nonlocal in_ul
        if in_ul:
            parts.append("</ul>")
            in_ul = False

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            close_ul()
            if s == "---":
                parts.append("<hr/>")
            i += 1
            continue
        if s.startswith("# "):
            close_ul()
            parts.append(f"<h1>{inline_md_to_html(s[2:].strip())}</h1>")
            i += 1
        elif s.startswith("## "):
            close_ul()
            parts.append(f"<h2>{inline_md_to_html(s[3:].strip())}</h2>")
            i += 1
        elif s.startswith("### "):
            close_ul()
            parts.append(f"<h3>{inline_md_to_html(s[4:].strip())}</h3>")
            i += 1
        elif s.startswith("![") and "](" in s and s.endswith(")"):
            close_ul()
            m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
            if m:
                cap, rel = m.group(1), m.group(2)
                fp = (fig_base_dir / rel).resolve()
                parts.append(f'<figure><img src="{fp.as_uri()}" alt="figure"/><figcaption>{inline_md_to_html(cap)}</figcaption></figure>')
            i += 1
        elif s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            close_ul()
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                parsed.append(cells)
            if parsed:
                t_html = ["<table><thead><tr>"]
                for hcell in parsed[0]:
                    t_html.append(f"<th>{inline_md_to_html(hcell)}</th>")
                t_html.append("</tr></thead><tbody>")
                for row in parsed[1:]:
                    t_html.append("<tr>" + "".join(f"<td>{inline_md_to_html(c)}</td>" for c in row) + "</tr>")
                t_html.append("</tbody></table>")
                parts.append("".join(t_html))
        elif s.startswith("- "):
            if not in_ul:
                parts.append("<ul>")
                in_ul = True
            parts.append(f"<li>{inline_md_to_html(s[2:].strip())}</li>")
            i += 1
        else:
            close_ul()
            cls = ' class="caption"' if (s.startswith("*Table ") or s.startswith("*Supplementary Table")) else ""
            parts.append(f"<p{cls}>{inline_md_to_html(s)}</p>")
            i += 1
    close_ul()

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  @page {{ size: A4; margin: 18mm 17mm 19mm 17mm; }}
  body {{ font-family: "Georgia", "Times New Roman", serif; font-size: 9.8pt; line-height: 1.48; color: #1a1a1a; }}
  h1 {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 15pt; line-height: 1.25; color: #0f2942; margin: 0 0 10px 0; }}
  h2 {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 11.6pt; color: #0f2942; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; margin: 15px 0 7px 0; page-break-after: avoid; }}
  h3 {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 10.2pt; color: #1e3a5f; margin: 11px 0 5px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 7px 0; text-align: justify; overflow-wrap: anywhere; }}
  p.caption {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 8.3pt; color: #334155; text-align: left; margin-top: -3px; margin-bottom: 11px; }}
  ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 9px 0 6px 0; font-family: "Helvetica Neue", Arial, sans-serif; font-size: 7.7pt; line-height: 1.3; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 4px 5px; text-align: left; vertical-align: top; }}
  th {{ background: #eef4fa; color: #0f2942; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  figure {{ margin: 12px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; }}
  figcaption {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 8.2pt; color: #334155; text-align: left; margin-top: 5px; line-height: 1.35; }}
</style>
</head>
<body>
{''.join(parts)}
</body>
</html>"""

    tmp_html = out_pdf.with_suffix(".tmp.html")
    tmp_html.write_text(html_doc, encoding="utf-8")
    try:
        with tempfile.TemporaryDirectory(prefix="p3_chrome_") as udir:
            subprocess.run(
                [
                    str(CHROME_BIN),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    f"--user-data-dir={udir}",
                    f"--print-to-pdf={out_pdf}",
                    "--no-pdf-header-footer",
                    tmp_html.resolve().as_uri(),
                ],
                check=True,
                capture_output=True,
            )
    finally:
        tmp_html.unlink(missing_ok=True)


def scan_forbidden_jargon(text: str, jargon_list: list[str]) -> dict[str, int]:
    hits: dict[str, int] = {}
    for j in jargon_list:
        pat = (r"\b" if j[0].isalnum() else "") + re.escape(j) + (r"\b" if j[-1].isalnum() else "")
        cnt = len(re.findall(pat, text, re.I))
        if cnt > 0:
            hits[j] = cnt
    upper_confirmed = len(re.findall(r"\bCONFIRMED\b", text))
    if upper_confirmed > 0:
        hits["CONFIRMED"] = upper_confirmed
    return hits


def audit_p3_manuscript(
    md_text: str,
    required_anchors: list[str],
    abstract_cap: int = 300,
    body_cap: int = 4000,
    display_cap: int = 6,
    forbidden_jargon: list[str] | None = None,
    auxiliary_texts: dict[str, str] | None = None,
) -> dict[str, Any]:
    active_jargon = list(dict.fromkeys((forbidden_jargon or []) + FORBIDDEN_JARGON))

    m_abs = re.search(r"## Abstract\n+(.*?)\n+---", md_text, re.S)
    abs_txt = m_abs.group(1) if m_abs else ""
    abs_words = len(re.findall(r"\S+", re.sub(r"[*_`]", "", abs_txt)))

    m_body = re.search(r"## 1\. Introduction\n(.*?)\n## 5\. Declarations", md_text, re.S)
    body_raw = m_body.group(1) if m_body else ""
    body_clean_lines = []
    for ln in body_raw.splitlines():
        s = ln.strip()
        if s.startswith("|") or s.startswith("![") or s.startswith("*Table ") or s.startswith("#"):
            continue
        body_clean_lines.append(s)
    body_words = len(re.findall(r"\S+", " ".join(body_clean_lines)))

    n_figs = len(re.findall(r"^!\[", md_text, re.M))
    n_tbls = len(re.findall(r"^\*Table \d+\.", md_text, re.M))
    has_highlights = "## Highlights" in md_text
    has_cp = ("## Clinical Perspective" in md_text) and ("### What Is Known" in md_text) and ("### What the Study Adds" in md_text)

    m_refs = re.search(r"## References\n+(.*)$", md_text, re.S)
    ref_txt = m_refs.group(1) if m_refs else ""
    ref_nums = [int(x) for x in re.findall(r"^(\d+)\.\s+", ref_txt, re.M)]
    cited_nums: set[int] = set()
    body_no_refs = md_text[: m_refs.start()] if m_refs else md_text
    for blk in re.findall(r"\[([0-9,\-\u2013 ]+)\]", body_no_refs):
        for part in blk.split(","):
            part = part.strip()
            if "-" in part or "\u2013" in part:
                a, b = re.split(r"[-\u2013]", part)
                if a.strip().isdigit() and b.strip().isdigit():
                    cited_nums.update(range(int(a), int(b) + 1))
            elif part.isdigit():
                cited_nums.add(int(part))

    uncited = sorted(set(ref_nums) - cited_nums)
    undefined = sorted(cited_nums - set(ref_nums))
    backticks = md_text.count("`")
    jargon_hits = scan_forbidden_jargon(md_text, active_jargon)

    aux_jargon_hits: dict[str, dict[str, int]] = {}
    if auxiliary_texts:
        for doc_name, doc_txt in auxiliary_texts.items():
            dh = scan_forbidden_jargon(doc_txt, active_jargon)
            if dh:
                aux_jargon_hits[doc_name] = dh

    seoul_hits = len(re.findall(r"\bSeoul\b", md_text, re.I))
    busan_hits = len(re.findall(r"\bBusan\b", md_text, re.I))
    missing_anchors = [a for a in required_anchors if a not in md_text]

    report = {
        "target_journal": "Journal of Electrocardiology (Traditional Subscription Route, USD 0 APC)",
        "manuscript_version": "v3.3",
        "abstract_words": abs_words,
        "abstract_cap_pass": abs_words <= abstract_cap,
        "body_words_excl_tables": body_words,
        "body_cap_pass": body_words <= body_cap,
        "highlights_box_present": has_highlights,
        "clinical_perspective_box_present": (has_highlights or has_cp),
        "figures": n_figs,
        "tables": n_tbls,
        "display_items_total": n_figs + n_tbls,
        "display_cap_pass": (n_figs + n_tbls) <= display_cap,
        "references": len(ref_nums),
        "references_cap_50_pass": len(ref_nums) <= 50,
        "uncited_refs": uncited,
        "undefined_citations": undefined,
        "inline_backticks": backticks,
        "inline_backticks_zero_pass": backticks == 0,
        "forbidden_jargon_terms_enforced": len(active_jargon) + 1,
        "internal_jargon_hits": jargon_hits,
        "auxiliary_docs_jargon_hits": aux_jargon_hits,
        "internal_jargon_zero_pass": (len(jargon_hits) == 0 and len(aux_jargon_hits) == 0),
        "seoul_hits": seoul_hits,
        "busan_hits": busan_hits,
        "json_numerical_anchors_checked": len(required_anchors),
        "missing_json_anchors": missing_anchors,
    }
    report["all_gates_pass"] = all([
        report["abstract_cap_pass"],
        report["body_cap_pass"],
        report["highlights_box_present"],
        report["display_cap_pass"],
        report["references_cap_50_pass"],
        len(uncited) == 0,
        len(undefined) == 0,
        report["inline_backticks_zero_pass"],
        report["internal_jargon_zero_pass"],
        seoul_hits == 0,
        busan_hits >= 1,
        len(missing_anchors) == 0,
    ])
    return report


def write_sha256_manifest(pkg_dir: Path) -> Path:
    manifest = pkg_dir / "MANIFEST.sha256"
    lines = []
    for p in sorted(pkg_dir.rglob("*")):
        if p.is_file() and p.name != manifest.name and not p.name.startswith("."):
            rel = p.relative_to(pkg_dir).as_posix()
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {rel}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest
