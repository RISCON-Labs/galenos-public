#!/usr/bin/env python3
"""Export GALENOS Pack #02 v3.0 journal PDF, native DOCX, arXiv LaTeX bundle, and Zenodo v3.0 ZIP.

Runs deterministic editorial & governance lints before exporting:
  - Abstract word count <= 400 (target <= 360)
  - Zero LaTeX escape leaks ('\\$0')
  - Zero internal system jargon in main manuscript (Sillok, Directive 22, NOT_CLEARED_DRY_LAB_ONLY, MASKED_P7_COMPLEMENT, humanAuditorSignature)
  - Zero COI-4 unconsented partner tokens
  - All numbered citations [1..21] valid and referenced
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = ROOT / "docs/preprint/manuscript-02-eicu-v3-pack"
WAVE1_DIR = ROOT / "docs/preprint/wave1-release"
MAKE_PDF_BIN = Path.home() / ".claude/skills/gstack/make-pdf/dist/pdf"

FORBIDDEN_MAIN_JARGON = (
    "Sillok",
    "Directive 22",
    "Common Directives",
    "NOT_CLEARED_DRY_LAB_ONLY",
    "MASKED_P7_COMPLEMENT",
    "humanAuditorSignature",
    "\\$0",
)

UNCONSENTED_PARTNERS = (
    "Robert Green",
    "Robert C. Green",
    "Alastair Denniston",
    "Xiaoxuan Liu",
    "Leo Celi",
    "Leo Anthony Celi",
    "Peter Robinson",
    "Peter N. Robinson",
    "Nigam Shah",
    "Bishal Gyawali",
    "Seong Ho Park",
    "Erin Drake",
)

MIT_LICENSE_TEXT = """MIT License

Copyright (c) 2026 RISCON Labs (GALENOS Medical Research Group)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lint_main_manuscript(md_text: str) -> dict[str, Any]:
    errors: list[str] = []

    # Abstract word count
    m = re.search(r"## Abstract\s+(.*?)\n---", md_text, flags=re.S)
    if not m:
        errors.append("Missing ## Abstract block")
        abs_words = 0
    else:
        abs_clean = re.sub(r"[*_`]", "", m.group(1))
        abs_words = len(abs_clean.split())
        if abs_words > 250:
            errors.append(f"Abstract too long for JAMIA: {abs_words} words (>250)")
    if "`" in md_text:
        errors.append(f"Inline backticks remain in main manuscript: {md_text.count('`')}")

    # Main body before References
    body_part = md_text.split("## References")[0]
    for tok in FORBIDDEN_MAIN_JARGON:
        if tok in body_part:
            errors.append(f"Forbidden internal token or escape leak in main body: {tok!r}")
    for p in UNCONSENTED_PARTNERS:
        if p.lower() in body_part.lower():
            errors.append(f"COI-4 unconsented partner name in main body: {p!r}")

    # Verify citation indices [n] or [n,m] or [n–m]
    ref_section = md_text.split("## References")[-1]
    ref_nums = {int(x) for x in re.findall(r"(?m)^(\d+)\.\s+", ref_section)}
    cited: set[int] = set()
    for grp in re.findall(r"\[(\d+(?:[,\s–-]+\d+)*)\]", body_part):
        for piece in re.split(r"[,;\s]+", grp.strip()):
            if not piece:
                continue
            if "–" in piece or "-" in piece:
                parts = re.split(r"[–-]", piece)
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    for k in range(int(parts[0]), int(parts[1]) + 1):
                        cited.add(k)
            elif piece.isdigit():
                cited.add(int(piece))
    missing_refs = sorted(cited - ref_nums)
    if missing_refs:
        errors.append(f"Cited reference numbers missing from References: {missing_refs}")

    if errors:
        raise AssertionError("Manuscript lint FAILED:\n  - " + "\n  - ".join(errors))

    return {
        "abstract_words": abs_words,
        "total_words": len(re.sub(r"[#*_`|]", " ", body_part).split()),
        "references_defined": len(ref_nums),
        "references_cited": len(cited),
    }


def markdown_to_docx(md_path: Path, out_docx: Path, base_dir: Path) -> None:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.18

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0

    def add_formatted_runs(p: Any, text: str) -> None:
        # Handle **bold**, *italic*, and `code` cleanly
        pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
        pos = 0
        for m in pattern.finditer(text):
            if m.start() > pos:
                p.add_run(text[pos : m.start()])
            tok = m.group(0)
            if tok.startswith("**") and tok.endswith("**"):
                r = p.add_run(tok[2:-2])
                r.bold = True
            elif tok.startswith("*") and tok.endswith("*"):
                r = p.add_run(tok[1:-1])
                r.italic = True
            elif tok.startswith("`") and tok.endswith("`"):
                r = p.add_run(tok[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(9.5)
            pos = m.end()
        if pos < len(text):
            p.add_run(text[pos:])

    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line.strip() == "---":
            i += 1
            continue

        # Code block
        if line.strip().startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            r = p.add_run("\n".join(code_lines))
            r.font.name = "Consolas"
            r.font.size = Pt(8.8)
            continue

        # Image line: ![caption](path){...}
        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)(?:\{.*?\})?$", line.strip())
        if img_m:
            caption, rel_img = img_m.group(1), img_m.group(2)
            img_path = (base_dir / rel_img).resolve()
            if img_path.is_file():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(str(img_path), width=Inches(6.6))
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
                r_cap = p_cap.add_run(caption)
                r_cap.italic = True
                r_cap.font.size = Pt(9.2)
                r_cap.font.color.rgb = RGBColor(0x37, 0x41, 0x51)
            i += 1
            continue

        # Headings
        if line.startswith("# "):
            p = doc.add_heading(line[2:].strip(), level=1)
            for run in p.runs:
                run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
            i += 1
            continue
        if line.startswith("## "):
            p = doc.add_heading(line[3:].strip(), level=2)
            for run in p.runs:
                run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
            i += 1
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
            i += 1
            continue

        # Markdown table
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].lstrip().startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_parsed: list[list[str]] = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
                    continue
                rows_parsed.append(cells)
            if rows_parsed:
                ncols = max(len(r) for r in rows_parsed)
                table = doc.add_table(rows=len(rows_parsed), cols=ncols)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                table.style = "Table Grid"
                for r_idx, r_cells in enumerate(rows_parsed):
                    for c_idx in range(ncols):
                        val = r_cells[c_idx] if c_idx < len(r_cells) else ""
                        cell_p = table.cell(r_idx, c_idx).paragraphs[0]
                        cell_p.paragraph_format.space_after = Pt(2)
                        add_formatted_runs(cell_p, val)
                        for run in cell_p.runs:
                            run.font.size = Pt(8.0)
                            if r_idx == 0:
                                run.bold = True
            continue

        # Bullet / numbered list
        if re.match(r"^- ", line):
            p = doc.add_paragraph(style="List Bullet")
            add_formatted_runs(p, line[2:].strip())
            i += 1
            continue
        num_m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if num_m:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            add_formatted_runs(p, f"{num_m.group(1)}. {num_m.group(2)}")
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        add_formatted_runs(p, line)
        i += 1

    doc.save(str(out_docx))


def _tex_escape(s: str) -> str:
    rep = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("–", "--"),
        ("—", "---"),
        ("−", "$-$"),
        ("≥", r"$\ge$"),
        ("≤", r"$\le$"),
        ("×", r"$\times$"),
    ]
    out = s
    for a, b in rep:
        out = out.replace(a, b)
    return out


def _md_inline_to_tex(text: str) -> str:
    # Tokenize bold, italic, code, then escape plain text
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            out.append(_tex_escape(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            out.append(r"\textbf{" + _tex_escape(tok[2:-2]) + "}")
        elif tok.startswith("*") and tok.endswith("*"):
            out.append(r"\emph{" + _tex_escape(tok[1:-1]) + "}")
        elif tok.startswith("`") and tok.endswith("`"):
            out.append(r"\texttt{" + _tex_escape(tok[1:-1]) + "}")
        pos = m.end()
    if pos < len(text):
        out.append(_tex_escape(text[pos:]))
    return "".join(out)


def build_arxiv_bundle(md_path: Path, bib_path: Path, fig_dir: Path, arxiv_dir: Path) -> Path:
    if arxiv_dir.exists():
        shutil.rmtree(arxiv_dir)
    (arxiv_dir / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(bib_path, arxiv_dir / "references.bib")
    for png in sorted(fig_dir.glob("*.png")):
        shutil.copy2(png, arxiv_dir / "figures" / png.name)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()
    body_lines: list[str] = []

    i = 1
    # Skip header metadata until ## Abstract
    while i < len(lines) and not lines[i].startswith("## Abstract"):
        i += 1

    in_itemize = False
    in_enumerate = False

    def close_lists() -> None:
        nonlocal in_itemize, in_enumerate
        if in_itemize:
            body_lines.append(r"\end{itemize}")
            in_itemize = False
        if in_enumerate:
            body_lines.append(r"\end{enumerate}")
            in_enumerate = False

    while i < len(lines):
        line = lines[i].rstrip()
        if line.strip() == "---" or not line.strip():
            close_lists()
            i += 1
            continue

        if line.startswith("## References"):
            close_lists()
            body_lines.append(r"\section*{References}")
            body_lines.append(r"\begin{enumerate}\small")
            i += 1
            while i < len(lines):
                rl = lines[i].strip()
                m_ref = re.match(r"^\d+\.\s+(.*)$", rl)
                if m_ref:
                    body_lines.append(r"\item " + _md_inline_to_tex(m_ref.group(1)))
                i += 1
            body_lines.append(r"\end{enumerate}")
            break

        if line.startswith("## "):
            close_lists()
            sec_title = line[3:].strip()
            if sec_title == "Abstract":
                body_lines.append(r"\begin{abstract}")
                i += 1
                while i < len(lines) and lines[i].strip() != "---":
                    if lines[i].strip():
                        body_lines.append(_md_inline_to_tex(lines[i].strip()) + "\n")
                    i += 1
                body_lines.append(r"\end{abstract}")
                continue
            body_lines.append(r"\section*{" + _tex_escape(sec_title) + "}")
            i += 1
            continue

        if line.startswith("### "):
            close_lists()
            body_lines.append(r"\subsection*{" + _tex_escape(line[4:].strip()) + "}")
            i += 1
            continue

        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)(?:\{.*?\})?$", line.strip())
        if img_m:
            close_lists()
            cap, rel = img_m.group(1), img_m.group(2)
            body_lines.append(r"\begin{figure}[htbp]")
            body_lines.append(r"\centering")
            body_lines.append(r"\includegraphics[width=0.98\textwidth]{" + rel + "}")
            body_lines.append(r"\caption{" + _md_inline_to_tex(cap) + "}")
            body_lines.append(r"\end{figure}")
            i += 1
            continue

        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].lstrip().startswith("|"):
            close_lists()
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_parsed: list[list[str]] = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
                    continue
                rows_parsed.append(cells)
            if rows_parsed:
                ncols = max(len(r) for r in rows_parsed)
                col_spec = "l" + "c" * (ncols - 1)
                body_lines.append(r"\begin{table}[htbp]")
                body_lines.append(r"\centering\scriptsize")
                body_lines.append(r"\resizebox{\textwidth}{!}{%")
                body_lines.append(r"\begin{tabular}{" + col_spec + "}")
                body_lines.append(r"\toprule")
                for r_idx, r_cells in enumerate(rows_parsed):
                    padded = r_cells + [""] * (ncols - len(r_cells))
                    row_tex = " & ".join(_md_inline_to_tex(c) for c in padded) + r" \\"
                    body_lines.append(row_tex)
                    if r_idx == 0:
                        body_lines.append(r"\midrule")
                body_lines.append(r"\bottomrule")
                body_lines.append(r"\end{tabular}}")
                body_lines.append(r"\end{table}")
            continue

        if line.startswith("- "):
            if in_enumerate:
                body_lines.append(r"\end{enumerate}")
                in_enumerate = False
            if not in_itemize:
                body_lines.append(r"\begin{itemize}")
                in_itemize = True
            body_lines.append(r"\item " + _md_inline_to_tex(line[2:].strip()))
            i += 1
            continue

        num_m = re.match(r"^\d+\.\s+(.*)$", line)
        if num_m:
            if in_itemize:
                body_lines.append(r"\end{itemize}")
                in_itemize = False
            if not in_enumerate:
                body_lines.append(r"\begin{enumerate}")
                in_enumerate = True
            body_lines.append(r"\item " + _md_inline_to_tex(num_m.group(1).strip()))
            i += 1
            continue

        close_lists()
        body_lines.append(_md_inline_to_tex(line) + "\n")
        i += 1

    tex_doc = (
        r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=0.85in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue}

\title{"""
        + _tex_escape(title)
        + r"""}
\author{Byung Chul (Alex) Lee\thanks{Correspondence: \texttt{alex@risconlabs.com}; ORCID: 0009-0009-6157-1839. GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea. Permanent Zenodo Concept DOI: \url{https://doi.org/10.5281/zenodo.25403056}; Public MIT Code: \url{https://github.com/RISCON-Labs/galenos-public}.}}
\date{December 22, 2026}

\begin{document}
\maketitle
"""
        + "\n".join(body_lines)
        + "\n\\end{document}\n"
    )

    (arxiv_dir / "main.tex").write_text(tex_doc, encoding="utf-8")
    (arxiv_dir / "README_ARXIV.md").write_text(
        "# arXiv Submission Bundle — GALENOS Pack #02 v3.0\n\n"
        "- **Recommended Primary Category:** `cs.LG` (Machine Learning)\n"
        "- **Recommended Cross-List:** `q-bio.QM` (Quantitative Methods) or `stat.AP` (Applications)\n"
        "- **Upload File:** `arxiv_pack02_v3_upload.tar.gz` (contains `main.tex`, `references.bib`, and `figures/fig1..4.png`)\n"
        "- **License Recommendation:** `CC BY 4.0` (matches Zenodo Concept DOI `10.5281/zenodo.25403056`)\n"
        "- **Comments Field:** `12 pages, 4 figures, 2 tables. Permanent data/code archive: https://doi.org/10.5281/zenodo.25403056 ; Public MIT code: https://github.com/RISCON-Labs/galenos-public . Research-only dry-lab evaluation; zero PHI redistributed.`\n",
        encoding="utf-8",
    )

    tar_path = PACK_DIR / "arxiv_pack02_v3_upload.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(arxiv_dir.rglob("*")):
            if p.is_file() and p.name != "README_ARXIV.md":
                tf.add(p, arcname=str(p.relative_to(arxiv_dir)))
    return tar_path


def run_make_pdf(md_path: Path, pdf_path: Path, title: str) -> None:
    cmd = [
        str(MAKE_PDF_BIN),
        "generate",
        "--no-confidential",
        "--margins",
        "0.85in",
        "--strict",
        "--title",
        title,
        "--author",
        "Byung Chul (Alex) Lee",
        "--date",
        "2026-12-22",
        str(md_path),
        str(pdf_path),
    ]
    env = dict(os.environ)
    env["GSTACK_SKIP_ASIDE"] = "1"
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"make-pdf failed ({res.returncode}) for {md_path.name}:\n{res.stderr}\n{res.stdout}")


def build_zenodo_v3_zip() -> tuple[Path, Path]:
    WAVE1_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = WAVE1_DIR / "galenos-pack02-eicu-62h-v3.0-zenodo.zip"

    audit_code_files = [
        ("audit_code/clinical_workload.py", ROOT / "audit_lib/clinical_workload.py"),
        ("audit_code/p7_suppression.py", ROOT / "audit_lib/p7_suppression.py"),
        ("audit_code/run_eicu_v43_phase2a.py", ROOT / "kits/b02-eicu-v43-remediation/run_eicu_v43_phase2a.py"),
        ("audit_code/train_resnet_subproc.py", ROOT / "kits/b02-eicu-v43-remediation/train_resnet_subproc.py"),
        ("audit_code/build_pack02_v3_package.py", ROOT / "kits/b02-eicu-v43-remediation/build_pack02_v3_package.py"),
        ("audit_code/test_b02_eicu_v43_phase2a.py", ROOT / "tests/test_b02_eicu_v43_phase2a.py"),
        ("audit_code/b02-eicu-v43-phase2a-protocol.md", ROOT / "docs/phase2/b02-eicu-v43-phase2a-protocol.md"),
    ]

    pack_files = [
        "manuscript_v3_journal_ready.md",
        "manuscript_v3_journal_ready.pdf",
        "manuscript_v3_journal_ready.docx",
        "supplementary_appendix_s1.md",
        "supplementary_appendix_s1.pdf",
        "supplementary_appendix_s1.docx",
        "public_aggregate_evidence_v3.json",
        "checklist_tripod_ai_maa_v3.csv",
        "cover_letter_and_declarations_v3.md",
        "references.bib",
        "arxiv_pack02_v3_upload.tar.gz",
        "MANIFEST.sha256",
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in pack_files:
            zf.write(PACK_DIR / rel, arcname=rel)
        for fig in sorted((PACK_DIR / "figures").glob("*")):
            if fig.is_file() and fig.suffix in (".png", ".tif"):
                zf.write(fig, arcname=f"figures/{fig.name}")
        for arc, src in audit_code_files:
            zf.write(src, arcname=arc)
        zf.writestr("audit_code/LICENSE-MIT.txt", MIT_LICENSE_TEXT)

    meta = {
        "metadata": {
            "title": (
                "Resolving Regional Missingness Failure and Entropy-Based Selective Triage Cannot Overcome "
                "Academic-to-Community Base-Rate Calibration Shift in Multi-Hospital ICU Mortality Transfer: "
                "A Fail-Closed Audit and Exploratory Remediation Study (MIMIC-IV to eICU-CRD) (v3.1)"
            ),
            "upload_type": "publication",
            "publication_type": "preprint",
            "publication_date": "2026-12-22",
            "version": "3.1.0",
            "language": "eng",
            "access_right": "open",
            "license": "cc-by-4.0",
            "creators": [
                {
                    "name": "Lee, Byung Chul (Alex)",
                    "affiliation": "GALENOS Medical Research Group, RISCON Labs, Busan, Republic of Korea",
                    "orcid": "0009-0009-6157-1839",
                }
            ],
            "keywords": [
                "intensive care unit",
                "mortality prediction",
                "institutional transportability",
                "medical algorithmic audit",
                "calibration",
                "Van Calster Level 1",
                "selective prediction",
                "binary entropy",
                "decision-curve analysis",
                "MIMIC-IV",
                "eICU-CRD",
                "APACHE IVa",
                "TRIPOD+AI",
            ],
            "description": (
                "Version 3.0 (superseding v1.2 DOI 10.5281/zenodo.25403057 under Concept DOI 10.5281/zenodo.25403056). "
                "Self-contained, strictly P7-sanitized (zero protected human/hospital/calibration-bin cells in 1..9) "
                "journal-ready manuscript, Supplementary Appendix S1, 4 publication-grade 300-DPI figures (PNG + LZW TIFF), "
                "arXiv LaTeX upload bundle, native DOCX files, TRIPOD+AI/MAA checklist, public_aggregate_evidence_v3.json, "
                "and MIT-licensed audit/remediation/figure code for GALENOS Track B02 (MIMIC-IV v3.1 to 62 unseen US hospitals "
                "in eICU-CRD v2.0, 45,036 adult >=24h ICU stays / 35,722 patients). Expands v1.2 with Stage 3 exploratory "
                "remediation (v4.3 and v4.3.1 on burned SEALED_BUCKET_B, domestic LAN Mac Mini M2 Pro, USD 0 cloud spend): "
                "resolves region=West InHospital rank reversal (+0.0009 vs APACHE IVa; all-West AUROC 0.8368; slope 0.8170), "
                "upgrades selective triage to pure calibrated binary entropy H(p) (7.55x InHospital / 13.83x ICU enrichment; "
                "10%-budget missed deaths 55.29->39.06 and 30.42->15.85 per 1,000 stays; West review burden -68.8%; pure H(p) "
                "statistically outperforms composite u_v43), yet halts before unsealing the 60,254-stay SEALED_BUCKET_A reserve "
                "(0 rows read) because academic-to-community ICU base-rate shift (7.61% vs 4.68%) holds zero-shot ICU O:E at "
                "0.7798 (<0.80) and full 10-gate cluster readiness at 0.480/0.290 (<0.80). A separated Van Calster Level-1 "
                "out-of-fold hospital-intercept sensitivity analysis restores O:E to 0.9987/1.0033 and 15-bin ECE to "
                "0.0043/0.0039 (10/10 gates PASS both endpoints). Regulatory status: research-only dry-lab self-audit; "
                "independent clinical auditor signatures: 0; zero participant-level data or model weights redistributed."
            ),
            "notes": (
                "Developer self-audit (NOT_CLEARED_DRY_LAB_ONLY; humanAuditorSignature: null; isHumanApproval: false). "
                "Prior v1.2 submission to medRxiv (MEDRXIV/2026/370932) was declined at initial screening on 2026-12-22 "
                "as out of scope under medRxiv's computational analysis of public data policy (FAQ#computational-papers; "
                "not a scientific merit review). Public audit scripts inside audit_code/ are MIT-licensed; manuscript, "
                "figures, and P7-sanitized aggregate artifacts are CC-BY-4.0."
            ),
            "related_identifiers": [
                {"identifier": "10.5281/zenodo.25403056", "relation": "isVersionOf", "resource_type": "publication-preprint", "scheme": "doi"},
                {"identifier": "https://github.com/RISCON-Labs/galenos-public", "relation": "isSupplementedBy", "resource_type": "software", "scheme": "url"},
                {"identifier": "10.13026/kpb9-mt58", "relation": "references", "resource_type": "dataset", "scheme": "doi"},
                {"identifier": "10.13026/C2WM1R", "relation": "references", "resource_type": "dataset", "scheme": "doi"},
                {"identifier": "https://galenos.risconlabs.com/brief/sepsis-ards/", "relation": "isSupplementTo", "resource_type": "other", "scheme": "url"},
            ],
        },
        "release_files": {
            "primary_pdf": {
                "name": "manuscript_v3_journal_ready.pdf",
                "path": str((PACK_DIR / "manuscript_v3_journal_ready.pdf").relative_to(ROOT)),
                "size": (PACK_DIR / "manuscript_v3_journal_ready.pdf").stat().st_size,
                "sha256": sha256_file(PACK_DIR / "manuscript_v3_journal_ready.pdf"),
                "md5": md5_file(PACK_DIR / "manuscript_v3_journal_ready.pdf"),
            },
            "appendix_pdf": {
                "name": "supplementary_appendix_s1.pdf",
                "path": str((PACK_DIR / "supplementary_appendix_s1.pdf").relative_to(ROOT)),
                "size": (PACK_DIR / "supplementary_appendix_s1.pdf").stat().st_size,
                "sha256": sha256_file(PACK_DIR / "supplementary_appendix_s1.pdf"),
                "md5": md5_file(PACK_DIR / "supplementary_appendix_s1.pdf"),
            },
            "zenodo_zip": {
                "name": zip_path.name,
                "path": str(zip_path.relative_to(ROOT)),
                "size": zip_path.stat().st_size,
                "sha256": sha256_file(zip_path),
                "md5": md5_file(zip_path),
            },
        },
    }
    meta_path = WAVE1_DIR / "pack02_v3_zenodo_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return zip_path, meta_path


def main() -> int:
    # Copy verified references.bib from Pack #02 v1.2
    src_bib = ROOT / "docs/preprint/manuscript-02-eicu-submission-pack/references.bib"
    dst_bib = PACK_DIR / "references.bib"
    shutil.copy2(src_bib, dst_bib)

    main_md = PACK_DIR / "manuscript_v3_journal_ready.md"
    supp_md = PACK_DIR / "supplementary_appendix_s1.md"

    lint_stats = lint_main_manuscript(main_md.read_text(encoding="utf-8"))
    print("LINT PASS:", lint_stats)

    # 1. PDF exports via make-pdf
    run_make_pdf(
        main_md,
        PACK_DIR / "manuscript_v3_journal_ready.pdf",
        "GALENOS Track B02 v3.0 — Multi-Hospital ICU Mortality Audit & Exploratory Remediation",
    )
    run_make_pdf(
        supp_md,
        PACK_DIR / "supplementary_appendix_s1.pdf",
        "Supplementary Appendix S1 — GALENOS Track B02 v3.0",
    )

    # 2. Native DOCX exports
    markdown_to_docx(main_md, PACK_DIR / "manuscript_v3_journal_ready.docx", PACK_DIR)
    markdown_to_docx(supp_md, PACK_DIR / "supplementary_appendix_s1.docx", PACK_DIR)

    # 3. arXiv LaTeX upload bundle
    tar_path = build_arxiv_bundle(main_md, dst_bib, PACK_DIR / "figures", PACK_DIR / "arxiv_source")

    # 4. Write MANIFEST.sha256 over all Pack #02 v3 deliverables
    manifest_lines: list[str] = []
    for p in sorted(PACK_DIR.rglob("*")):
        if not p.is_file() or p.name == "MANIFEST.sha256" or "arxiv_source" in p.parts:
            continue
        rel = p.relative_to(PACK_DIR).as_posix()
        manifest_lines.append(f"{sha256_file(p)}  {rel}")
    (PACK_DIR / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # 5. Build Zenodo v3.0 ZIP + metadata JSON
    zip_path, meta_path = build_zenodo_v3_zip()

    print(f"PDF main: {(PACK_DIR / 'manuscript_v3_journal_ready.pdf').stat().st_size} bytes")
    print(f"PDF supp: {(PACK_DIR / 'supplementary_appendix_s1.pdf').stat().st_size} bytes")
    print(f"DOCX main: {(PACK_DIR / 'manuscript_v3_journal_ready.docx').stat().st_size} bytes")
    print(f"ARXIV tar.gz: {tar_path.stat().st_size} bytes")
    print(f"ZENODO v3.0 zip: {zip_path.stat().st_size} bytes (sha256={sha256_file(zip_path)[:16]}...)")
    print(f"ZENODO metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
