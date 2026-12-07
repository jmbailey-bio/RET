#!/usr/bin/env python3
"""Compile RET_Translational_Pharmacology_Preprint.md into a publication-grade 300-DPI PDF."""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "RET_Translational_Pharmacology_Preprint.md"
PDF_PATH = BASE_DIR / "RET_Translational_Pharmacology_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/fig1_ret_depmap_codependency.png": (
        "Figure 1. Dual Functional Genomics Blindspot for RET in Open Targets 26.09 (DepMap 2026Q1, N = 1,208) and "
        "Lineage-Stratified E3-Ligase Asymmetry. (A) GRCh38 genomic map of canonical RET51 (ENST00000355710, exons 1–20) "
        "demonstrating that 11/11 (100.0%) DepMap CRISPR guides across Avana (4/4), Humagne (2/2), and KY (5/5) cut "
        "strictly upstream (−2,913 to −39,302 bp) of the canonical exon-12 fusion breakpoint (chr10:43,116,584) inside "
        "deleted extracellular exons, compounded by 0/1,208 screened RET-fusion or MTC RET-mutant models. (B) Essentiality "
        "rates (% models with Chronos < −0.5) across Thyroid Non-MTC (N = 11), NSCLC (N = 98), RET-High Breast (N = 10), "
        "RET-High Neuroblastoma (N = 22), and Pan-Cancer (N = 1,208), highlighting NSCLC SHC1 enrichment (q = 0.0181), "
        "non-MTC thyroid BRAF/RAS bypass of GRB2/PTPN11, universal BCL2L1/MCL1 survival dependence, and stark VHL "
        "(72.7%–90.9% essential) vs. CRBN (0.0% essential; pan-cancer paired Wilcoxon p = 3.25 × 10⁻¹⁹⁵) asymmetry."
    ),
    "figures/fig2_ret_transcriptomics_cellgemma.png": (
        "Figure 2. Five-Cohort Human RET-Fusion Bulk RNA-Seq Re-Analysis (N = 59 Profiles) and Zero-Shot CellGemma "
        "Prompt-Divergence Audit. (A) Empirical log2FC heatmap (TwoSlopeNorm vcenter = 0.0) across 7 acute RET-TKI "
        "contrasts (left of dashed line: GSE261830 selpercatinib, GSE168526 RXDX-105 including refractory CUTO32*, "
        "GSE211371 pralsetinib 24 h, GSE199021 BLU6864 6 h) and 3 adaptive/resistant contrasts (right: pralsetinib-adapted "
        "TPC-1, FGFRi combination GSE199018, ponatinib-resistant LC-2/ad GSE98030; † global BH-FDR q < 0.05, * local "
        "BH-FDR q < 0.05), resolving conserved RET/MAPK and mitotic/lipogenic collapse alongside adaptive ERBB3, CCN1 "
        "(YAP), EGFR, and AXL bypass. (B) Empirical DEG directional concordance across all 5 tracked CellGemma prompts, "
        "exposing below-chance prompt collapse for selpercatinib (31.18%, 61 false +RPL/RPS calls, 0/10 MAPK recall) and "
        "pralsetinib (36.6%–36.9%) versus 96.52% (222/230, p = 2.06 × 10⁻⁵⁵) concordance for RET PROTAC degrader."
    ),
    "figures/fig3_ret_faers_safety.png": (
        "Figure 3. Indication-Stratified Primary-Source FDA FAERS Disproportionality (2020Q1–2026Q3, N = 9,779,939 "
        "Unique Cases), Disjoint Head-to-Head / DDI Contrasts, and Temporal Reporting Audit. (A) Log-scale ROR (95% CI) "
        "in zero-leakage NSCLC_Only (N = 70,131), Thyroid_MTC_Only (N = 7,365), and MTC_Only (N = 491) strata separating "
        "selpercatinib chylothorax (ROR 20.84), hepatotoxicity (ROR 5.12–6.89), hypersensitivity (ROR 3.70), and QTc "
        "(ROR 5.22–8.16) from pralsetinib cytopenias (ROR 2.32), serious/opportunistic infections (ROR 2.63; Nov 2026 "
        "Boxed Warning*), and ILD (ROR 1.57–2.71), vandetanib QTc (ROR 7.62–15.55; Boxed Warning*), and lenvatinib "
        "hypertension/hemorrhage. (B) Strictly disjoint (0-overlap) head-to-head and DDI odds ratios confirming post-ICI "
        "selpercatinib hypersensitivity (OR 14.90) and non-Class-III QTc co-medication amplification (OR 19.57). "
        "(C) Annual FAERS PS volume (2020–2026Q3) documenting Weber launch peaks and post-June 2023 GAVRETO MTC withdrawal."
    ),
    "figures/fig4_ret_structure_protac.png": (
        "Figure 4. 14-Structure Atomic-Resolution Human RET Kinase Resistance Landscape (1.64–2.75 Å) and RDKit-Validated "
        "G810R/V804M-Compatible PROTAC Blueprints. (A) Kabsch-superposed heavy-atom distances to experimental 6I83 "
        "Met804 gatekeeper (x-axis) versus outward G810R solvent-front vector (y-axis), delineating Type-I 2IVU "
        "vandetanib V804M clash (1.37 Å), wrap-around 7JU6 selpercatinib / 7JU5 pralsetinib V804M bypass (4.63–5.41 Å) "
        "with G810R clash (1.78–2.81 Å), and next-generation 7DUA vepafestinib-core G810R clearance (4.02 Å). (B) RDKit "
        "TPSA vs. Crippen cLogP design space colored by BasN_pH7.4 hERG/QTc risk tier, matching real-world FAERS QTc "
        "ordering. (C1–C4) High-DPI 2D structures with explicit CIP stereochemistry and verified InChIKeys for priority "
        "degraders RET-PROTAC-1, RET-PROTAC-3, and pan-mutant G810R/V804M BasN = 0 leads RET-PROTAC-5 (CRBN) and RET-PROTAC-6 (VHL)."
    ),
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str, max_h_in: float) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" style="max-height:{max_h_in}in;" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    reps = [
        (
            r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>fig1_ret_depmap_codependency\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig1_ret_depmap_codependency.png", 3.00),
        ),
        (
            r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>fig2_ret_transcriptomics_cellgemma\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig2_ret_transcriptomics_cellgemma.png", 3.30),
        ),
        (
            r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>fig3_ret_faers_safety\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig3_ret_faers_safety.png", 3.75),
        ),
        (
            r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>fig4_ret_structure_protac\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig4_ret_structure_protac.png", 3.85),
        ),
    ]
    for pat, rep in reps:
        html, n = re.subn(pat, rep, html)
        assert n == 1, f"Expected 1 match for {pat}, got {n}"
    return html


def postprocess_html(html: str) -> str:
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"<p><em>(\*?Source:)", r'<p class="table-footnote"><em>\1', html)
    html = re.sub(r"(<h2>5\. Data &amp; Code Availability</h2>\s*)<p>", r'\1<p class="left-p">', html, count=1)
    html = re.sub(r'(<p class="left-p">.*?</p>\s*)<ul>', r'\1<ul class="data-list">', html, count=1, flags=re.DOTALL)
    html = re.sub(r"(<h2>6\. References</h2>\s*)<ol>", r'\1<ol class="refs-list">', html, count=1)

    idx = [0]

    def repl_tbl(_):
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    # Keep numeric exponents, CIs, units, and short code pills non-wrapping
    html = re.sub(r"(\d)\s+(Å²|Å|Da|nM|µM|bp|h\b)", r"\1&nbsp;\2", html)
    html = re.sub(r"\b(ROR|OR)\s+(<strong>)?(\d)", r"\1&nbsp;\2\3", html)
    html = html.replace("× 10", "×&nbsp;10")
    html = re.sub(r"\[(\d+\.\d+[–-]\d+\.\d+)\]", r'<span class="ci-nowrap">[\1]</span>', html)

    def wrap_short_code(m):
        inner = m.group(1)
        if len(inner) <= 32 and (
            " " not in inner.replace("\u00a0", "").replace("&nbsp;", "")
            or re.match(r"^(p\s*=|q\s*=|r\s*=|N\s*=|n\s*=|OR[\s&]|ROR[\s&]|PMID:|NCT|MW\s|cLogP|TPSA|BasN|HBD|Rot|DOI:|PDB:|Chronos)", inner)
        ):
            return f'<code class="nowrap">{inner}</code>'
        return f"<code>{inner}</code>"

    html = re.sub(r"<code>([^<]+)</code>", wrap_short_code, html)
    return html


CSS = """
@page {
  size: letter;
  margin: 0.43in 0.47in 0.49in 0.47in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 7.95pt;
  line-height: 1.29;
  color: #111827;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 12.2pt;
  line-height: 1.23;
  color: #0f172a;
  margin: 0 0 6pt 0;
  padding-bottom: 5pt;
  border-bottom: 1.5pt solid #1d4ed8;
}
h2 {
  font-size: 10.2pt;
  color: #0f172a;
  margin: 9pt 0 3.8pt 0;
  padding-bottom: 2pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 8.95pt;
  color: #1e3a8a;
  margin: 7.2pt 0 2.8pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p { margin: 0 0 4.8pt 0; text-align: justify; hyphens: auto; }
p.meta-block { text-align: left; hyphens: none; line-height: 1.38; font-size: 8.15pt; }
p.left-p { text-align: left; hyphens: none; }
p.table-title { margin: 6.5pt 0 2.4pt 0; break-after: avoid; page-break-after: avoid; text-align: left; hyphens: none; }
p.table-footnote { font-size: 6.95pt; line-height: 1.25; color: #334155; text-align: left; hyphens: none; margin: -4.0pt 0 6.5pt 0; }
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 6pt 0; }
ul, ol { margin: 2pt 0 4.5pt 0; padding-left: 14pt; }
li { margin-bottom: 2.0pt; text-align: justify; hyphens: auto; }
ul.data-list li { text-align: left; hyphens: none; font-size: 7.8pt; }
ol.refs-list { font-size: 6.30pt; line-height: 1.13; margin-top: 2pt; }
ol.refs-list li { margin-bottom: 0.75pt; text-align: left; hyphens: none; }
ol.refs-list code { font-size: 5.75pt; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 6.9pt;
  background: #f1f5f9;
  padding: 0.3pt 1.4pt;
  border-radius: 2pt;
  color: #0f172a;
  overflow-wrap: anywhere;
  hyphens: none;
  -webkit-hyphens: none;
}
code.nowrap {
  white-space: nowrap;
  overflow-wrap: normal;
  hyphens: none;
}
span.ci-nowrap { white-space: nowrap; }
a { color: #1d4ed8; text-decoration: none; hyphens: none; }
table.tbl {
  width: 100%;
  border-collapse: collapse;
  margin: 2.8pt 0 6.0pt 0;
  font-size: 6.2pt;
  line-height: 1.20;
  table-layout: fixed;
}
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  text-align: left;
  padding: 2.4pt 2.4pt;
  border-top: 1.1pt solid #334155;
  border-bottom: 0.8pt solid #475569;
  vertical-align: bottom;
  overflow-wrap: break-word;
  hyphens: none;
}
table.tbl th code { white-space: normal; font-size: 5.9pt; }
table.tbl td {
  padding: 2.0pt 2.4pt;
  border-bottom: 0.5pt solid #cbd5e1;
  vertical-align: top;
  overflow-wrap: break-word;
  hyphens: none;
}
table.tbl tr { break-inside: avoid; page-break-inside: avoid; }
table.tbl tbody tr:nth-child(even) { background: #f8fafc; }
table.tbl td em { white-space: nowrap; }
table.tbl td code { font-size: 5.8pt; padding: 0.15pt 1.0pt; }

/* Table 1: DepMap 8 cols */
table.tbl-1 th:nth-child(1) { width: 7.5%; }
table.tbl-1 th:nth-child(2) { width: 17.5%; }
table.tbl-1 th:nth-child(n+3):nth-child(-n+7) { width: 9.0%; text-align: center; }
table.tbl-1 td:nth-child(n+3):nth-child(-n+7) { text-align: center; }
table.tbl-1 th:nth-child(8) { width: 30.0%; }

/* Table 2: CellGemma 8 cols */
table.tbl-2 th:nth-child(1) { width: 16.5%; }
table.tbl-2 th:nth-child(2) { width: 15.5%; }
table.tbl-2 th:nth-child(3) { width: 11.5%; }
table.tbl-2 th:nth-child(4) { width: 15.5%; }
table.tbl-2 th:nth-child(5) { width: 14.0%; }
table.tbl-2 th:nth-child(6) { width: 8.5%; }
table.tbl-2 th:nth-child(7) { width: 7.5%; }
table.tbl-2 th:nth-child(8) { width: 11.0%; }

/* Table 3: FAERS 5 cols */
table.tbl-3 { font-size: 5.95pt; }
table.tbl-3 th:nth-child(1) { width: 14.5%; }
table.tbl-3 th:nth-child(2) { width: 22.5%; }
table.tbl-3 th:nth-child(3) { width: 20.5%; }
table.tbl-3 th:nth-child(4) { width: 23.5%; }
table.tbl-3 th:nth-child(5) { width: 19.0%; }

/* Table 4: DDI 8 cols */
table.tbl-4 { font-size: 5.9pt; }
table.tbl-4 th:nth-child(1) { width: 25.0%; }
table.tbl-4 th:nth-child(2) { width: 11.5%; }
table.tbl-4 th:nth-child(3) { width: 12.5%; }
table.tbl-4 th:nth-child(4) { width: 13.5%; }
table.tbl-4 th:nth-child(5) { width: 9.5%; }
table.tbl-4 th:nth-child(6) { width: 9.5%; }
table.tbl-4 th:nth-child(7) { width: 9.5%; }
table.tbl-4 th:nth-child(8) { width: 9.0%; }

/* Table 5: PDB 9 cols */
table.tbl-5 { font-size: 5.85pt; }
table.tbl-5 th:nth-child(1) { width: 6.0%; }
table.tbl-5 th:nth-child(2) { width: 17.0%; }
table.tbl-5 th:nth-child(3) { width: 5.5%; }
table.tbl-5 th:nth-child(4) { width: 10.5%; }
table.tbl-5 th:nth-child(5) { width: 13.5%; }
table.tbl-5 th:nth-child(6) { width: 6.5%; }
table.tbl-5 th:nth-child(7) { width: 11.5%; }
table.tbl-5 th:nth-child(8) { width: 6.5%; }
table.tbl-5 th:nth-child(9) { width: 23.0%; }

/* Table 6: RDKit 11 cols */
table.tbl-6 { font-size: 5.6pt; }
table.tbl-6 th, table.tbl-6 td { padding: 1.8pt 1.8pt; }
table.tbl-6 td code { font-size: 5.25pt; }
table.tbl-6 th:nth-child(1) { width: 11.5%; }
table.tbl-6 th:nth-child(2) { width: 18.0%; }
table.tbl-6 th:nth-child(3) { width: 5.5%; }
table.tbl-6 th:nth-child(4) { width: 4.5%; }
table.tbl-6 th:nth-child(5) { width: 5.5%; }
table.tbl-6 th:nth-child(6) { width: 5.8%; }
table.tbl-6 th:nth-child(7) { width: 4.4%; text-align: center; }
table.tbl-6 td:nth-child(7) { text-align: center; }
table.tbl-6 th:nth-child(8) { width: 9.3%; }
table.tbl-6 th:nth-child(9) { width: 9.5%; }
table.tbl-6 th:nth-child(10) { width: 4.5%; }
table.tbl-6 th:nth-child(11) { width: 21.5%; }
table.tbl-6 td:nth-child(11) code { white-space: nowrap; font-size: 5.0pt; }

figure.pub-fig {
  margin: 5.0pt 0 6.5pt 0;
  padding: 4.0pt 5.0pt;
  border: 0.6pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure.pub-fig img { max-width: 100%; height: auto; display: block; margin: 0 auto 3.0pt auto; }
figure.pub-fig figcaption { font-size: 6.9pt; line-height: 1.25; color: #334155; text-align: left; hyphens: none; }
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError("Google Chrome / Chromium not found.")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = inject_figures(body)
    body = postprocess_html(body)
    TMP_HTML.write_text(
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />'
        f'<meta name="author" content="Jacob M. Bailey" />'
        f"<title>RET Translational Pharmacology Preprint</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>",
        encoding="utf-8",
    )
    cmd = [
        find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stdout, res.stderr, file=sys.stderr)
        sys.exit(1)
    try:
        import pymupdf
        doc = pymupdf.open(PDF_PATH)
        doc.set_metadata(
            {
                "title": "Functional Genomics Blindspots, Multi-Cohort Transcriptomics, Indication-Stratified Pharmacovigilance, and G810R/V804M-Compatible PROTAC Architecture for Oncogenic RET",
                "author": "Jacob M. Bailey (ORCID: 0009-0000-6433-5772)",
                "subject": "Translational Pharmacology of Oncogenic RET (ENSG00000165731)",
                "keywords": "RET, selpercatinib, pralsetinib, vepafestinib, DepMap, GEO RNA-seq, FDA FAERS, PROTAC, G810R, V804M",
            }
        )
        n_pages = len(doc)
        tmp_out = PDF_PATH.with_suffix(".tmp.pdf")
        doc.save(tmp_out, deflate=True, garbage=3)
        doc.close()
        tmp_out.replace(PDF_PATH)
        print(f"Compiled {PDF_PATH.name} ({n_pages} pages, {PDF_PATH.stat().st_size:,} bytes)")
    except Exception as exc:
        print(f"PDF compiled (metadata update skipped: {exc})")


if __name__ == "__main__":
    main()
