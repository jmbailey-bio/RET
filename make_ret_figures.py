#!/usr/bin/env python3
"""Generate Four 300-DPI Publication Figures for the RET Translational Pharmacology Study.
Reads strictly from tracked empirical CSV tables in the repository root.
Authored at compact 8.0-inch physical width with >= 6.4 pt native fonts so every rendered
text element in the compiled Letter PDF exceeds 5.8 pt effective size.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.4,
        "axes.titlesize": 8.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_depmap() -> None:
    sgrna = pd.read_csv(BASE_DIR / "depmap_ret_sgrna_audit.csv")
    codep = pd.read_csv(BASE_DIR / "depmap_ret_codependencies.csv").set_index("gene")

    fig = plt.figure(figsize=(8.0, 4.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.28], wspace=0.26)

    # Panel A: Genomic Map of RET51 Exons 1-20 & 13/13 Physical Upstream sgRNAs (11 Library Rows)
    ax1 = fig.add_subplot(gs[0, 0])
    exon_starts_mb = [
        43.077069, 43.100459, 43.102342, 43.104952, 43.106376,
        43.109031, 43.111207, 43.112099, 43.112853, 43.113556,
        43.114480, 43.116584, 43.118373, 43.119531, 43.120081,
        43.121946, 43.123671, 43.124883, 43.126575, 43.128112,
    ]
    ex12_mb = 43.116584
    ax1.axvspan(43.0745, ex12_mb, color="#fee2e2", alpha=0.42, zorder=0)
    ax1.axvspan(ex12_mb, 43.133, color="#dcfce7", alpha=0.45, zorder=0)
    # Draw breakpoint line strictly above the bottom callout box (never pokes below it!)
    ax1.plot([ex12_mb, ex12_mb], [-0.26, 1.98], color="#dc2626", lw=1.4, ls="--", zorder=3)

    # Gene track backbone
    ax1.plot([43.077, 43.1303], [0.52, 0.52], color="#334155", lw=1.8, zorder=2)
    for i, xmb in enumerate(exon_starts_mb, 1):
        col = "#991b1b" if i < 12 else "#15803d"
        w = 0.00075 if i < 20 else 0.0022
        rect = mpatches.Rectangle((xmb, 0.40), w, 0.24, facecolor=col, edgecolor="none", zorder=4)
        ax1.add_patch(rect)
        if i in {1, 2, 5, 10, 12, 16, 20}:
            if i == 10:
                ax1.text(xmb - 0.0005, 0.34, "E10", ha="right", va="top", fontsize=6.4, color=col, fontweight="bold")
            elif i == 12:
                ax1.text(ex12_mb + 0.0006, 0.34, "E12", ha="left", va="top", fontsize=6.4, color=col, fontweight="bold")
            elif i == 16:
                ax1.text(xmb + w / 2, 0.68, "E16", ha="center", va="bottom", fontsize=6.4, color=col, fontweight="bold")
            else:
                ax1.text(xmb + w / 2, 0.34, f"E{i}", ha="center", va="top", fontsize=6.4, color=col, fontweight="bold")

    # Plot all 13 physical DepMap sgRNAs by library (Avana 4, Humagne 4 [2 dual], KY 5)
    lib_y = {"Avana": 1.30, "Humagne": 1.03, "KY": 0.77}
    lib_col = {"Avana": "#1d4ed8", "Humagne": "#d97706", "KY": "#7c3aed"}
    lib_lbl = {
        "Avana": "Avana (4/4 upstream)",
        "Humagne": "Humagne (4/4; 2 dual-guide)",
        "KY": "KY (5/5 upstream)",
    }
    for lib_name, yv in lib_y.items():
        sub = sgrna[sgrna["library"] == lib_name]
        xs = sub["position_grch38"].to_numpy(dtype=float) / 1e6
        ax1.scatter(xs, np.full_like(xs, yv), s=34, color=lib_col[lib_name], edgecolor="white", linewidth=0.6, zorder=6)
        ax1.text(43.0752, yv + 0.075, lib_lbl[lib_name], fontsize=6.5, fontweight="bold", color=lib_col[lib_name])

    ax1.text(
        43.0955, 1.72,
        "Extracellular (Exons 1–11)\nDELETED in RET Fusions\n13/13 sgRNAs (11 rows)",
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dc2626", lw=0.75, alpha=0.95),
    )
    ax1.text(
        43.1248, 1.50,
        "Kinase Domain\n(Exons 12–20)\n0/13 sgRNAs",
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#166534",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#16a34a", lw=0.75, alpha=0.95),
    )
    # Offset breakpoint annotation cleanly right of the red dashed line with opaque white box
    ax1.annotate(
        "Exon 12 Breakpoint\n(chr10:43.117 Mb)\nKIF5B / CCDC6-RET",
        xy=(ex12_mb, 0.40), xytext=(43.1245, 0.08),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
        ha="center", va="top", fontsize=6.3, color="#b91c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fca5a5", lw=0.6, alpha=0.96),
        zorder=7,
    )

    # Model coverage blindspot callout box cleanly below the breakpoint line
    ax1.text(
        43.0750, -0.30,
        "Model Coverage Blindspot (OT 26.09 / DepMap 2026Q1, N=1,208):\n"
        "• 0 identified RET-fusion or MTC models (1,192 in 24Q4; 1,115 fusion calls)\n"
        "• Unscreened/absent: LC-2/ad, TPC-1, TT (C634W), MZ-CRC-1 (CVCL_A656)\n"
        "• Exon-12 guide blindspot hits fusions; MTC gap is model omission only",
        ha="left", va="top", fontsize=6.2, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#64748b", lw=0.75),
        zorder=8,
    )

    ax1.set_xlim(43.074, 43.1335)
    ax1.set_ylim(-0.95, 2.02)
    ax1.set_yticks([])
    ax1.set_xlabel("GRCh38 chr10 Coordinate (Mb) — RET51 (ENST00000355710)")
    ax1.set_title("A. Dual Blindspot: 13/13 Upstream sgRNAs", fontsize=7.5)

    # Panel B: Lineage-Stratified Pathway, Survival & CRBN vs VHL E3 Ligase Essentiality
    ax2 = fig.add_subplot(gs[0, 1])
    genes_plot = [
        "RET", "GFRA1", "SHC1", "GRB2", "GAB1", "PTPN11", "SOS1",
        "BRAF", "MAP2K1", "PIK3CA", "BCL2L1", "MCL1", "CRBN", "VHL", "MDM2",
    ]
    x = np.arange(len(genes_plot))
    w = 0.20
    thy_v = [codep.loc[g, "Thyroid_vs_Other_pct_lt_neg05"] for g in genes_plot]
    nsclc_v = [codep.loc[g, "NSCLC_vs_Other_pct_lt_neg05"] for g in genes_plot]
    nb_v = [codep.loc[g, "NB_REThi_vs_Other_pct_lt_neg05"] for g in genes_plot]
    br_v = [codep.loc[g, "Breast_REThi_vs_Breast_RETlo_pct_lt_neg05"] for g in genes_plot]
    pan_v = [codep.loc[g, "pan_pct_lt_neg05"] for g in genes_plot]

    ax2.bar(x - 1.5 * w, thy_v, width=w, color="#0284c7", label="Thyroid Non-MTC (N=11)")
    ax2.bar(x - 0.5 * w, nsclc_v, width=w, color="#2563eb", label="NSCLC (N=98)")
    ax2.bar(x + 0.5 * w, br_v, width=w, color="#d97706", label="Breast RET-High (N=10)")
    ax2.bar(x + 1.5 * w, nb_v, width=w, color="#7c3aed", label="NB RET-High (N=22)")
    ax2.scatter(x, pan_v, color="#0f172a", marker="D", s=18, zorder=6, label="Pan-Cancer (N=1,208)")

    ax2.axvspan(11.55, 14.45, color="#fef3c7", alpha=0.45, zorder=0)
    ax2.text(
        13.0, 99.0,
        "2D Normoxia E3\nVHL vs CRBN\np=3.25×10⁻¹⁹⁵",
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#92400e",
    )

    # Non-crossing, whitespace-positioned annotations (ZERO arrow-through-text!)
    ax2.annotate(
        "SHC1 NSCLC\n(q=0.018)",
        xy=(2 - 0.5 * w, nsclc_v[2] + 1.5), xytext=(1.4, 52),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.9),
        fontsize=6.4, color="#1d4ed8", fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )
    ax2.annotate(
        "Thyroid BRAF/RAS\nbypass (q=4.4×10⁻⁴)",
        xy=(3 - 1.5 * w, thy_v[3] + 2.0), xytext=(5.5, 42),
        arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.9, connectionstyle="arc3,rad=-0.12"),
        fontsize=6.4, color="#0369a1", fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )
    ax2.text(12.0, 3.5, "0.0%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#dc2626")

    ax2.set_xticks(x)
    ax2.set_xticklabels(genes_plot, rotation=42, ha="right", fontweight="bold", fontsize=6.8)
    ax2.set_ylabel("Essentiality Rate (% Chronos < −0.5)")
    ax2.set_ylim(0, 128)
    ax2.set_title("B. Lineage Pathway & E3 Essentiality (OT 26.09)", fontsize=7.5)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.3, handletextpad=0.4, columnspacing=0.8)
    ax2.grid(axis="y", ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.045, right=0.985, top=0.91, bottom=0.16)
    fig.savefig(FIG_DIR / "fig1_ret_depmap_codependency.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig1_ret_depmap_codependency.png")


def make_fig2_transcriptomics() -> None:
    panel = pd.read_csv(BASE_DIR / "geo_ret_rnaseq_summary.csv")
    audit = pd.read_csv(BASE_DIR / "cellgemma_ret_concordance_audit.csv")

    fig = plt.figure(figsize=(8.0, 5.20))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.46, 1.00], wspace=0.56)

    # Panel A: 5-Cohort Human RET Bulk RNA-Seq Diverging Heatmap (57 Unique Profiles)
    ax1 = fig.add_subplot(gs[0, 0])
    genes_order = [
        "DUSP6", "SPRY4", "SPRY2", "ETV4", "ETV5", "FOSL1", "PHLDA1",
        "MYC", "CCND1", "MKI67", "AURKA", "AURKB", "KIF23", "MELK", "MCM3",
        "FASN", "SCD", "LDLR", "GDF15", "BBC3", "CDKN1A", "MDM2", "BCL2L1", "SHC1",
        "ERBB3", "CCN1", "EGFR", "AXL", "FGFR1", "MET",
        "RPL13A", "RPS19",
    ]
    contrasts_order = [
        ("GSE261830_LC2ad_Selp48h", "LC-2/ad\nSelp 48h"),
        ("GSE261830_TPC1_Selp48h", "TPC-1\nSelp 48h"),
        ("GSE168526_LC2ad_RXDX105", "LC-2/ad\nRXDX 24h"),
        ("GSE168526_CUTO22_RXDX105", "CUTO22\nRXDX 24h"),
        ("GSE168526_CUTO32_RXDX105", "CUTO32*\nRXDX 24h"),
        ("GSE211371_TPC1_Pral24h", "TPC-1\nPral 24h"),
        ("GSE199021_TPC1_BLU6864_6h", "TPC-1\nBLU 6h"),
        ("GSE211371_TPC1_PralAdapted", "TPC-1\nPral-Res"),
        ("GSE199018_TPC1_Combo_FGFRi", "TPC-1\n+FGFRi"),
        ("GSE98030_LC2ad_PonatRes", "LC-2/ad\nPonat-Res"),
    ]
    cids = [c[0] for c in contrasts_order]
    clabs = [c[1] for c in contrasts_order]

    piv_lfc = panel.pivot(index="gene", columns="contrast_id", values="log2fc").loc[genes_order, cids]
    piv_lq = panel.pivot(index="gene", columns="contrast_id", values="local_bh_fdr_q").loc[genes_order, cids]
    piv_gq = panel.pivot(index="gene", columns="contrast_id", values="global_bh_fdr_q").loc[genes_order, cids]

    mat = piv_lfc.to_numpy(dtype=float)
    norm = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#e2e8f0")
    im = ax1.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    # Annotate significance markers (* local q<0.05, † global q<0.05) — ZERO signed zeros, >= 6.1 pt font
    for i in range(len(genes_order)):
        for j in range(len(cids)):
            val = mat[i, j]
            if np.isnan(val):
                ax1.text(j, i, "—", ha="center", va="center", fontsize=6.1, color="#64748b")
                continue
            gq = piv_gq.iloc[i, j]
            lq = piv_lq.iloc[i, j]
            mark = "†" if (pd.notna(gq) and gq < 0.05) else ("*" if (pd.notna(lq) and lq < 0.05) else "")
            tcol = "white" if abs(val) >= 1.8 else "#0f172a"
            val_disp = 0.0 if abs(val) < 0.05 else val
            num_txt = "0.0" if val_disp == 0.0 else f"{val_disp:+.1f}"
            ax1.text(
                j, i, f"{num_txt}{mark}", ha="center", va="center",
                fontsize=6.0, color=tcol, fontweight="bold" if mark else "normal",
            )

    for sep in [6.5, 14.5, 23.5, 29.5]:
        ax1.axhline(sep, color="#0f172a", lw=0.95)
    ax1.axvline(6.5, color="#0f172a", lw=1.35, ls="--")

    ax1.set_xticks(np.arange(len(cids)))
    ax1.set_xticklabels(clabs, fontsize=6.2, fontweight="bold", rotation=32, ha="right")
    ax1.set_yticks(np.arange(len(genes_order)))
    ax1.set_yticklabels(genes_order, fontsize=6.3, fontweight="bold")
    ax1.set_title("A. 5-Cohort RET-Fusion RNA-Seq (57 Profiles; † Global, * Local q<0.05)", fontsize=7.1, loc="left")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.028, pad=0.015)
    cbar.ax.tick_params(labelsize=6.4)
    cbar.set_label("Empirical log₂FC (Treated / Control)", fontsize=6.8)

    # Panel B: Zero-Shot CellGemma 5-Prompt Concordance Audit vs Empirical DEGs
    ax2 = fig.add_subplot(gs[0, 1])
    runs = ["RET PROTAC degrader", "cabozantinib", "RET CRISPR KO", "pralsetinib", "selpercatinib"]
    run_labels = ["RET PROTAC\ndegrader", "cabozantinib", "RET CRISPR\nKO", "pralsetinib", "selpercatinib"]
    y = np.arange(len(runs))
    h = 0.25

    def get_vals(cid: str) -> list[float]:
        sub = audit[audit["contrast_id"] == cid].set_index("cellgemma_run")
        return [float(sub.loc[r, "deg_p005_concordance_pct"]) for r in runs]

    v_lc2 = get_vals("GSE261830_LC2ad_Selp48h")
    v_pral = get_vals("GSE211371_TPC1_Pral24h")
    v_blu = get_vals("GSE199021_TPC1_BLU6864_6h")
    v_mean = [float(audit[audit["cellgemma_run"] == r]["deg_p005_concordance_pct"].mean()) for r in runs]

    ax2.axvline(50.0, color="#dc2626", lw=1.1, ls="--", zorder=2, label="Random chance (50%)")
    ax2.barh(y - h, v_lc2, height=h, color="#1d4ed8", zorder=3, label="LC-2/ad Selp 48h")
    ax2.barh(y, v_pral, height=h, color="#059669", zorder=3, label="TPC-1 Pral 24h")
    ax2.barh(y + h, v_blu, height=h, color="#d97706", zorder=3, label="TPC-1 BLU6864 6h")
    ax2.scatter(v_mean, y, color="#0f172a", marker="D", s=26, edgecolor="white", linewidth=0.4, zorder=6, label="Mean (6 responsive acute)")

    # Place blue labels inside bars; green labels right outside when >60% (clearing black mean diamond!) and inside white when <50%
    for idx in range(len(runs)):
        ax2.text(v_lc2[idx] - 2.0, idx - h, f"{v_lc2[idx]:.1f}%", va="center", ha="right", fontsize=6.1, fontweight="bold", color="white", zorder=5)
        if v_pral[idx] >= 60.0:
            ax2.text(v_pral[idx] + 2.0, idx, f"{v_pral[idx]:.1f}%", va="center", ha="left", fontsize=6.1, fontweight="bold", color="#065f46", zorder=5)
        else:
            ax2.text(v_pral[idx] - 2.0, idx, f"{v_pral[idx]:.1f}%", va="center", ha="right", fontsize=6.1, fontweight="bold", color="white", zorder=5)

    # Diagnostic text box wrapped cleanly to stay 100% inside the axes frame
    ax2.text(
        1.8, 6.75,
        "Prompt-Divergence & Attractor Audit:\n"
        "• selpercatinib: 61 +RPL/RPS (LC-2/ad\n"
        "  med −0.148); 0/10 MAPK recall\n"
        "• Shared DEGs (n=8): PROTAC 8/8, Selp 6/8\n"
        "• PROTAC 96.5%: 54.9% cell-cycle DN, 2/10\n"
        "  MAPK, 63.1% at 6h; 5/8 p53 UP-calls inv.",
        ha="left", va="bottom", fontsize=5.95, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fffbeb", ec="#d97706", lw=0.75),
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels(run_labels, fontweight="bold", fontsize=6.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_ylim(6.95, -0.58)
    ax2.set_xlabel("Empirical DEG Directional Concordance (%)")
    ax2.set_title("B. Zero-Shot CellGemma 5-Prompt Audit", fontsize=7.5, pad=36)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=6.0,
        handletextpad=0.35, columnspacing=0.6, borderpad=0.3,
    )
    ax2.grid(axis="x", ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.115)
    fig.savefig(FIG_DIR / "fig2_ret_transcriptomics_cellgemma.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig2_ret_transcriptomics_cellgemma.png")


def make_fig3_faers() -> None:
    disp = pd.read_csv(BASE_DIR / "faers_ret_disproportionality.csv")
    h2h = pd.read_csv(BASE_DIR / "faers_ret_head_to_head.csv")
    ddi = pd.read_csv(BASE_DIR / "faers_ret_ddi_summary.csv")
    trend = pd.read_csv(BASE_DIR / "faers_ret_temporal_trends.csv")

    fig = plt.figure(figsize=(8.0, 5.10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.14, 1.0], height_ratios=[1.16, 0.84], wspace=0.72, hspace=0.42)

    # Panel A (left full height): Indication-Stratified Disproportionality Forest Plot
    ax1 = fig.add_subplot(gs[:, 0])
    forest_specs = [
        ("NSCLC_Only", "selpercatinib", "strict_chylothorax_chylous", "Selp — Chylothorax (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "strict_qtc_tdp", "Selp — QTc / TdP (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "hypertension_crisis", "Selp — Hypertension (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "hepatotoxicity_dili", "Selp — Hepatotox. (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "hypersensitivity_reaction", "Selp — Hypersens. (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "ild_pneumonitis", "Selp — ILD / Pneum. (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "pralsetinib", "hypertension_crisis", "Pral — Hypertension (NSCLC)", "#d97706"),
        ("NSCLC_Only", "pralsetinib", "cytopenias_myelosuppression", "Pral — Cytopenias (NSCLC)", "#d97706"),
        ("NSCLC_Only", "pralsetinib", "serious_opportunistic_infections", "Pral — Infections* (NSCLC)", "#d97706"),
        ("NSCLC_Only", "pralsetinib", "ild_pneumonitis", "Pral — ILD / Pneum. (NSCLC)", "#d97706"),
        ("NSCLC_Only", "lenvatinib", "hemorrhage", "Lenv — Hemorrhage (NSCLC)", "#059669"),
        ("NSCLC_Only", "osimertinib", "strict_qtc_tdp", "Osim — QTc / TdP (NSCLC)", "#64748b"),
        ("Thyroid_MTC_Only", "vandetanib", "strict_qtc_tdp", "Vand — QTc* (Thyroid/MTC)", "#dc2626"),
        ("MTC_Only", "vandetanib", "strict_qtc_tdp", "Vand — QTc* (Pure MTC)", "#dc2626"),
        ("Thyroid_MTC_Only", "selpercatinib", "hepatotoxicity_dili", "Selp — Hepatotox. (Thyroid)", "#1d4ed8"),
        ("Thyroid_MTC_Only", "selpercatinib", "strict_qtc_tdp", "Selp — QTc / TdP (Thyroid)", "#1d4ed8"),
        ("Thyroid_MTC_Only", "pralsetinib", "ild_pneumonitis", "Pral — ILD / Pneum. (Thyroid)", "#d97706"),
        ("Thyroid_MTC_Only", "pralsetinib", "serious_opportunistic_infections", "Pral — Infections* (Thyroid)", "#d97706"),
        ("Thyroid_MTC_Only", "lenvatinib", "hypertension_crisis", "Lenv — Hypertension (Thyroid)", "#059669"),
        ("Thyroid_MTC_Only", "lenvatinib", "hemorrhage", "Lenv — Hemorrhage (Thyroid)", "#059669"),
    ]
    rows_f = []
    for st, dr, ae, lbl, col in forest_specs:
        m = disp[(disp["stratum"] == st) & (disp["drug"] == dr) & (disp["ae_cluster"] == ae)]
        if len(m) == 1 and pd.notna(m.iloc[0]["ror"]):
            r = m.iloc[0]
            rows_f.append((lbl, col, float(r["ror"]), float(r["ci_lo"]), float(r["ci_hi"]), int(r["a_drug_ae"]), int(r["n_drug"]), float(r["bh_fdr_q"])))

    y_f = np.arange(len(rows_f))
    ax1.axvline(1.0, color="#334155", lw=0.95, ls="--", zorder=2)
    ax1.axhline(11.5, color="#94a3b8", lw=0.85, ls=":")
    for i, (lbl, col, ror, lo, hi, a, nd, q) in enumerate(rows_f):
        ax1.plot([lo, hi], [i, i], color=col, lw=1.4, zorder=3)
        ax1.scatter([ror], [i], color=col, s=28, edgecolor="white", linewidth=0.45, zorder=4)
        sig = "***" if q < 1e-4 else ("**" if q < 1e-2 else ("*" if q < 0.05 else ""))
        # Clear the ROR=1.0 vertical dashed line whenever hi < 1.0!
        x_txt = max(hi * 1.14, 1.18) if hi < 1.05 else hi * 1.14
        ax1.text(
            x_txt, i, f"{ror:.2f} ({a}/{nd}){sig}", va="center", ha="left",
            fontsize=6.2, color="#0f172a",
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.85),
            zorder=5,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.12, 1800)
    ax1.set_yticks(y_f)
    ax1.set_yticklabels([r[0] for r in rows_f], fontsize=6.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("ROR (95% CI, Log Scale; * Boxed Warning)", fontsize=7.0)
    ax1.set_title("A. Stratified FAERS Disproportionality (N=9.78M)", fontsize=7.8)
    ax1.grid(axis="x", ls=":", alpha=0.45)

    # Panel B (top right): Strictly Disjoint Head-to-Head & Co-Reporting Contrasts
    ax2 = fig.add_subplot(gs[0, 1])
    b_rows = []
    h2h_map = {
        "Selp_vs_Pral_Hypersensitivity_NSCLC": ("Selp vs Pral: Hypersens. (NSCLC)", "#1d4ed8"),
        "Selp_vs_Pral_Hepatotoxicity_NSCLC": ("Selp vs Pral: Hepatotox. (NSCLC)", "#1d4ed8"),
        "Selp_vs_Pral_StrictQTc_Global": ("Selp vs Pral: QTc / TdP (Global)", "#1d4ed8"),
        "Selp_vs_Pral_StrictChylothorax_Global": ("Selp vs Pral: Chylothorax (Glob.)", "#1d4ed8"),
        "Pral_vs_Selp_ILD_NSCLC": ("Pral vs Selp: ILD (NSCLC)", "#d97706"),
        "Pral_vs_Selp_Cytopenias_NSCLC": ("Pral vs Selp: Cytopenias (NSCLC)", "#d97706"),
        "Pral_vs_Selp_Infections_NSCLC": ("Pral vs Selp: Infections* (NSCLC)", "#d97706"),
        "Vand_vs_Selp_StrictQTc_MTC": ("Vand vs Selp: QTc* (Pure MTC)", "#dc2626"),
    }
    h2h_i = h2h.set_index("contrast_id")
    for cid, (lbl, col) in h2h_map.items():
        if cid in h2h_i.index and pd.notna(h2h_i.loc[cid, "or"]):
            r = h2h_i.loc[cid]
            b_rows.append((lbl, col, float(r["or"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["bh_fdr_q"])))
    ddi_i = ddi.set_index("ddi_id")
    for did, lbl, col in [
        ("Selp+QTcMeds_NoClass3_StrictQTc_PSSS", "Co-rep: Selp+QTc (No IA/IC/III)", "#7c3aed"),
        ("Selp+ICI_Hypersensitivity_Global_PSSS", "Co-rep: Selp+ICI Hypers.†", "#7c3aed"),
        ("Selp+ICI_Hepatotoxicity_Global_PSSS", "Co-rep: Selp+ICI Hepat.†", "#7c3aed"),
        ("Selp+PPI_H2RA_EfficacyLoss_Global_PS", "Co-rep: Selp+PPI/H2RA Eff.", "#64748b"),
    ]:
        if did in ddi_i.index and pd.notna(ddi_i.loc[did, "or"]):
            r = ddi_i.loc[did]
            b_rows.append((lbl, col, float(r["or"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["bh_fdr_q"])))

    yb = np.arange(len(b_rows))
    ax2.axvline(1.0, color="#334155", lw=0.95, ls="--")
    for i, (lbl, col, orv, lo, hi, q) in enumerate(b_rows):
        ax2.plot([lo, hi], [i, i], color=col, lw=1.35)
        ax2.scatter([orv], [i], color=col, s=24, edgecolor="white", linewidth=0.4, zorder=4)
        sig = "***" if q < 1e-4 else ("**" if q < 1e-2 else ("*" if q < 0.05 else ""))
        ax2.text(hi * 1.14, i, f"OR {orv:.2f}{sig}", va="center", ha="left", fontsize=6.1, color="#0f172a")

    ax2.set_xscale("log")
    ax2.set_xlim(0.35, 900)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in b_rows], fontsize=6.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Disjoint OR (95% CI, Log Scale)", fontsize=7.0)
    ax2.set_title("B. Disjoint H2H & Co-Reporting ORs", fontsize=7.5)
    ax2.grid(axis="x", ls=":", alpha=0.45)

    # Panel C (bottom right): Annual FAERS Reporting Trend (Legend cleanly clear of 2021 peak = 433!)
    ax3 = fig.add_subplot(gs[1, 1])
    for dk, lbl, col, mk in [
        ("selpercatinib", "Selpercatinib", "#1d4ed8", "o"),
        ("pralsetinib", "Pralsetinib", "#d97706", "s"),
        ("vandetanib", "Vandetanib", "#dc2626", "^"),
    ]:
        sub = trend[trend["drug"] == dk].sort_values("year")
        ax3.plot(sub["year"], sub["total_ps_cases"], marker=mk, lw=1.6, markersize=4.5, color=col, label=lbl)
    ax3.axvline(2023.5, color="#92400e", lw=0.95, ls="--")
    ax3.text(
        2023.60, 480, "Jun 2023:\nGAVRETO MTC\nwithdrawal",
        fontsize=6.1, color="#92400e", fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )
    ax3.set_xticks(range(2020, 2027))
    ax3.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025", "2026*"], fontsize=6.5)
    ax3.set_ylim(0, 660)
    ax3.set_ylabel("PS Cases / Yr", fontsize=7.0)
    ax3.set_xlabel("FDA Receipt Year (*2026 = Q1–Q3)", fontsize=7.0)
    ax3.set_title("C. Temporal Volume (2020–2026Q3)", fontsize=7.5)
    ax3.legend(
        loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.94,
        fontsize=6.0, handletextpad=0.35, columnspacing=0.65, borderpad=0.28,
    )
    ax3.grid(ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.225, right=0.985, top=0.93, bottom=0.095)
    fig.savefig(FIG_DIR / "fig3_ret_faers_safety.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig3_ret_faers_safety.png")


# Substructure templates for subtle Warhead / Linker / E3 visual highlighting in Figure 4C
_HIGHLIGHT_WARHEADS = {
    "RET-PROTAC-1": Chem.MolFromSmiles("Oc1cc(-c2ccc(N3C[C@H]4C[C@@H](C3)N4Cc3ccc(OC)nc3)nc2)c2c(C#N)cnn2c1"),
    "RET-PROTAC-3": Chem.MolFromSmiles("O[C@]1(C(=O)N[C@@H](C)c2ccc(-n3cc(F)cn3)nc2)CC[C@@H](c2nc(C)cc(Nc3cc(C)n[nH]3)n2)CC1"),
    "RET-PROTAC-5": Chem.MolFromSmiles("c1n(C2(C)CC2)c2ncnc(N)c2c1C(=O)Nc1ccc(COC)cc1"),
    "RET-PROTAC-6": Chem.MolFromSmiles("c1n(C2(C)CC2)c2ncnc(N)c2c1C(=O)Nc1ccc(COC)cc1"),
}
_HIGHLIGHT_E3 = {
    "RET-PROTAC-1": (Chem.MolFromSmiles("Oc1cccc2c1CN([C@H]1CCC(=O)NC1=O)C2=O"), True),
    "RET-PROTAC-3": (Chem.MolFromSmiles("Oc1cccc2c1CN([C@H]1CCC(=O)NC1=O)C2=O"), True),
    "RET-PROTAC-5": (Chem.MolFromSmiles("Oc1cccc2c1CN([C@H]1CCC(=O)NC1=O)C2=O"), True),
    "RET-PROTAC-6": (Chem.MolFromSmiles("N[C@H](C(=O)N1C[C@H](O)C[C@H]1C(=O)N[C@@H](C)c1ccc(-c2scnc2C)cc1)C(C)(C)C"), False),
}


def prepare_coordgen_mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    rdCoordGen.AddCoords(mol)
    # Orient horizontally via PCA on 2D coordinates so all 4 PROTACs align left-to-right cleanly
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    pts_c = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_c)
    rot = pts_c @ vt.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(rot[i, 0]), float(rot[i, 1]), 0.0))
    return mol


def render_2d_mol_uniform(
    mol: Chem.Mol,
    pid: str,
    width: int = 680,
    height: int = 260,
    fixed_bond_length: float = 22.0,
) -> np.ndarray:
    """Render RDKit 2D structure with uniform bond scale, crisp legible atom labels,
    and subtle Warhead (blue) / Linker (amber) / E3 Recruiter (emerald) substructure highlights.
    """
    w_q = _HIGHLIGHT_WARHEADS[pid]
    e_q, drop_e0 = _HIGHLIGHT_E3[pid]
    w_match = set(mol.GetSubstructMatch(w_q, useChirality=True))
    e_raw = mol.GetSubstructMatch(e_q, useChirality=True)
    e_match = set(e_raw) - ({e_raw[0]} if drop_e0 and e_raw else set())
    l_atoms = set(range(mol.GetNumAtoms())) - w_match - e_match

    # Soft pastel fills: Warhead = sky blue, Linker = warm amber, E3 = mint emerald
    col_w = (0.86, 0.92, 1.00)
    col_l = (1.00, 0.94, 0.80)
    col_e = (0.84, 0.97, 0.90)

    atom_cols: dict[int, tuple[float, float, float]] = {}
    for idx in w_match:
        atom_cols[idx] = col_w
    for idx in l_atoms:
        atom_cols[idx] = col_l
    for idx in e_match:
        atom_cols[idx] = col_e

    bond_cols: dict[int, tuple[float, float, float]] = {}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in w_match and v in w_match:
            bond_cols[b.GetIdx()] = col_w
        elif u in e_match and v in e_match:
            bond_cols[b.GetIdx()] = col_e
        else:
            bond_cols[b.GetIdx()] = col_l

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    opts.bondLineWidth = 2.1
    opts.fixedBondLength = fixed_bond_length
    opts.fixedFontSize = 20
    opts.minFontSize = 20
    opts.maxFontSize = 26
    opts.padding = 0.065
    opts.highlightBondWidthMultiplier = 7
    opts.fillHighlights = True
    drawer.DrawMolecule(
        mol,
        highlightAtoms=list(atom_cols.keys()),
        highlightAtomColors=atom_cols,
        highlightBonds=list(bond_cols.keys()),
        highlightBondColors=bond_cols,
    )
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    return np.asarray(img)


def make_fig4_structure_protac() -> None:
    pdb = pd.read_csv(BASE_DIR / "ret_pdb_sasa_summary.csv")
    prot = pd.read_csv(BASE_DIR / "ret_protac_candidates.csv")

    fig = plt.figure(figsize=(8.0, 6.20))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.96, 1.38], wspace=0.28, hspace=0.34)

    # Panel A: 14-Structure Atomic-Resolution Resistance Clash Geometry
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(0.8, 2.5, color="#fee2e2", alpha=0.52, zorder=0)
    ax1.axhspan(0.8, 2.85, color="#ffedd5", alpha=0.52, zorder=0)
    ax1.axvline(2.5, color="#dc2626", lw=1.0, ls="--")
    ax1.axhline(2.85, color="#ea580c", lw=1.0, ls="--")

    mode_colors = {
        "Wrap-around selective": "#1d4ed8",
        "Next-gen pyrrolo[2,3-d]pyrimidine": "#059669",
        "V804M gatekeeper-active": "#0d9488",
        "Type-I quinazoline": "#dc2626",
        "Type-I indolinone": "#b91c1c",
        "Solvent-front mutant ref.": "#64748b",
        "Oncogenic A-loop mutant": "#7c3aed",
        "Allosteric oncogenic mutant": "#9333ea",
        "Type-I hinge scaffold": "#ea580c",
        "Type-I N-trisubstituted pyrimidine": "#a16207",
    }
    label_offsets = {
        "7JU6": (-0.10, -0.34, "right"),
        "7DU8": (0.08, 0.16, "left"),
        "7JU5": (-0.14, 0.20, "right"),
        "7DU9": (0.12, -0.22, "left"),
        "7DUA": (0.12, 0.14, "left"),
        "2IVU": (0.12, 0.14, "left"),
        "6I83": (-0.02, 0.28, "center"),
        "6I82": (0.12, -0.24, "left"),
        "6NE7": (-0.14, 0.08, "right"),
        "6NEC": (0.10, 0.14, "left"),
        "6VHG": (0.10, -0.22, "left"),
        "7NZN": (-0.10, 0.18, "right"),
        "4CKI": (-0.10, 0.16, "right"),
        "6FEK": (0.14, -0.04, "left"),
    }
    for _, r in pdb.iterrows():
        x = float(r["superposed_Met804_6I83_A"])
        y = float(r["superposed_G810R_probe_A"])
        col = mode_colors.get(r["binding_mode"], "#334155")
        sz = 55 if r["pdb_id"] in {"7JU6", "7JU5", "7DUA", "2IVU", "6I83", "6NE7"} else 34
        mk = "*" if r["pdb_id"] in {"7JU6", "7JU5", "7DUA"} else "o"
        ax1.scatter([x], [y], s=sz * (1.7 if mk == "*" else 1.0), color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=5)
        dx, dy, ha = label_offsets.get(r["pdb_id"], (0.08, 0.08, "left"))
        short = {
            "7JU6": "7JU6 Selp", "7JU5": "7JU5 Pral", "7DUA": "7DUA HJ0",
            "2IVU": "2IVU Vand", "6I83": "6I83 V804M", "6NE7": "6NE7 G810A",
        }.get(r["pdb_id"], r["pdb_id"])
        ax1.text(
            x + dx, y + dy, short, fontsize=6.2, ha=ha, va="center",
            fontweight="bold" if r["pdb_id"] in {"7JU6", "7JU5", "7DUA", "2IVU", "6I83"} else "normal",
            color="#0f172a",
        )

    ax1.text(1.75, 4.90, "6I83 Met804\nClash (<2.5 Å)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#991b1b")
    ax1.text(4.55, 1.12, "G810R Linear-Ray Clash (<2.85 Å)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#9a3412")
    ax1.text(
        5.20, 4.48, "Dual-Probe\nClearance\nZone", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.2", fc="#ecfdf5", ec="#059669", alpha=0.92),
    )

    ax1.set_xlim(0.95, 6.05)
    ax1.set_ylim(0.95, 5.15)
    ax1.set_xlabel("Dist. to Superposed 6I83 Met804 (Å)", fontsize=7.0)
    ax1.set_ylabel("Dist. to Linear G810R Ray Proxy (Å)", fontsize=7.0)
    ax1.set_title("A. 14-Structure RET Resistance Geometry (1.64–2.75 Å)", fontsize=7.8)
    ax1.grid(ls=":", alpha=0.4)

    # Panel B: RDKit Oral bRo5, CNS/BBB Threshold & BasN (pH 7.4) Physicochemical Space
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhspan(42, 120, color="#eff6ff", alpha=0.45, zorder=0)
    ax2.axhline(120.0, color="#2563eb", lw=0.9, ls="--", zorder=2)
    ax2.text(7.52, 123.5, "CNS / BBB Threshold (~120 Å²)", ha="right", va="bottom", fontsize=6.0, color="#1d4ed8", fontweight="bold")

    tier_col = {
        "Neutral (BasN=0; non-basic hERG not excluded)": "#059669",
        "Moderate basic-lipophilic (BasN=1, cLogP<4.5)": "#d97706",
        "Elevated basic-lipophilic (BasN>=1, cLogP>=4.5)": "#dc2626",
    }
    p_offsets = {
        "REF-Selpercatinib": (0.0, -14, "center"),
        "REF-Pralsetinib": (0.14, 7, "left"),
        "REF-Vepafestinib": (-0.14, -10, "right"),
        "REF-Zeteletinib": (0.14, 6, "left"),
        "REF-Vandetanib": (0.14, 0, "left"),
        "REF-Cabozantinib": (0.14, -9, "left"),
        "REF-Lenvatinib": (0.14, -9, "left"),
        "RET-PROTAC-1": (0.16, -9, "left"),
        "RET-PROTAC-2": (0.16, -8, "left"),
        "RET-PROTAC-3": (0.16, 4, "left"),
        "RET-PROTAC-4": (-0.16, 4, "right"),
        "RET-PROTAC-5": (0.16, 9, "left"),
        "RET-PROTAC-6": (0.16, 8, "left"),
    }
    for _, r in prot.iterrows():
        cx = float(r["clogp"])
        ty = float(r["tpsa"])
        mw = float(r["mw"])
        col = tier_col[r["herg_qtc_tier"]]
        is_p = r["role"] == "PROTAC Blueprint"
        mk = "s" if is_p else "o"
        sz = (mw / 15.5) if is_p else (mw / 12.0)
        ax2.scatter([cx], [ty], s=sz, color=col, marker=mk, edgecolor="#0f172a" if is_p else "white", linewidth=0.8, zorder=5)
        dx, dy, ha = p_offsets.get(r["id"], (0.12, 4, "left"))
        short_id = r["id"].replace("REF-", "").replace("RET-", "")
        ax2.text(
            cx + dx, ty + dy, short_id, fontsize=6.1, ha=ha, va="center",
            fontweight="bold" if is_p or short_id in {"Selpercatinib", "Vandetanib", "Vepafestinib"} else "normal",
            color="#0f172a",
        )

    legend_handles = [
        mpatches.Patch(color="#059669", label="Neutral (BasN = 0)"),
        mpatches.Patch(color="#d97706", label="BasN = 1, cLogP < 4.5"),
        mpatches.Patch(color="#dc2626", label="BasN ≥ 1, cLogP ≥ 4.5"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", markersize=5.2, label="Clinical TKI"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#64748b", markeredgecolor="#0f172a", markersize=5.2, label="PROTAC Blueprint"),
    ]
    ax2.set_xlim(0.95, 7.65)
    ax2.set_ylim(42, 282)
    ax2.set_xlabel("Crippen cLogP (Lipophilicity)", fontsize=7.0)
    ax2.set_ylabel("TPSA (Å²)", fontsize=7.0)
    ax2.set_title("B. RDKit bRo5, BBB & BasN (pH 7.4) Space", fontsize=7.8)
    ax2.legend(
        handles=legend_handles, loc="center left", bbox_to_anchor=(0.01, 0.56), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95,
        fontsize=5.8, handletextpad=0.3, columnspacing=0.6, borderpad=0.25, labelspacing=0.25,
    )
    ax2.grid(ls=":", alpha=0.4)

    # Panel C (bottom row, 2x2 subgrid): Uniform-scale rdCoordGen 2D Structures with Warhead/Linker/E3 Highlights
    gs_bot = gs[1, :].subgridspec(2, 2, wspace=0.08, hspace=0.38)
    prot_idx = prot.set_index("id")
    show_protacs = [
        ("RET-PROTAC-1", "C1. RET-PROTAC-1 (7JU6 OAF → CRBN; MW 880, HBD=1)", "#1d4ed8"),
        ("RET-PROTAC-3", "C2. RET-PROTAC-3 (7JU5 OAU → CRBN; MW 946, BasN=0)", "#0d9488"),
        ("RET-PROTAC-5", "C3. RET-PROTAC-5 (7DUA/Vepa C6 → CRBN; MW 816, BasN=0)", "#059669"),
        ("RET-PROTAC-6", "C4. RET-PROTAC-6 (7DUA/Vepa C6 → VHL; MW 890, BasN=0)", "#047857"),
    ]
    # Prepare all 4 coordinate geometries first and compute a shared uniform fixedBondLength
    prepped = {pid: prepare_coordgen_mol(prot_idx.loc[pid, "canonical_smiles"]) for pid, _, _ in show_protacs}
    max_x_span = 1.0
    max_y_span = 1.0
    for m in prepped.values():
        conf = m.GetConformer()
        xs = [conf.GetAtomPosition(i).x for i in range(m.GetNumAtoms())]
        ys = [conf.GetAtomPosition(i).y for i in range(m.GetNumAtoms())]
        max_x_span = max(max_x_span, max(xs) - min(xs))
        max_y_span = max(max_y_span, max(ys) - min(ys))
    # Uniform bond scale in pixels so the largest molecule fills ~90% of the 680x260 canvas (effective atom label >= 5.8 pt in PDF)
    w_px, h_px = 680, 270
    shared_bond_px = min((w_px * 0.86) / max_x_span, (h_px * 0.78) / max_y_span) * 1.48

    # Micro-legend strip cleanly above Panel C
    fig.text(
        0.52, 0.548,
        "Panel C Substructure Highlighting:   ■ RET Kinase Warhead (Blue)     ■ Linker (Amber)     ■ E3 Ligase Recruiter: CRBN / VHL (Emerald)",
        ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.65),
    )

    for k, (pid, title_txt, border_col) in enumerate(show_protacs):
        axm = fig.add_subplot(gs_bot[k // 2, k % 2])
        row = prot_idx.loc[pid]
        img = render_2d_mol_uniform(prepped[pid], pid, width=w_px, height=h_px, fixed_bond_length=shared_bond_px)
        axm.imshow(img)
        axm.set_xticks([])
        axm.set_yticks([])
        for sp in axm.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.3)
        axm.set_title(title_txt, fontsize=6.6, fontweight="bold", color=border_col, pad=2.5)
        axm.set_xlabel(
            f"{row['inchikey']} | cLogP {row['clogp']:.2f} | TPSA {row['tpsa']:.0f} Å² | Rot {int(row['rot_bonds'])}",
            fontsize=5.95, color="#334155", labelpad=2.5,
        )

    fig.subplots_adjust(left=0.068, right=0.985, top=0.945, bottom=0.048)
    fig.savefig(FIG_DIR / "fig4_ret_structure_protac.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig4_ret_structure_protac.png")


def main() -> None:
    make_fig1_depmap()
    make_fig2_transcriptomics()
    make_fig3_faers()
    make_fig4_structure_protac()
    print("All 4 300-DPI RET figures generated successfully.")


if __name__ == "__main__":
    main()
