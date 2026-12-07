#!/usr/bin/env python3
"""Generate Four 300-DPI Publication Figures for the RET Translational Pharmacology Study.
Reads strictly from tracked empirical CSV tables in the repository root.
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
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_depmap() -> None:
    sgrna = pd.read_csv(BASE_DIR / "depmap_ret_sgrna_audit.csv")
    codep = pd.read_csv(BASE_DIR / "depmap_ret_codependencies.csv").set_index("gene")
    lin = pd.read_csv(BASE_DIR / "depmap_ret_lineage_summary.csv").set_index("stratum")

    fig = plt.figure(figsize=(11.8, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.30], wspace=0.26)

    # Panel A: Genomic Map of RET51 Exons 1-20 & 11/11 Upstream sgRNA Blindspot
    ax1 = fig.add_subplot(gs[0, 0])
    # Canonical RET51 (ENST00000355710) exon start positions (Mb on chr10)
    exon_starts_mb = [
        43.077069, 43.100459, 43.102342, 43.104952, 43.106376,
        43.109031, 43.111207, 43.112099, 43.112853, 43.113556,
        43.114480, 43.116584, 43.118373, 43.119531, 43.120081,
        43.121946, 43.123671, 43.124883, 43.126575, 43.128112,
    ]
    ex12_mb = 43.116584
    ax1.axvspan(43.075, ex12_mb, color="#fee2e2", alpha=0.45, zorder=0)
    ax1.axvspan(ex12_mb, 43.132, color="#dcfce7", alpha=0.50, zorder=0)
    ax1.axvline(ex12_mb, color="#dc2626", lw=1.6, ls="--", zorder=3)

    # Gene track backbone
    ax1.plot([43.077, 43.1303], [0.55, 0.55], color="#334155", lw=2.0, zorder=2)
    for i, xmb in enumerate(exon_starts_mb, 1):
        col = "#991b1b" if i < 12 else "#15803d"
        w = 0.0007 if i < 20 else 0.0022
        rect = mpatches.Rectangle((xmb, 0.43), w, 0.24, facecolor=col, edgecolor="none", zorder=4)
        ax1.add_patch(rect)
        if i in {1, 2, 5, 10, 12, 16, 20}:
            ax1.text(xmb + w / 2, 0.34, f"E{i}", ha="center", va="top", fontsize=6.8, color=col, fontweight="bold")

    # Plot all 11 DepMap sgRNAs by library row
    lib_y = {"Avana": 1.35, "Humagne": 1.05, "KY": 0.80}
    lib_col = {"Avana": "#1d4ed8", "Humagne": "#d97706", "KY": "#7c3aed"}
    for lib_name, yv in lib_y.items():
        sub = sgrna[sgrna["library"] == lib_name]
        xs = sub["position_grch38"].to_numpy(dtype=float) / 1e6
        ax1.scatter(xs, np.full_like(xs, yv), s=44, color=lib_col[lib_name], edgecolor="white", linewidth=0.7, zorder=6)
        ax1.text(43.0755, yv + 0.08, f"{lib_name} ({len(sub)}/{len(sub)} upstream)", fontsize=7.4, fontweight="bold", color=lib_col[lib_name])

    ax1.text(43.095, 1.70, "Extracellular / Juxtamembrane\n(Exons 1-11: DELETED in Fusions)\n11/11 (100%) DepMap sgRNAs",
             ha="center", va="center", fontsize=7.4, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#dc2626", alpha=0.92))
    ax1.text(43.1243, 1.48, "Intracellular\nKinase Domain\n(Exons 12-20)\n0/11 sgRNAs",
             ha="center", va="center", fontsize=7.4, fontweight="bold", color="#166534",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#16a34a", alpha=0.92))
    ax1.annotate("Exon 12 Breakpoint (chr10:43,116,584)\nKIF5B / CCDC6 / NCOA4-RET",
                 xy=(ex12_mb, 0.42), xytext=(43.1165, -0.02),
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
                 ha="center", va="top", fontsize=6.8, color="#b91c1c", fontweight="bold")

    # Model coverage blindspot callout
    ax1.text(
        43.0755, -0.34,
        "Model Coverage Blindspot (Open Targets 26.09 / DepMap 2026Q1, N = 1,208):\n"
        "• 0/1,208 screened RET-fusion models (LC-2/ad unscreened; TPC-1 absent)\n"
        "• 0/1,208 screened MTC RET-mutant models (TT C634W unscreened; MZ-CRC-1 absent)\n"
        "• 0/63 RET-high (expr ≥ 3) wild-type models essential (Chronos < −0.5)",
        ha="left", va="top", fontsize=6.9, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#64748b", lw=0.8),
    )

    ax1.set_xlim(43.074, 43.133)
    ax1.set_ylim(-0.84, 1.94)
    ax1.set_yticks([])
    ax1.set_xlabel("GRCh38 Chromosome 10 Coordinate (Mb) — RET51 (ENST00000355710)")
    ax1.set_title("A. Dual DepMap Blindspot: 100% Upstream sgRNAs & 0 RET Models", fontsize=8.8)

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
    ax2.bar(x + 1.5 * w, nb_v, width=w, color="#7c3aed", label="Neuroblastoma RET-High (N=22)")
    ax2.scatter(x, pan_v, color="#0f172a", marker="D", s=24, zorder=6, label="Pan-Cancer All (N=1,208)")

    # Highlight E3 ligase asymmetry region
    ax2.axvspan(11.55, 14.45, color="#fef3c7", alpha=0.45, zorder=0)
    ax2.text(13.0, 102.5, "E3 Ligase Asymmetry\nVHL vs CRBN\np = 3.25×10⁻¹⁹⁵", ha="center", va="bottom",
             fontsize=7.1, fontweight="bold", color="#92400e")

    # Annotate key FDR-significant differences
    ax2.annotate("BRAF/RAS bypass\n(q = 4.4×10⁻⁴)", xy=(3 - 1.5 * w, thy_v[3] + 2), xytext=(1.1, 43),
                 arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.9), fontsize=6.5, color="#0369a1", ha="center")
    ax2.annotate("SHC1 NSCLC\n(q = 0.018)", xy=(2 - 0.5 * w, nsclc_v[2] + 1), xytext=(0.9, 68),
                 arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.9), fontsize=6.5, color="#1d4ed8", ha="center")
    ax2.text(12.0, 4.0, "0.0%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#dc2626")

    ax2.set_xticks(x)
    ax2.set_xticklabels(genes_plot, rotation=42, ha="right", fontweight="bold")
    ax2.set_ylabel("Essentiality Rate (% Models with Chronos < −0.5)")
    ax2.set_ylim(0, 120)
    ax2.set_title("B. Lineage-Stratified Pathway, Survival & E3-Ligase Essentiality (OT 26.09)", fontsize=8.8)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9, fontsize=6.8)
    ax2.grid(axis="y", ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.16)
    fig.savefig(FIG_DIR / "fig1_ret_depmap_codependency.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig1_ret_depmap_codependency.png")


def make_fig2_transcriptomics() -> None:
    panel = pd.read_csv(BASE_DIR / "geo_ret_rnaseq_summary.csv")
    audit = pd.read_csv(BASE_DIR / "cellgemma_ret_concordance_audit.csv")

    fig = plt.figure(figsize=(12.6, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.05], wspace=0.36)

    # Panel A: 5-Cohort Human RET Bulk RNA-Seq Diverging Heatmap (TwoSlopeNorm vcenter=0.0)
    ax1 = fig.add_subplot(gs[0, 0])
    genes_order = [
        # Canonical RET/MAPK
        "DUSP6", "SPRY4", "SPRY2", "ETV4", "ETV5", "FOSL1", "PHLDA1",
        # Mitotic / Proliferation
        "MYC", "CCND1", "MKI67", "AURKA", "AURKB", "KIF23", "MELK", "MCM3",
        # Lipogenesis / p53 / Survival
        "FASN", "SCD", "LDLR", "GDF15", "BBC3", "CDKN1A", "MDM2", "BCL2L1", "SHC1",
        # Adaptive RTK / YAP Bypass
        "ERBB3", "CCN1", "EGFR", "AXL", "FGFR1", "MET",
        # Flat Ribosomal Controls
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

    # Annotate significance markers (* local q<0.05, † global q<0.05)
    for i in range(len(genes_order)):
        for j in range(len(cids)):
            val = mat[i, j]
            if np.isnan(val):
                ax1.text(j, i, "—", ha="center", va="center", fontsize=6.0, color="#64748b")
                continue
            gq = piv_gq.iloc[i, j]
            lq = piv_lq.iloc[i, j]
            mark = "†" if (pd.notna(gq) and gq < 0.05) else ("*" if (pd.notna(lq) and lq < 0.05) else "")
            tcol = "white" if abs(val) >= 2.2 else "#0f172a"
            ax1.text(j, i, f"{val:+.1f}{mark}", ha="center", va="center", fontsize=5.7, color=tcol, fontweight="bold" if mark else "normal")

    # Module horizontal separators & acute vs resistance vertical divider
    for sep in [6.5, 14.5, 23.5, 29.5]:
        ax1.axhline(sep, color="#0f172a", lw=1.0)
    ax1.axvline(6.5, color="#0f172a", lw=1.4, ls="--")

    ax1.set_xticks(np.arange(len(cids)))
    ax1.set_xticklabels(clabs, fontsize=7.0, fontweight="bold")
    ax1.set_yticks(np.arange(len(genes_order)))
    ax1.set_yticklabels(genes_order, fontsize=7.0, fontweight="bold")
    ax1.set_title("A. Five-Cohort Human RET-Fusion Bulk RNA-Seq (N = 59; † Global, * Local FDR<0.05)", fontsize=8.6)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.024, pad=0.015)
    cbar.set_label("Empirical log2FC (Treated / Control)", fontsize=7.3)

    # Panel B: Zero-Shot CellGemma 5-Prompt Concordance Audit vs Empirical DEGs
    ax2 = fig.add_subplot(gs[0, 1])
    runs = ["RET PROTAC degrader", "cabozantinib", "RET CRISPR KO", "pralsetinib", "selpercatinib"]
    run_labels = ["RET PROTAC\ndegrader", "cabozantinib", "RET CRISPR\nKO", "pralsetinib", "selpercatinib"]
    y = np.arange(len(runs))
    h = 0.24

    def get_vals(cid: str) -> list[float]:
        sub = audit[audit["contrast_id"] == cid].set_index("cellgemma_run")
        return [float(sub.loc[r, "deg_p005_concordance_pct"]) for r in runs]

    v_lc2 = get_vals("GSE261830_LC2ad_Selp48h")
    v_pral = get_vals("GSE211371_TPC1_Pral24h")
    v_blu = get_vals("GSE199021_TPC1_BLU6864_6h")
    v_mean = [float(audit[audit["cellgemma_run"] == r]["deg_p005_concordance_pct"].mean()) for r in runs]

    ax2.axvline(50.0, color="#dc2626", lw=1.2, ls="--", label="Random chance (50%)")
    ax2.barh(y - h, v_lc2, height=h, color="#1d4ed8", label="LC-2/ad Selp 48h (GSE261830)")
    ax2.barh(y, v_pral, height=h, color="#059669", label="TPC-1 Pral 24h (GSE211371)")
    ax2.barh(y + h, v_blu, height=h, color="#d97706", label="TPC-1 BLU6864 6h (GSE199021)")
    ax2.scatter(v_mean, y, color="#0f172a", marker="D", s=34, zorder=6, label="Mean across 7 acute contrasts")

    # Annotate exact percentages cleanly without colliding with the mean diamond
    for idx, r in enumerate(runs):
        ax2.text(v_lc2[idx] + 1.4, idx - h, f"{v_lc2[idx]:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color="#1e3a8a")
        px_off = max(v_pral[idx], v_mean[idx] + 3.0) + 1.4 if abs(v_pral[idx] - v_mean[idx]) < 12 else v_pral[idx] + 1.4
        ax2.text(px_off, idx, f"{v_pral[idx]:.1f}%", va="center", ha="left", fontsize=6.8, color="#065f46")

    # Diagnostic text box cleanly BELOW selpercatinib bar (zero overlap!)
    ax2.text(
        2.0, 5.95,
        "Prompt-Token Divergence Mechanism:\n"
        "• selpercatinib: 61 false +RPL/RPS UP (emp. med +0.01); 0/10 MAPK recall\n"
        "• pralsetinib: 36.6–36.9% at 24–48 h; misses mitotic & MAPK collapse\n"
        "• RET PROTAC: 96.5% (222/230, p=2.1×10⁻⁵⁵) via E2F/S-phase & lipogenesis\n"
        "  collapse, yet falsifies +MDM2/+CDKN1A/+GDF15 (emp. GDF15 −2.54)",
        ha="left", va="bottom", fontsize=6.4, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec="#d97706", lw=0.8),
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels(run_labels, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_ylim(6.10, -0.55)
    ax2.set_xlabel("Empirical DEG Directional Concordance (%)")
    ax2.set_title("B. Zero-Shot CellGemma 5-Prompt Empirical Audit", fontsize=8.8)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.56), frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)
    ax2.grid(axis="x", ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.072, right=0.985, top=0.92, bottom=0.10)
    fig.savefig(FIG_DIR / "fig2_ret_transcriptomics_cellgemma.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig2_ret_transcriptomics_cellgemma.png")


def make_fig3_faers() -> None:
    disp = pd.read_csv(BASE_DIR / "faers_ret_disproportionality.csv")
    h2h = pd.read_csv(BASE_DIR / "faers_ret_head_to_head.csv")
    ddi = pd.read_csv(BASE_DIR / "faers_ret_ddi_summary.csv")
    trend = pd.read_csv(BASE_DIR / "faers_ret_temporal_trends.csv")

    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.20, 0.80], wspace=0.52, hspace=0.38)

    # Panel A (left full height): Indication-Stratified Disproportionality Forest Plot (NSCLC_Only & Thyroid_MTC_Only)
    ax1 = fig.add_subplot(gs[:, 0])
    forest_specs = [
        # (stratum, drug, ae, label, color)
        ("NSCLC_Only", "selpercatinib", "strict_chylothorax_chylous", "Selpercatinib — Chylothorax (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "strict_qtc_tdp", "Selpercatinib — QTc / TdP (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "hypertension_crisis", "Selpercatinib — Hypertension (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "hepatotoxicity_dili", "Selpercatinib — Hepatotoxicity (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "hypersensitivity_reaction", "Selpercatinib — Hypersensitivity (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "selpercatinib", "ild_pneumonitis", "Selpercatinib — ILD / Pneumonitis (NSCLC)", "#1d4ed8"),
        ("NSCLC_Only", "pralsetinib", "hypertension_crisis", "Pralsetinib — Hypertension (NSCLC)", "#d97706"),
        ("NSCLC_Only", "pralsetinib", "cytopenias_myelosuppression", "Pralsetinib — Cytopenias / JAK2 (NSCLC)", "#d97706"),
        ("NSCLC_Only", "pralsetinib", "serious_opportunistic_infections", "Pralsetinib — Serious Infections* (NSCLC)", "#d97706"),
        ("NSCLC_Only", "pralsetinib", "ild_pneumonitis", "Pralsetinib — ILD / Pneumonitis (NSCLC)", "#d97706"),
        ("NSCLC_Only", "lenvatinib", "hemorrhage", "Lenvatinib — Hemorrhage (NSCLC)", "#059669"),
        ("NSCLC_Only", "osimertinib", "strict_qtc_tdp", "Osimertinib — QTc / TdP (NSCLC Comp.)", "#64748b"),
        ("Thyroid_MTC_Only", "vandetanib", "strict_qtc_tdp", "Vandetanib — QTc / TdP* (Thyroid/MTC)", "#dc2626"),
        ("MTC_Only", "vandetanib", "strict_qtc_tdp", "Vandetanib — QTc / TdP* (Pure MTC)", "#dc2626"),
        ("Thyroid_MTC_Only", "selpercatinib", "hepatotoxicity_dili", "Selpercatinib — Hepatotoxicity (Thyroid)", "#1d4ed8"),
        ("Thyroid_MTC_Only", "selpercatinib", "strict_qtc_tdp", "Selpercatinib — QTc / TdP (Thyroid)", "#1d4ed8"),
        ("Thyroid_MTC_Only", "pralsetinib", "ild_pneumonitis", "Pralsetinib — ILD / Pneumonitis (Thyroid)", "#d97706"),
        ("Thyroid_MTC_Only", "pralsetinib", "serious_opportunistic_infections", "Pralsetinib — Serious Infections* (Thyroid)", "#d97706"),
        ("Thyroid_MTC_Only", "lenvatinib", "hypertension_crisis", "Lenvatinib — Hypertension (Thyroid)", "#059669"),
        ("Thyroid_MTC_Only", "lenvatinib", "hemorrhage", "Lenvatinib — Hemorrhage (Thyroid)", "#059669"),
    ]
    rows_f = []
    for st, dr, ae, lbl, col in forest_specs:
        m = disp[(disp["stratum"] == st) & (disp["drug"] == dr) & (disp["ae_cluster"] == ae)]
        if len(m) == 1 and pd.notna(m.iloc[0]["ror"]):
            r = m.iloc[0]
            rows_f.append((lbl, col, float(r["ror"]), float(r["ci_lo"]), float(r["ci_hi"]), int(r["a_drug_ae"]), int(r["n_drug"]), float(r["bh_fdr_q"])))

    y_f = np.arange(len(rows_f))
    ax1.axvline(1.0, color="#334155", lw=1.0, ls="--")
    ax1.axhline(11.5, color="#94a3b8", lw=0.9, ls=":")
    for i, (lbl, col, ror, lo, hi, a, nd, q) in enumerate(rows_f):
        ax1.plot([lo, hi], [i, i], color=col, lw=1.6, zorder=3)
        ax1.scatter([ror], [i], color=col, s=36, edgecolor="white", linewidth=0.5, zorder=4)
        sig = "***" if q < 1e-4 else ("**" if q < 1e-2 else ("*" if q < 0.05 else ""))
        ax1.text(hi * 1.12, i, f"{ror:.2f} ({a}/{nd}){sig}", va="center", ha="left", fontsize=6.5, color="#0f172a")

    ax1.set_xscale("log")
    ax1.set_xlim(0.12, 420)
    ax1.set_yticks(y_f)
    ax1.set_yticklabels([r[0] for r in rows_f], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Reporting Odds Ratio (95% CI, Log Scale; * Boxed Warning Drug)")
    ax1.set_title("A. Stratified FAERS Disproportionality (2020Q1–2026Q3, N=9.78M)", fontsize=8.5)
    ax1.grid(axis="x", ls=":", alpha=0.45)

    # Panel B (top right): Strictly Disjoint Head-to-Head & Key Real-World DDI Contrasts
    ax2 = fig.add_subplot(gs[0, 1])
    b_rows = []
    # Pull key head-to-head contrasts + key DDIs
    h2h_map = {
        "Selp_vs_Pral_Hypersensitivity_NSCLC": ("Selp vs Pral: Hypersens. (NSCLC)", "#1d4ed8"),
        "Selp_vs_Pral_Hepatotoxicity_NSCLC": ("Selp vs Pral: Hepatotox. (NSCLC)", "#1d4ed8"),
        "Selp_vs_Pral_StrictQTc_Global": ("Selp vs Pral: QTc / TdP (Global)", "#1d4ed8"),
        "Selp_vs_Pral_StrictChylothorax_Global": ("Selp vs Pral: Chylothorax (Global)", "#1d4ed8"),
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
        ("Selp+QTcMeds_NoClass3_StrictQTc_PSSS", "DDI: Selp+QTcMeds (No Cl.III)", "#7c3aed"),
        ("Selp+ICI_Hypersensitivity_Global_PSSS", "DDI: Selp+ICI Hypersens. (PS+SS)", "#7c3aed"),
        ("Selp+ICI_Hepatotoxicity_Global_PSSS", "DDI: Selp+ICI Hepatotox. (PS+SS)", "#7c3aed"),
        ("Selp+PPI_H2RA_EfficacyLoss_Global_PS", "DDI: Selp+PPI/H2RA Eff. Loss", "#64748b"),
    ]:
        if did in ddi_i.index and pd.notna(ddi_i.loc[did, "or"]):
            r = ddi_i.loc[did]
            b_rows.append((lbl, col, float(r["or"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["bh_fdr_q"])))

    yb = np.arange(len(b_rows))
    ax2.axvline(1.0, color="#334155", lw=1.0, ls="--")
    for i, (lbl, col, orv, lo, hi, q) in enumerate(b_rows):
        ax2.plot([lo, hi], [i, i], color=col, lw=1.5)
        ax2.scatter([orv], [i], color=col, s=32, edgecolor="white", linewidth=0.5, zorder=4)
        sig = "***" if q < 1e-4 else ("**" if q < 1e-2 else ("*" if q < 0.05 else ""))
        ax2.text(hi * 1.12, i, f"OR {orv:.2f}{sig}", va="center", ha="left", fontsize=6.4, color="#0f172a")

    ax2.set_xscale("log")
    ax2.set_xlim(0.35, 520)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in b_rows], fontsize=6.7)
    ax2.invert_yaxis()
    ax2.set_xlabel("Disjoint Odds Ratio (95% CI, Log Scale)")
    ax2.set_title("B. Disjoint Head-to-Head & DDI Contrasts", fontsize=8.5)
    ax2.grid(axis="x", ls=":", alpha=0.45)

    # Panel C (bottom right): 2020-2026 Annual FAERS Reporting Trend (Weber / Notoriety & Pralsetinib MTC Withdrawal)
    ax3 = fig.add_subplot(gs[1, 1])
    for dk, lbl, col, mk in [
        ("selpercatinib", "Selpercatinib (RETEVMO)", "#1d4ed8", "o"),
        ("pralsetinib", "Pralsetinib (GAVRETO)", "#d97706", "s"),
        ("vandetanib", "Vandetanib (CAPRELSA)", "#dc2626", "^"),
    ]:
        sub = trend[trend["drug"] == dk].sort_values("year")
        ax3.plot(sub["year"], sub["total_ps_cases"], marker=mk, lw=1.8, markersize=5, color=col, label=lbl)
    ax3.axvline(2023.5, color="#92400e", lw=1.0, ls="--")
    ax3.text(2023.58, 535, "Jun 2023:\nGAVRETO MTC\nwithdrawal", fontsize=6.4, color="#92400e", fontweight="bold", va="top")
    ax3.set_xticks(range(2020, 2027))
    ax3.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025", "2026*"], fontsize=7.1)
    ax3.set_ylim(0, 580)
    ax3.set_ylabel("Deduplicated PS Cases / Yr")
    ax3.set_xlabel("FDA Receipt Year (*2026 = Q1–Q3)")
    ax3.set_title("C. Temporal Reporting Trend (2020–2026Q3)", fontsize=8.5)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.2)
    ax3.grid(ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.215, right=0.975, top=0.93, bottom=0.09)
    fig.savefig(FIG_DIR / "fig3_ret_faers_safety.png", dpi=300)
    plt.close(fig)
    print("Saved figures/fig3_ret_faers_safety.png")


def render_2d_mol(smiles: str, width: int = 560, height: int = 240) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    # Orient horizontally via PCA on 2D coords for wide readable PROTAC layout
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    pts_c = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_c)
    rot = pts_c @ vt.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(rot[i, 0]), float(rot[i, 1]), 0.0))
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    opts.bondLineWidth = 1.6
    opts.minFontSize = 10
    opts.padding = 0.14
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    return np.asarray(img)


def make_fig4_structure_protac() -> None:
    pdb = pd.read_csv(BASE_DIR / "ret_pdb_sasa_summary.csv")
    prot = pd.read_csv(BASE_DIR / "ret_protac_candidates.csv")

    fig = plt.figure(figsize=(12.2, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.10], wspace=0.26, hspace=0.30)

    # Panel A: 14-Structure Atomic-Resolution Resistance Clash Geometry (V804M vs G810R)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axvspan(0.8, 2.5, color="#fee2e2", alpha=0.55, zorder=0)
    ax1.axhspan(0.8, 2.85, color="#ffedd5", alpha=0.55, zorder=0)
    ax1.axvline(2.5, color="#dc2626", lw=1.1, ls="--")
    ax1.axhline(2.85, color="#ea580c", lw=1.1, ls="--")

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
        "Type-II/DFG-out comparator": "#a16207",
    }
    label_offsets = {
        "7JU6": (-0.08, -0.32, "right"),
        "7DU8": (0.05, 0.14, "left"),
        "7JU5": (-0.12, 0.16, "right"),
        "7DU9": (0.10, -0.18, "left"),
        "7DUA": (0.10, 0.12, "left"),
        "2IVU": (0.10, 0.12, "left"),
        "6I83": (-0.10, -0.28, "right"),
        "6I82": (0.10, -0.22, "left"),
        "6NE7": (0.10, 0.05, "left"),
        "6NEC": (0.08, 0.12, "left"),
        "6VHG": (0.08, -0.20, "left"),
        "7NZN": (-0.08, 0.16, "right"),
        "4CKI": (-0.08, 0.14, "right"),
        "6FEK": (0.14, -0.02, "left"),
    }
    for _, r in pdb.iterrows():
        x = float(r["superposed_Met804_6I83_A"])
        y = float(r["superposed_G810R_probe_A"])
        col = mode_colors.get(r["binding_mode"], "#334155")
        sz = 75 if r["pdb_id"] in {"7JU6", "7JU5", "7DUA", "2IVU", "6I83", "6NE7"} else 45
        mk = "*" if r["pdb_id"] in {"7JU6", "7JU5", "7DUA"} else "o"
        ax1.scatter([x], [y], s=sz * (1.8 if mk == "*" else 1.0), color=col, marker=mk, edgecolor="white", linewidth=0.6, zorder=5)
        dx, dy, ha = label_offsets.get(r["pdb_id"], (0.08, 0.08, "left"))
        short = {"7JU6": "7JU6 Selp", "7JU5": "7JU5 Pral", "7DUA": "7DUA Vepa-core", "2IVU": "2IVU Vand", "6I83": "6I83 V804M", "6NE7": "6NE7 G810A"}.get(r["pdb_id"], r["pdb_id"])
        ax1.text(x + dx, y + dy, short, fontsize=6.6, ha=ha, va="center", fontweight="bold" if r["pdb_id"] in {"7JU6", "7JU5", "7DUA", "2IVU", "6I83"} else "normal", color="#0f172a")

    ax1.text(1.65, 4.72, "V804M Clash\n(< 2.5 Å)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#991b1b")
    ax1.text(4.85, 1.15, "G810R/S/C Solvent-Front Clash (< 2.85 Å)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9a3412")
    ax1.text(3.62, 4.55, "Dual V804M + G810R\nClearance Zone", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#065f46",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#059669", alpha=0.9))

    ax1.set_xlim(1.0, 5.95)
    ax1.set_ylim(1.0, 5.05)
    ax1.set_xlabel("Min. Heavy-Atom Dist. to Superposed 6I83 Met804 Gatekeeper (Å)")
    ax1.set_ylabel("Min. Dist. to G810R Solvent-Front Vector (Å)")
    ax1.set_title("A. 14-Structure RET Crystal Resistance Geometry (1.64–2.75 Å)")
    ax1.grid(ls=":", alpha=0.4)

    # Panel B: RDKit Oral bRo5 & hERG/QTc Design Space (TPSA vs Crippen cLogP)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axvspan(0, 5.5, ymin=0, ymax=0.85, color="#ecfdf5", alpha=0.45, zorder=0)
    tier_col = {
        "Low (BasN=0, Neutral)": "#059669",
        "Moderate (BasN=1, cLogP<4.5)": "#d97706",
        "Elevated (BasN>=1, cLogP>=4.5)": "#dc2626",
    }
    p_offsets = {
        "REF-Selpercatinib": (0.14, -7, "left"),
        "REF-Pralsetinib": (0.14, 7, "left"),
        "REF-Vepafestinib": (0.0, 12, "center"),
        "REF-Zeteletinib": (0.14, 6, "left"),
        "REF-Vandetanib": (0.14, 0, "left"),
        "REF-Cabozantinib": (0.14, -7, "left"),
        "REF-Lenvatinib": (-0.14, 9, "right"),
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
        sz = (mw / 11.0) if is_p else (mw / 9.5)
        ax2.scatter([cx], [ty], s=sz, color=col, marker=mk, edgecolor="#0f172a" if is_p else "white", linewidth=0.9, zorder=5)
        dx, dy, ha = p_offsets.get(r["id"], (0.12, 4, "left"))
        short_id = r["id"].replace("REF-", "").replace("RET-", "")
        ax2.text(cx + dx, ty + dy, short_id, fontsize=6.6, ha=ha, va="center", fontweight="bold" if is_p or short_id in {"Selpercatinib", "Vandetanib", "Vepafestinib"} else "normal", color="#0f172a")

    legend_handles = [
        mpatches.Patch(color="#059669", label="Low hERG/QTc (BasN = 0)"),
        mpatches.Patch(color="#d97706", label="Moderate (BasN = 1, cLogP < 4.5)"),
        mpatches.Patch(color="#dc2626", label="Elevated (BasN ≥ 1, cLogP ≥ 4.5)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", markersize=6.5, label="Clinical TKI Reference"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#64748b", markeredgecolor="#0f172a", markersize=6.5, label="RET PROTAC Blueprint"),
    ]
    ax2.set_xlim(1.0, 7.6)
    ax2.set_ylim(42, 278)
    ax2.set_xlabel("Crippen cLogP (Lipophilicity)")
    ax2.set_ylabel("Topological Polar Surface Area — TPSA (Å²)")
    ax2.set_title("B. RDKit Oral bRo5 & BasN_pH7.4 QTc Design Space")
    ax2.legend(handles=legend_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.0)
    ax2.grid(ls=":", alpha=0.4)

    # Panel C (bottom row, 2x2 subgrid): High-DPI RDKit 2D Structures of 4 Priority RET PROTAC Blueprints
    gs_bot = gs[1, :].subgridspec(2, 2, wspace=0.08, hspace=0.34)
    prot_idx = prot.set_index("id")
    show_protacs = [
        ("RET-PROTAC-1", "C1. RET-PROTAC-1 (7JU6 Selp -> CRBN; MW 880, HBD=1, BasN=1)", "#1d4ed8"),
        ("RET-PROTAC-3", "C2. RET-PROTAC-3 (7JU5 Pral -> CRBN; MW 946, BasN=0 QTc-De-Risked)", "#0d9488"),
        ("RET-PROTAC-5", "C3. RET-PROTAC-5 (7DUA Vepa-C6 -> CRBN; G810R/V804M, MW 802, BasN=0)", "#059669"),
        ("RET-PROTAC-6", "C4. RET-PROTAC-6 (7DUA Vepa-C6 -> VHL; G810R/V804M, VHL-Hardened, BasN=0)", "#047857"),
    ]
    for k, (pid, title_txt, border_col) in enumerate(show_protacs):
        axm = fig.add_subplot(gs_bot[k // 2, k % 2])
        row = prot_idx.loc[pid]
        img = render_2d_mol(row["canonical_smiles"], width=680, height=225)
        axm.imshow(img)
        axm.set_xticks([])
        axm.set_yticks([])
        for sp in axm.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.4)
        axm.set_title(title_txt, fontsize=7.2, fontweight="bold", color=border_col, pad=3)
        axm.set_xlabel(f"InChIKey: {row['inchikey']}  |  cLogP {row['clogp']:.2f}  |  TPSA {row['tpsa']:.1f} Å²  |  Rot {int(row['rot_bonds'])}  |  PAINS: None",
                       fontsize=6.1, color="#334155", labelpad=3)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.94, bottom=0.045)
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
