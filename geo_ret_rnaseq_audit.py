#!/usr/bin/env python3
"""Multi-Cohort Human RET Bulk RNA-Seq Re-Analysis (5 Independent Peer-Reviewed GEO Series,
10 Contrasts across CCDC6-RET and KIF5B-RET NSCLC & PTC Models) and Empirical Concordance
Audit of Tracked Zero-Shot CellGemma Perturbation Predictions.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest, ttest_ind
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "geo"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

GEO_FILES: dict[str, str] = {
    "GSE261830_tpmsLC2ad.tsv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE261nnn/GSE261830/suppl/GSE261830_tpmsLC2ad.tsv.gz",
    "GSE261830_tpmsTPC1_.tsv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE261nnn/GSE261830/suppl/GSE261830_tpmsTPC1_.tsv.gz",
    "GSE168526_Compiled_counts.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE168nnn/GSE168526/suppl/GSE168526_Compiled_counts.txt.gz",
    "GSE211371_Gene_expression_profiles_of_all_samples.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211371/suppl/GSE211371_Gene_expression_profiles_of_all_samples.txt.gz",
    "GSE199021_diff_exp_deseq2_BLU6HvsDMSO.xls.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199021/suppl/GSE199021_diff_exp_deseq2_BLU6HvsDMSO.xls.gz",
    "GSE199018_diff_exp_deseq2_COMBO24HvsBLU24H.xls.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199018/suppl/GSE199018_diff_exp_deseq2_COMBO24HvsBLU24H.xls.gz",
    "GSE98030_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE98nnn/GSE98030/suppl/GSE98030_matrix.txt.gz",
}

# Curated 38-gene RET pharmacology, MAPK feedback, cell-cycle, p53, bypass, lipogenesis, and CellGemma-test panel
PANEL_GENES: list[tuple[str, str]] = [
    # Canonical RET/MAPK transcriptional output & negative feedback
    ("DUSP6", "MAPK/ERK output"),
    ("SPRY4", "MAPK/ERK output"),
    ("SPRY2", "MAPK/ERK output"),
    ("ETV4", "PEA3 ETS TF"),
    ("ETV5", "PEA3 ETS TF"),
    ("FOSL1", "AP-1 MAPK TF"),
    ("ERRFI1", "EGFR/MAPK feedback"),
    ("DUSP4", "MAPK phosphatase (PROTAC DN)"),
    ("PHLDA1", "ERK/AKT negative feedback"),
    # Cell-cycle / proliferation / Aurora convergence
    ("MYC", "Oncogenic TF"),
    ("CCND1", "G1/S cyclin (PROTAC DN)"),
    ("MKI67", "Proliferation marker"),
    ("AURKA", "Mitotic escape kinase"),
    ("AURKB", "Mitotic escape kinase"),
    ("KIF23", "Mitotic kinesin (PROTAC DN)"),
    ("MELK", "Mitotic kinase (PROTAC DN)"),
    ("MCM3", "DNA replication (PROTAC DN)"),
    # p53 / Stress / Apoptosis (CellGemma PROTAC UP vs TKI survival)
    ("CDKN1A", "p21 arrest (PROTAC UP)"),
    ("MDM2", "p53 feedback (PROTAC UP)"),
    ("GDF15", "p53/ISR stress (PROTAC UP)"),
    ("GADD45A", "DNA-damage arrest (PROTAC UP)"),
    ("BBC3", "PUMA pro-apoptotic (PROTAC UP)"),
    ("DDIT4", "mTOR stress inhibitor"),
    ("BCL2L1", "BCL-xL (CellGemma all-5 DN)"),
    ("MCL1", "Anti-apoptotic MCL-1"),
    # RET target, proximal adaptors, and bypass RTKs
    ("RET", "Primary RTK target"),
    ("SHC1", "RET Tyr1062 adaptor (Selp DN)"),
    ("AKT1", "PI3K/AKT survival (PROTAC DN)"),
    ("MET", "Bypass RTK"),
    ("EGFR", "Bypass RTK"),
    ("ERBB3", "HER3 adaptive bypass (YAP)"),
    ("FGFR1", "FGFR adaptive bypass"),
    ("AXL", "EMT bypass RTK"),
    ("CCN1", "YAP/TEAD target (Selp UP)"),
    # Lipogenesis & Ribosomal CellGemma hypotheses
    ("FASN", "Lipogenesis (CellGemma 4/5 DN)"),
    ("SCD", "Lipogenesis (Cabo/PROTAC DN)"),
    ("LDLR", "Cholesterol uptake (PROTAC DN)"),
    ("RPL13A", "Ribosomal control (Selp/KO/PROTAC UP)"),
    ("RPS19", "Ribosomal control (Selp/KO/PROTAC UP)"),
]


def ensure_geo(fname: str) -> Path:
    p = CACHE_DIR / fname
    if p.exists() and p.stat().st_size > 1000:
        return p
    url = GEO_FILES[fname]
    print(f"Downloading {fname} ...")
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    p.write_bytes(r.content)
    return p


HGNC_ALIAS_MAP = {"CYR61": "CCN1", "CTGF": "CCN2"}


def canonicalize_symbol(sym: str) -> str:
    s = str(sym).strip()
    return HGNC_ALIAS_MAP.get(s, s)


def welch_de_matrix(
    df: pd.DataFrame,
    ctrl_cols: list[str],
    trt_cols: list[str],
    is_raw_counts: bool = False,
) -> pd.DataFrame:
    """Compute genome-wide log2FC and two-sided Welch t-test p-values + global BH-FDR.
    For raw counts, library-size normalize to CPM before log2(CPM + 1).
    For TPM/FPKM matrices, compute log2(value + 1).
    """
    mat = df[ctrl_cols + trt_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    if is_raw_counts:
        lib = mat.sum(axis=0).replace(0, np.nan)
        mat = mat.div(lib, axis=1) * 1e6
    # Filter minimally expressed genes (mean >= 1.0 in at least one arm)
    c_mean = mat[ctrl_cols].mean(axis=1)
    t_mean = mat[trt_cols].mean(axis=1)
    keep = (c_mean >= 1.0) | (t_mean >= 1.0)
    mat = mat[keep]

    log_c = np.log2(mat[ctrl_cols].to_numpy(dtype=float) + 1.0)
    log_t = np.log2(mat[trt_cols].to_numpy(dtype=float) + 1.0)
    lfc = log_t.mean(axis=1) - log_c.mean(axis=1)

    tstat, pvals = ttest_ind(log_t, log_c, axis=1, equal_var=False)
    pvals = np.where(np.isnan(pvals), 1.0, pvals)
    qvals = multipletests(pvals, method="fdr_bh")[1]

    out = pd.DataFrame(
        {
            "gene": [canonicalize_symbol(g) for g in mat.index],
            "ctrl_mean": c_mean[keep].to_numpy(dtype=float),
            "trt_mean": t_mean[keep].to_numpy(dtype=float),
            "log2fc": lfc,
            "p_value": pvals,
            "global_bh_fdr_q": qvals,
        }
    )
    # Deduplicate symbols keeping highest mean expression
    out["max_mean"] = np.maximum(out["ctrl_mean"], out["trt_mean"])
    out = out.sort_values("max_mean", ascending=False).drop_duplicates("gene", keep="first").drop(columns=["max_mean"])
    return out.set_index("gene")


def load_deseq2_xls(path: Path) -> pd.DataFrame:
    raw = gzip.open(path, "rb").read()
    df = pd.read_excel(io.BytesIO(raw), engine="xlrd")
    df = df.dropna(subset=["Gene", "log2FoldChange"]).copy()
    df["gene"] = df["Gene"].astype(str).map(canonicalize_symbol)
    df["log2fc"] = pd.to_numeric(df["log2FoldChange"], errors="coerce")
    df["p_value"] = pd.to_numeric(df["pvalue"], errors="coerce").fillna(1.0)
    df["global_bh_fdr_q"] = pd.to_numeric(df["padj"], errors="coerce").fillna(1.0)
    df["baseMean"] = pd.to_numeric(df["baseMean"], errors="coerce").fillna(0.0)
    df = df.sort_values("baseMean", ascending=False).drop_duplicates("gene", keep="first")
    return df.set_index("gene")[["log2fc", "p_value", "global_bh_fdr_q", "baseMean"]]


def main() -> None:
    print("=== Pillar 2: Multi-Cohort Human RET Bulk RNA-Seq & CellGemma Audit ===")
    paths = {k: ensure_geo(k) for k in GEO_FILES}

    # Build Ensembl -> HGNC symbol map from GSE211371 and GSE199021 (both official GEO human tables)
    g211 = pd.read_csv(paths["GSE211371_Gene_expression_profiles_of_all_samples.txt.gz"], sep="\t")
    ensg_map = dict(zip(g211["gene_id"].astype(str).str.split(".").str[0], g211["gene_name"].astype(str)))

    g199_blu = load_deseq2_xls(paths["GSE199021_diff_exp_deseq2_BLU6HvsDMSO.xls.gz"])
    g199_raw = pd.read_excel(io.BytesIO(gzip.open(paths["GSE199021_diff_exp_deseq2_BLU6HvsDMSO.xls.gz"], "rb").read()), engine="xlrd")
    for eid, sym in zip(g199_raw["ID"].astype(str).str.split(".").str[0], g199_raw["Gene"].astype(str)):
        if eid not in ensg_map and sym and sym != "nan":
            ensg_map[eid] = sym
    g199_combo = load_deseq2_xls(paths["GSE199018_diff_exp_deseq2_COMBO24HvsBLU24H.xls.gz"])

    # Load GSE261830 LC-2/ad and TPC-1 (100 nM Selpercatinib 48h vs Parental)
    def load_gse261830(fname: str) -> pd.DataFrame:
        df = pd.read_csv(paths[fname], sep="\t", index_col=0)
        df.index = df.index.astype(str).str.split(".").str[0].map(lambda x: ensg_map.get(x, x))
        return df

    g261_lc2 = load_gse261830("GSE261830_tpmsLC2ad.tsv.gz")
    g261_tpc = load_gse261830("GSE261830_tpmsTPC1_.tsv.gz")

    # Load GSE168526 (CUTO22, CUTO32, LC-2/ad, 100 nM RXDX-105 24h vs DMSO, raw counts)
    g168 = pd.read_csv(paths["GSE168526_Compiled_counts.txt.gz"], sep="\t").set_index("Gene")

    # Load GSE211371 (TPC-1, 5 uM BLU-667/pralsetinib 24h & adapted clones R8/R10/R16 vs DMSO)
    g211_mat = g211.dropna(subset=["gene_name"]).set_index("gene_name")

    # Load GSE98030 (LC-2/ad, ponatinib-resistant PR1/PR2 vs Parental)
    g980 = pd.read_csv(paths["GSE98030_matrix.txt.gz"], sep="\t")
    # Handle comma-separated multi-symbol rows by taking first symbol cleanly
    g980["GENE"] = g980["GENE"].astype(str).str.split(",").str[0].str.strip()
    g980 = g980.set_index("GENE")

    # Run all 10 contrasts (7 acute RET-TKI, 3 adaptive/acquired resistance)
    contrasts: dict[str, pd.DataFrame] = {
        "GSE261830_LC2ad_Selp48h": welch_de_matrix(
            g261_lc2, ["Lc2ad-cont_1", "Lc2ad-cont_2", "Lc2ad-cont_3"], ["Lc2ad-Sel_1", "Lc2ad-Sel_2", "Lc2ad-Sel_3"], is_raw_counts=False
        ),
        "GSE261830_TPC1_Selp48h": welch_de_matrix(
            g261_tpc, ["TPC1-C_01", "TPC1-C_02", "TPC1-C_03"], ["TPC1-S_01", "TPC1-S_02", "TPC1-S_03"], is_raw_counts=False
        ),
        "GSE168526_LC2ad_RXDX105": welch_de_matrix(
            g168, ["LC2.D.1", "LC2.D.2", "LC2.D.3"], ["LC2.R.1", "LC2.R.2", "LC2.R.3"], is_raw_counts=True
        ),
        "GSE168526_CUTO22_RXDX105": welch_de_matrix(
            g168, ["C22.D.1", "C22.D.2", "C22.D.3"], ["C22.R.1", "C22.R.2", "C22.R.3"], is_raw_counts=True
        ),
        "GSE168526_CUTO32_RXDX105": welch_de_matrix(
            g168, ["C32.D.1", "C32.D.2", "C32.D.3"], ["C32.R.1", "C32.R.2", "C32.R.3"], is_raw_counts=True
        ),
        "GSE211371_TPC1_Pral24h": welch_de_matrix(
            g211_mat, ["P_1", "P_2"], ["B_1", "B_2"], is_raw_counts=False
        ),
        "GSE199021_TPC1_BLU6864_6h": g199_blu,
        "GSE211371_TPC1_PralAdapted": welch_de_matrix(
            g211_mat, ["P_1", "P_2"], ["R8_1", "R8_2", "R10_1", "R10_2", "R16_1", "R16_2"], is_raw_counts=False
        ),
        "GSE199018_TPC1_Combo_FGFRi": g199_combo,
        "GSE98030_LC2ad_PonatRes": welch_de_matrix(
            g980, ["LC2_A", "LC2_B", "LC2_C"], ["PR1_A", "PR1_B", "PR1_C", "PR2_A", "PR2_B", "PR2_C"], is_raw_counts=False
        ),
    }

    meta_rows = [
        ("GSE261830_LC2ad_Selp48h", "GSE261830", "39495173", "LC-2/ad", "CCDC6-RET (NSCLC)", "Selpercatinib (100 nM, 48 h)", "Acute RET-TKI", 3, 3, 6, "None", "TPM (Welch t + BH-FDR)"),
        ("GSE261830_TPC1_Selp48h", "GSE261830", "39495173", "TPC-1", "CCDC6-RET (PTC)", "Selpercatinib (100 nM, 48 h)", "Acute RET-TKI", 3, 3, 6, "None", "TPM (Welch t + BH-FDR)"),
        ("GSE168526_LC2ad_RXDX105", "GSE168526", "33795352", "LC-2/ad", "CCDC6-RET (NSCLC)", "RXDX-105 (100 nM, 24 h)", "Acute RET-TKI", 3, 3, 6, "None", "Raw counts -> CPM (Welch t + BH-FDR)"),
        ("GSE168526_CUTO22_RXDX105", "GSE168526", "33795352", "CUTO22", "KIF5B-RET (NSCLC)", "RXDX-105 (100 nM, 24 h)", "Acute RET-TKI", 3, 3, 6, "None", "Raw counts -> CPM (Welch t + BH-FDR)"),
        ("GSE168526_CUTO32_RXDX105", "GSE168526", "33795352", "CUTO32", "KIF5B-RET (NSCLC)", "RXDX-105 (100 nM, 24 h)", "Acute RET-TKI", 3, 3, 6, "None", "Raw counts -> CPM (Welch t + BH-FDR)"),
        ("GSE211371_TPC1_Pral24h", "GSE211371", "36990046", "TPC-1", "CCDC6-RET (PTC)", "Pralsetinib / BLU-667 (5 uM, 24 h)", "Acute RET-TKI", 2, 2, 4, "Shares P_1,P_2 controls with PralAdapted", "TPM/FPKM (Welch t + BH-FDR)"),
        ("GSE199021_TPC1_BLU6864_6h", "GSE199021", "35510953", "TPC-1", "CCDC6-RET (PTC)", "BLU6864 selective RETi (6 h)", "Acute RET-TKI", 2, 2, 4, "None", "Author DESeq2 (Wald + BH-FDR)"),
        ("GSE211371_TPC1_PralAdapted", "GSE211371", "36990046", "TPC-1", "CCDC6-RET (PTC)", "Pralsetinib-adapted clones BR8/10/16", "Acquired Resistance", 2, 6, 6, "Reuses P_1,P_2 controls (+6 unique clone profiles); pooled 3 clones x 2 reps", "TPM/FPKM (Welch t + BH-FDR)"),
        ("GSE199018_TPC1_Combo_FGFRi", "GSE199018", "35510953", "TPC-1", "CCDC6-RET (PTC)", "BLU6864 + BGJ398 (FGFRi) vs BLU6864 (24 h)", "Bypass Combination", 2, 2, 4, "None", "Author DESeq2 (Wald + BH-FDR)"),
        ("GSE98030_LC2ad_PonatRes", "GSE98030", "28500237", "LC-2/ad", "CCDC6-RET (NSCLC)", "Ponatinib-resistant PR1/PR2 vs Parental", "Acquired Resistance", 3, 6, 9, "Pooled 2 resistant lines (PR1, PR2) x 3 reps", "FPKM (Welch t + BH-FDR)"),
    ]
    meta_df = pd.DataFrame(
        meta_rows,
        columns=[
            "contrast_id", "gse", "pmid", "cell_line", "ret_driver", "treatment",
            "contrast_class", "n_ctrl", "n_trt", "n_unique_profiles_added", "design_notes", "method",
        ],
    )
    meta_df["n_expressed_genes"] = [len(contrasts[cid]) for cid in meta_df["contrast_id"]]
    meta_df.to_csv(BASE_DIR / "geo_ret_cohort_metadata.csv", index=False)
    print(
        f"Unique GEO profiles across 5 publications / 6 GSE accessions / 4 parental cell lines: "
        f"N = {int(meta_df['n_unique_profiles_added'].sum())} (arm-membership sum = {int((meta_df['n_ctrl'] + meta_df['n_trt']).sum())}, "
        f"2 shared GSE211371 controls P_1/P_2)"
    )

    # Clone-specific sensitivity check for GSE211371 (R8, R10, R16) and GSE98030 (PR1, PR2)
    print("\n=== Clone-Specific Resistance Sensitivity (Individual Clones vs Parental) ===")
    clone_checks = [
        ("GSE211371_R8", g211_mat, ["P_1", "P_2"], ["R8_1", "R8_2"]),
        ("GSE211371_R10", g211_mat, ["P_1", "P_2"], ["R10_1", "R10_2"]),
        ("GSE211371_R16", g211_mat, ["P_1", "P_2"], ["R16_1", "R16_2"]),
        ("GSE98030_PR1", g980, ["LC2_A", "LC2_B", "LC2_C"], ["PR1_A", "PR1_B", "PR1_C"]),
        ("GSE98030_PR2", g980, ["LC2_A", "LC2_B", "LC2_C"], ["PR2_A", "PR2_B", "PR2_C"]),
    ]
    for cl_label, mat_src, ccols, tcols in clone_checks:
        cdf = welch_de_matrix(mat_src, ccols, tcols, is_raw_counts=False)
        vals = {g: round(float(cdf.loc[g, "log2fc"]), 2) if g in cdf.index else np.nan for g in ["CCN1", "EGFR", "AXL", "ERBB3", "BCL2L1"]}
        print(f"  {cl_label:15s}: {vals}")

    # 1. Build curated panel summary CSV (long format + local & global BH-FDR)
    panel_rows: list[dict[str, Any]] = []
    for cid, df in contrasts.items():
        p_subset = []
        for g, mod in PANEL_GENES:
            if g in df.index:
                r = df.loc[g]
                p_subset.append((g, mod, float(r["log2fc"]), float(r["p_value"]), float(r["global_bh_fdr_q"])))
            else:
                p_subset.append((g, mod, np.nan, np.nan, np.nan))
        p_arr = np.array([x[3] for x in p_subset], dtype=float)
        valid = ~np.isnan(p_arr)
        q_local = np.full_like(p_arr, np.nan)
        if valid.sum() > 0:
            q_local[valid] = multipletests(p_arr[valid], method="fdr_bh")[1]
        for (g, mod, lfc, pv, gq), lq in zip(p_subset, q_local):
            panel_rows.append(
                {
                    "contrast_id": cid,
                    "gene": g,
                    "module": mod,
                    "log2fc": round(lfc, 4) if not np.isnan(lfc) else np.nan,
                    "p_value": pv,
                    "local_bh_fdr_q": float(lq) if not np.isnan(lq) else np.nan,
                    "global_bh_fdr_q": gq,
                }
            )
    panel_df = pd.DataFrame(panel_rows)
    panel_df.to_csv(BASE_DIR / "geo_ret_rnaseq_summary.csv", index=False)

    # 2. Audit ALL 5 Tracked Zero-Shot CellGemma Perturbation Runs against ALL 7 Acute RET-TKI Contrasts
    cg = json.loads((BASE_DIR / "cellgemma_ret_predictions.json").read_text(encoding="utf-8"))
    acute_ids = [r[0] for r in meta_rows if r[6] == "Acute RET-TKI"]
    canonical_mapk_ret = {"DUSP6", "SPRY4", "SPRY2", "ETV4", "ETV5", "FOSL1", "ERRFI1", "CCND1", "MYC", "MKI67"}
    p53_axis = {"CDKN1A", "MDM2", "GDF15", "GADD45A", "BBC3", "DDB2", "RRM2B", "TNFRSF10B"}

    audit_rows: list[dict[str, Any]] = []
    for run_name, rdata in cg["runs"].items():
        preds: dict[str, int] = rdata["parsed_directions"]
        n_pred_total = len(preds)
        n_rpl_rps_up = sum(1 for g, d in preds.items() if d > 0 and (g.startswith("RPL") or g.startswith("RPS")))
        n_rpl_rps_dn = sum(1 for g, d in preds.items() if d < 0 and (g.startswith("RPL") or g.startswith("RPS")))
        n_mapk_dn = sum(1 for g in canonical_mapk_ret if preds.get(g, 0) < 0)
        n_p53_up = sum(1 for g in p53_axis if preds.get(g, 0) > 0)

        for cid in acute_ids:
            df = contrasts[cid]
            overlap_genes = [g for g in preds if g in df.index]
            # All overlapping genes with |log2FC| >= 0.25 (directional non-trivial shift)
            sub_all = df.loc[overlap_genes]
            # Empirical DEGs: |log2FC| >= 0.5 and p < 0.05
            sig_mask = (sub_all["log2fc"].abs() >= 0.5) & (sub_all["p_value"] < 0.05)
            sub_sig = sub_all[sig_mask]
            # Strict global FDR DEGs: |log2FC| >= 0.5 and global_bh_fdr_q < 0.05
            fdr_mask = (sub_all["log2fc"].abs() >= 0.5) & (sub_all["global_bh_fdr_q"] < 0.05)
            sub_fdr = sub_all[fdr_mask]

            def concord_stats(sub: pd.DataFrame) -> tuple[int, int, float, float]:
                if len(sub) == 0:
                    return 0, 0, np.nan, np.nan
                conc = sum(1 for g, lfc in zip(sub.index, sub["log2fc"]) if (preds[g] > 0 and lfc > 0) or (preds[g] < 0 and lfc < 0))
                pct = round(100.0 * conc / len(sub), 2)
                bp = float(binomtest(conc, len(sub), p=0.5, alternative="two-sided").pvalue)
                return len(sub), conc, pct, bp

            n_ov, c_ov, pct_ov, bp_ov = concord_stats(sub_all)
            n_sig, c_sig, pct_sig, bp_sig = concord_stats(sub_sig)
            n_fdr, c_fdr, pct_fdr, bp_fdr = concord_stats(sub_fdr)
            up_sig_idx = [g for g in sub_sig.index if preds[g] > 0]
            dn_sig_idx = [g for g in sub_sig.index if preds[g] < 0]
            up_ok = sum(1 for g in up_sig_idx if sub_sig.loc[g, "log2fc"] > 0)
            dn_ok = sum(1 for g in dn_sig_idx if sub_sig.loc[g, "log2fc"] < 0)
            up_pct = round(100.0 * up_ok / len(up_sig_idx), 2) if up_sig_idx else np.nan
            dn_pct = round(100.0 * dn_ok / len(dn_sig_idx), 2) if dn_sig_idx else np.nan

            # Check ribosomal UP prediction concordance specifically
            rpl_up_genes = [g for g in overlap_genes if preds[g] > 0 and (g.startswith("RPL") or g.startswith("RPS"))]
            rpl_up_med_lfc = round(float(df.loc[rpl_up_genes, "log2fc"].median()), 4) if rpl_up_genes else np.nan
            rpl_up_conc_pct = (
                round(100.0 * float((df.loc[rpl_up_genes, "log2fc"] > 0).mean()), 1) if rpl_up_genes else np.nan
            )

            audit_rows.append(
                {
                    "cellgemma_run": run_name,
                    "contrast_id": cid,
                    "n_pred_total": n_pred_total,
                    "n_overlap_expressed": n_ov,
                    "all_concordant_n": c_ov,
                    "all_concordance_pct": pct_ov,
                    "all_binom_p": bp_ov,
                    "deg_p005_n": n_sig,
                    "deg_p005_concordant_n": c_sig,
                    "deg_p005_concordance_pct": pct_sig,
                    "deg_p005_up_concordant_n": up_ok,
                    "deg_p005_up_n": len(up_sig_idx),
                    "deg_p005_up_concordance_pct": up_pct,
                    "deg_p005_dn_concordant_n": dn_ok,
                    "deg_p005_dn_n": len(dn_sig_idx),
                    "deg_p005_dn_concordance_pct": dn_pct,
                    "deg_p005_binom_p": bp_sig,
                    "deg_fdr005_n": n_fdr,
                    "deg_fdr005_concordant_n": c_fdr,
                    "deg_fdr005_concordance_pct": pct_fdr,
                    "deg_fdr005_binom_p": bp_fdr,
                    "canonical_mapk_dn_recalled_of_10": n_mapk_dn,
                    "p53_axis_up_predicted_of_8": n_p53_up,
                    "rpl_rps_pred_up_n": n_rpl_rps_up,
                    "rpl_rps_pred_dn_n": n_rpl_rps_dn,
                    "rpl_rps_pred_up_empirical_med_lfc": rpl_up_med_lfc,
                    "rpl_rps_pred_up_concordance_pct": rpl_up_conc_pct,
                }
            )

    audit_df = pd.DataFrame(audit_rows)
    # Add BH-FDR across the run x contrast tests using regex suffix replacement so '_p' in 'p005' is NEVER corrupted!
    for pcol in ["all_binom_p", "deg_p005_binom_p", "deg_fdr005_binom_p"]:
        vals = audit_df[pcol].to_numpy(dtype=float)
        mask = ~np.isnan(vals)
        q = np.full_like(vals, np.nan)
        if mask.sum() > 0:
            q[mask] = multipletests(vals[mask], method="fdr_bh")[1]
        qcol = re.sub(r"_p$", "_bh_fdr_q", pcol)
        audit_df[qcol] = q
    audit_df.to_csv(BASE_DIR / "cellgemma_ret_concordance_audit.csv", index=False)

    # Head-to-head matched-gene audit, reproducible cell-cycle/replication gene set, & p53 empirical direction audit
    print("\n=== CellGemma Matched-Gene, Cell-Cycle Module & p53 Forensics ===")
    lc2_df = contrasts["GSE261830_LC2ad_Selp48h"]
    lc2_degs = set(lc2_df[(lc2_df["log2fc"].abs() >= 0.5) & (lc2_df["p_value"] < 0.05)].index)
    p_protac = cg["runs"]["RET PROTAC degrader"]["parsed_directions"]
    p_selp = cg["runs"]["selpercatinib"]["parsed_directions"]
    shared_degs = sorted((set(p_protac) & set(p_selp)) & lc2_degs)
    ok_protac = sum(1 for g in shared_degs if (p_protac[g] > 0 and lc2_df.loc[g, "log2fc"] > 0) or (p_protac[g] < 0 and lc2_df.loc[g, "log2fc"] < 0))
    ok_selp = sum(1 for g in shared_degs if (p_selp[g] > 0 and lc2_df.loc[g, "log2fc"] > 0) or (p_selp[g] < 0 and lc2_df.loc[g, "log2fc"] < 0))
    print(f"  Matched-gene LC-2/ad Selp 48h nominal DEGs predicted by BOTH RET PROTAC & selpercatinib: n = {len(shared_degs)} ({shared_degs})")
    print(f"    RET PROTAC concordant: {ok_protac}/{len(shared_degs)}; selpercatinib concordant: {ok_selp}/{len(shared_degs)}")

    # Explicit, reproducible canonical E2F / G2M / Mitotic / DNA-Replication cell-cycle gene set
    CELL_CYCLE_REPLICATION_GENES = sorted({
        "ATAD2", "ATAD5", "AURKA", "AURKB", "BIRC5", "BLM", "BRCA1", "BRCA2", "BRIP1",
        "BUB1", "BUB1B", "CCNA2", "CCNB1", "CCND1", "CDC14A", "CDC23", "CDC25A", "CDC25C",
        "CDC45", "CDC6", "CDC7", "CDCA3", "CDCA5", "CDCA8", "CDK1", "CDKN1A", "CENPA",
        "CENPK", "CENPN", "CENPP", "CENPT", "CENPX", "CEP192", "CEP55", "CHAF1B", "CKAP2L",
        "CLSPN", "DBF4", "DEPDC1", "DEPDC1B", "DHFR", "DLGAP5", "DNA2", "DTL", "E2F1",
        "E2F2", "ECT2", "ESCO1", "ESCO2", "ESPL1", "EXO1", "EZH2", "FAM111B", "FAM83D",
        "FANCA", "FANCB", "FANCI", "FBXO5", "FOXM1", "GINS1", "GTSE1", "HELLS", "HJURP",
        "HMMR", "KIF11", "KIF14", "KIF18A", "KIF18B", "KIF20A", "KIF23", "KNL1", "KNSTRN",
        "KNTC1", "LIG1", "LIN9", "MASTL", "MCM10", "MCM2", "MCM3", "MCM4", "MCM5", "MCM8",
        "MELK", "MIS18BP1", "MND1", "MSH2", "MTBP", "MYBL2", "MZT1", "NCAPD2", "NCAPD3",
        "NCAPG", "NCAPG2", "NCAPH", "NDC1", "NDE1", "NEIL3", "NPAT", "NSMCE4A", "ORC1",
        "ORC6", "PARPBP", "PLK1", "PLK4", "POLA2", "POLD1", "POLE", "POLQ", "PRR11",
        "RACGAP1", "RAD18", "RAD51", "RAD51AP1", "RAD54B", "RAD54L", "RBL1", "RFC2",
        "RFC3", "RFC4", "RPA1", "RRM1", "RRM2", "SKA1", "SKA3", "SMC2", "STIL", "TACC1",
        "TACC3", "TICRR", "TK1", "TMPO", "TOPBP1", "TRIP13", "TROAP", "TTK", "UBE2C",
        "UBE2S", "UBE2T", "UHRF1", "VRK1", "WDR62", "WDR76", "XRCC2",
    })
    cc_set = set(CELL_CYCLE_REPLICATION_GENES)
    for rname, rdata in cg["runs"].items():
        dn_genes = [g for g, d in rdata["parsed_directions"].items() if d < 0]
        cc_hits = sorted(g for g in dn_genes if g in cc_set)
        print(f"  Cell-cycle/replication DN [{rname:20s}]: {len(cc_hits):3d}/{len(dn_genes):3d} ({100.0 * len(cc_hits) / len(dn_genes):5.1f}%)")
    print("  Empirical LC-2/ad Selp 48h log2FC for 8 p53 targets predicted UP by RET PROTAC degrader:")
    p53_dn, p53_up = [], []
    for g in sorted(p53_axis):
        lfc_val = float(lc2_df.loc[g, "log2fc"])
        (p53_dn if lfc_val < 0 else p53_up).append((g, lfc_val))
        print(f"    {g:10s}: log2FC={lfc_val:+.4f}, p={float(lc2_df.loc[g, 'p_value']):.4g}")
    print(f"  p53 summary in LC-2/ad 48h: {len(p53_dn)}/8 decreased ({[x[0] for x in p53_dn]}), {len(p53_up)}/8 increased ({[(x[0], round(x[1], 3)) for x in p53_up]})")
    for rname, rdata in cg["runs"].items():
        raw_txt = rdata.get("raw_output") or rdata.get("raw_prediction") or ""
        toks = [t.strip() for t in raw_txt.split() if t.strip() and t.strip()[0] in "+-"]
        seen: dict[str, int] = {}
        conflicts: set[str] = set()
        for t in toks:
            s = 1 if t[0] == "+" else -1
            g = t[1:]
            if g in seen and seen[g] != s:
                conflicts.add(g)
            seen[g] = s
        print(f"  Token audit [{rname}]: raw={len(toks)}, unique={len(seen)}, opposing_sign_conflicts={len(conflicts)} {sorted(conflicts)}")

    # Print key findings
    print("\n=== Cohort Metadata ===")
    print(meta_df.to_string(index=False))

    piv = panel_df.pivot(index="gene", columns="contrast_id", values="log2fc")
    ordered_genes = [g for g, _ in PANEL_GENES]
    acute_order = [
        "GSE261830_LC2ad_Selp48h",
        "GSE261830_TPC1_Selp48h",
        "GSE168526_LC2ad_RXDX105",
        "GSE168526_CUTO22_RXDX105",
        "GSE168526_CUTO32_RXDX105",
        "GSE211371_TPC1_Pral24h",
        "GSE199021_TPC1_BLU6864_6h",
        "GSE211371_TPC1_PralAdapted",
        "GSE199018_TPC1_Combo_FGFRi",
        "GSE98030_LC2ad_PonatRes",
    ]
    print("\n=== Curated Panel log2FC Matrix (Selected Key Columns) ===")
    short_cols = {
        "GSE261830_LC2ad_Selp48h": "LC2_Selp",
        "GSE261830_TPC1_Selp48h": "TPC_Selp",
        "GSE168526_LC2ad_RXDX105": "LC2_RXDX",
        "GSE168526_CUTO22_RXDX105": "C22_RXDX",
        "GSE168526_CUTO32_RXDX105": "C32_RXDX",
        "GSE211371_TPC1_Pral24h": "TPC_Pral",
        "GSE199021_TPC1_BLU6864_6h": "TPC_BLU6",
        "GSE211371_TPC1_PralAdapted": "TPC_PRes",
        "GSE199018_TPC1_Combo_FGFRi": "TPC_FGFR",
        "GSE98030_LC2ad_PonatRes": "LC2_PonR",
    }
    print(piv.loc[ordered_genes, acute_order].rename(columns=short_cols).round(2).to_string())

    print("\n=== CellGemma 5-Run Empirical Concordance Summary (Mean across Nonempty Acute RET-TKI Contrasts) ===")
    agg = audit_df.groupby("cellgemma_run", sort=False).agg(
        n_responsive_deg_contrasts=("deg_p005_concordance_pct", lambda s: int(s.notna().sum())),
        mean_all_conc=("all_concordance_pct", "mean"),
        mean_deg_p005_conc=("deg_p005_concordance_pct", "mean"),
        mean_deg_fdr005_conc=("deg_fdr005_concordance_pct", "mean"),
        mapk_dn_of10=("canonical_mapk_dn_recalled_of_10", "first"),
        p53_up_of8=("p53_axis_up_predicted_of_8", "first"),
        rpl_up_n=("rpl_rps_pred_up_n", "first"),
        rpl_up_mean_of_meds=("rpl_rps_pred_up_empirical_med_lfc", "mean"),
    )
    print(agg.round(2).to_string())
    print("\n=== CellGemma Detailed Concordance on GSE261830 (Selpercatinib) & GSE211371 (Pralsetinib) & GSE199021 (BLU6864) ===")
    sub_show = audit_df[
        audit_df["contrast_id"].isin(
            ["GSE261830_LC2ad_Selp48h", "GSE261830_TPC1_Selp48h", "GSE211371_TPC1_Pral24h", "GSE199021_TPC1_BLU6864_6h"]
        )
    ][
        [
            "cellgemma_run",
            "contrast_id",
            "deg_p005_concordant_n",
            "deg_p005_n",
            "deg_p005_concordance_pct",
            "deg_p005_binom_p",
            "deg_fdr005_concordant_n",
            "deg_fdr005_n",
            "deg_fdr005_concordance_pct",
        ]
    ]
    print(sub_show.to_string(index=False))


if __name__ == "__main__":
    main()
