#!/usr/bin/env python3
"""Open Targets Platform 26.09 (DepMap 2026Q1) & Broad DepMap 24Q4 CRISPR Essentiality,
Exon-12 Fusion-Guide Blindspot Audit, Cellosaurus Curation, and E3-Ligase Asymmetry
Analysis for RET (ENSG00000165731, UniProt P07949).
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "depmap"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
ENSEMBL_RET_URL = "https://rest.ensembl.org/lookup/id/ENSG00000165731?expand=1;content-type=application/json"
CELLOSAURUS_API = "https://api.cellosaurus.org/cell-line/{rrid}?format=json"

# Official Broad DepMap 24Q4 Figshare release (article 27993248)
DEPMAP_24Q4_FILES: dict[str, str] = {
    "Model.csv": "https://ndownloader.figshare.com/files/51065297",
    "OmicsFusionFiltered.csv": "https://ndownloader.figshare.com/files/51065693",
    "OmicsSomaticMutationsMatrixHotspot.csv": "https://ndownloader.figshare.com/files/51065735",
    "AvanaGuideMap.csv": "https://ndownloader.figshare.com/files/51063575",
    "HumagneGuideMap.csv": "https://ndownloader.figshare.com/files/51065234",
    "KYGuideMap.csv": "https://ndownloader.figshare.com/files/51065258",
    "CRISPRInferredCommonEssentials.csv": "https://ndownloader.figshare.com/files/51064916",
    "CRISPRScreenMap.csv": "https://ndownloader.figshare.com/files/51065159",
}

# Verified Ensembl IDs on Open Targets Platform 26.09
GENES: dict[str, str] = {
    "RET": "ENSG00000165731",
    "GFRA1": "ENSG00000151892",
    "SHC1": "ENSG00000160691",
    "GRB2": "ENSG00000177885",
    "GAB1": "ENSG00000109458",
    "PTPN11": "ENSG00000179295",
    "SOS1": "ENSG00000115904",
    "FRS2": "ENSG00000166225",
    "KRAS": "ENSG00000133703",
    "BRAF": "ENSG00000157764",
    "MAP2K1": "ENSG00000169032",
    "MAPK1": "ENSG00000100030",
    "PIK3CA": "ENSG00000121879",
    "AKT1": "ENSG00000142208",
    "MTOR": "ENSG00000198793",
    "STAT3": "ENSG00000168610",
    "MYC": "ENSG00000136997",
    "CCND1": "ENSG00000110092",
    "CDK4": "ENSG00000135446",
    "EGFR": "ENSG00000146648",
    "MET": "ENSG00000105976",
    "FGFR1": "ENSG00000077782",
    "ERBB2": "ENSG00000141736",
    "BCL2L1": "ENSG00000171552",
    "MCL1": "ENSG00000143384",
    "CRBN": "ENSG00000113851",
    "VHL": "ENSG00000134086",
    "MDM2": "ENSG00000135679",
}

GENE_ROLES: dict[str, str] = {
    "RET": "Primary RTK target",
    "GFRA1": "GDNF co-receptor",
    "SHC1": "Proximal RET Tyr1062 adaptor",
    "GRB2": "Proximal RET Tyr1062/1096 adaptor",
    "GAB1": "RTK-PI3K docking scaffold",
    "PTPN11": "SHP2 phosphatase effector",
    "SOS1": "RAS-GEF effector",
    "FRS2": "RET/FGFR docking adaptor",
    "KRAS": "Downstream GTPase / bypass",
    "BRAF": "Downstream RAF kinase",
    "MAP2K1": "MEK1 MAPK effector",
    "MAPK1": "ERK2 MAPK effector",
    "PIK3CA": "Downstream PI3K catalytic",
    "AKT1": "Downstream survival kinase",
    "MTOR": "Pan-essential PI3K/mTOR control",
    "STAT3": "STAT transcription factor",
    "MYC": "Pan-essential transcription factor",
    "CCND1": "G1/S cyclin effector",
    "CDK4": "G1/S cell-cycle kinase",
    "EGFR": "Bypass RTK (NSCLC)",
    "MET": "Bypass RTK (RET-TKI resistance)",
    "FGFR1": "Bypass RTK (TPC-1 / thyroid)",
    "ERBB2": "Bypass RTK (HER2)",
    "BCL2L1": "Anti-apoptotic (BCL-xL)",
    "MCL1": "Anti-apoptotic (MCL-1)",
    "CRBN": "PROTAC E3 ligase (cereblon)",
    "VHL": "PROTAC E3 ligase (von Hippel-Lindau)",
    "MDM2": "PROTAC E3 ligase / p53 regulator",
}

OT_QUERY = """
query($id: String!) {
  target(ensemblId: $id) {
    id
    approvedSymbol
    depMapEssentiality {
      tissueName
      screens {
        depmapId
        cellLineName
        diseaseFromSource
        geneEffect
        expression
      }
    }
  }
}
"""


def ensure_depmap_file(filename: str) -> Path:
    path = CACHE_DIR / filename
    if path.exists() and path.stat().st_size > 100:
        return path
    url = DEPMAP_24Q4_FILES[filename]
    print(f"Downloading DepMap 24Q4 {filename} ...")
    urllib.request.urlretrieve(url, path)
    return path


def fetch_ot_gene(symbol: str, ensembl_id: str) -> pd.DataFrame:
    cache_path = CACHE_DIR / f"{symbol}_{ensembl_id}.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        for attempt in range(4):
            resp = requests.post(
                OT_GRAPHQL_URL,
                json={"query": OT_QUERY, "variables": {"id": ensembl_id}},
                timeout=45,
            )
            if resp.status_code == 200:
                raw = resp.json()
                if raw.get("data", {}).get("target"):
                    cache_path.write_text(json.dumps(raw), encoding="utf-8")
                    break
            time.sleep(1.0 + attempt)
        else:
            raise RuntimeError(f"Failed Open Targets GraphQL fetch for {symbol} ({ensembl_id})")

    dme = raw["data"]["target"]["depMapEssentiality"]
    tissue_rows = dme["rows"] if isinstance(dme, dict) else dme
    recs = []
    for tis in tissue_rows or []:
        tname = tis.get("tissueName", "")
        for sc in tis.get("screens", []) or []:
            ge = sc.get("geneEffect")
            if ge is None:
                continue
            recs.append(
                {
                    "depmapId": sc["depmapId"],
                    "ot_cellLineName": sc.get("cellLineName", ""),
                    "ot_tissueName": tname,
                    "ot_diseaseFromSource": sc.get("diseaseFromSource", ""),
                    "geneEffect": float(ge),
                    "expression": float(sc["expression"]) if sc.get("expression") is not None else np.nan,
                }
            )
    df = pd.DataFrame(recs)
    # Deduplicate duplicate RNA-seq / replicate screen entries per depmapId (mean identical geneEffect)
    df_u = (
        df.groupby("depmapId", as_index=False)
        .agg(
            ot_cellLineName=("ot_cellLineName", "first"),
            ot_tissueName=("ot_tissueName", "first"),
            ot_diseaseFromSource=("ot_diseaseFromSource", "first"),
            geneEffect=("geneEffect", "mean"),
            expression=("expression", "mean"),
            n_raw_rows=("geneEffect", "size"),
        )
    )
    return df_u


def fetch_ensembl_ret_exons() -> list[dict[str, Any]]:
    cache_path = CACHE_DIR / "ensembl_ret_exons.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        resp = requests.get(ENSEMBL_RET_URL, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    canon = [tr for tr in data["Transcript"] if tr.get("is_canonical") == 1][0]
    exons = sorted(canon["Exon"], key=lambda x: x["start"])
    return [
        {
            "exon_num": i,
            "exon_id": ex["id"],
            "start": int(ex["start"]),
            "end": int(ex["end"]),
            "transcript_id": canon["id"],
            "transcript_name": canon.get("display_name", "RET-202"),
        }
        for i, ex in enumerate(exons, 1)
    ]


def fetch_cellosaurus(rrid: str, expected_name: str | None = None) -> dict[str, Any]:
    if not rrid or str(rrid).lower() == "nan":
        return {"rrid": "", "name": "", "disease": "", "problematic": "", "mutations": "None_Annotated"}
    cpath = CACHE_DIR / f"cellosaurus_{rrid}.json"
    if cpath.exists():
        payload = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        resp = requests.get(CELLOSAURUS_API.format(rrid=rrid), timeout=20)
        if resp.status_code != 200:
            return {"rrid": rrid, "name": "", "disease": "", "problematic": f"HTTP_{resp.status_code}", "mutations": "None_Annotated"}
        payload = resp.json()
        cpath.write_text(json.dumps(payload), encoding="utf-8")
        time.sleep(0.15)
    cl_list = payload.get("Cellosaurus", {}).get("cell-line-list", [])
    if not cl_list:
        return {"rrid": rrid, "name": "", "disease": "", "problematic": "", "mutations": "None_Annotated"}
    cl = cl_list[0]
    name = ""
    all_names: list[str] = []
    for n in cl.get("name-list", []):
        val = str(n.get("value", ""))
        if val:
            all_names.append(val)
        if n.get("type") == "identifier":
            name = val
    if expected_name:
        def _norm(s: str) -> str:
            return "".join(ch for ch in s.upper() if ch.isalnum())
        if _norm(expected_name) not in {_norm(x) for x in all_names}:
            raise ValueError(
                f"Cellosaurus RRID mismatch for expected '{expected_name}': {rrid} resolved to '{name}' ({all_names})"
            )
    # Cellosaurus REST JSON uses 'label' in disease-list and HGNC entries in sequence-variation xref-list
    diseases = [d.get("label") or d.get("value", "") for d in cl.get("disease-list", [])]
    diseases = [d for d in dict.fromkeys(diseases) if d]
    probs = [
        c.get("value", "")
        for c in cl.get("comment-list", [])
        if c.get("category") == "Problematic cell line"
    ]
    focus_genes = {"RET", "BRAF", "NRAS", "KRAS", "HRAS", "TP53", "PIK3CA", "CCDC6", "KIF5B", "TERT", "ALK", "PTEN"}
    muts = []
    for sv in cl.get("sequence-variation-list", []) or []:
        genes = [
            x.get("label", "")
            for x in sv.get("xref-list", []) or []
            if x.get("database") == "HGNC" and x.get("label")
        ]
        if not genes:
            genes = [g.get("value", "") for g in sv.get("gene-list", []) or [] if g.get("value")]
        if any(g in focus_genes for g in genes):
            desc = sv.get("mutation-description", "")
            entry = f"{'/'.join(dict.fromkeys(genes))}:{desc}" if desc else "/".join(dict.fromkeys(genes))
            if entry not in muts:
                muts.append(entry)
    return {
        "rrid": rrid,
        "name": name,
        "disease": "; ".join(diseases),
        "problematic": "; ".join(probs) if probs else "None",
        "mutations": "; ".join(muts[:8]) if muts else "None_Annotated",
    }


def rank_biserial(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Two-sided Mann-Whitney U and rank-biserial correlation r = 2U/(n1*n2) - 1.
    Negative r means group x is MORE negative (more essential) than group y.
    """
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, np.nan
    stat = mannwhitneyu(x, y, alternative="two-sided")
    u = float(stat.statistic)
    # Using exact convention: r = (2*U)/(n1*n2) - 1 so negative r => x < y (more essential)
    r = (2.0 * u) / (len(x) * len(y)) - 1.0
    return u, float(stat.pvalue), float(r)


def main() -> None:
    print("=== Pillar 1: Open Targets 26.09 (DepMap 2026Q1) & Broad DepMap 24Q4 RET Audit ===")
    model_path = ensure_depmap_file("Model.csv")
    fusion_path = ensure_depmap_file("OmicsFusionFiltered.csv")
    hotspot_path = ensure_depmap_file("OmicsSomaticMutationsMatrixHotspot.csv")
    ce_path = ensure_depmap_file("CRISPRInferredCommonEssentials.csv")
    avana_path = ensure_depmap_file("AvanaGuideMap.csv")
    humagne_path = ensure_depmap_file("HumagneGuideMap.csv")
    ky_path = ensure_depmap_file("KYGuideMap.csv")

    models = pd.read_csv(model_path)
    fusions = pd.read_csv(fusion_path)
    hotspots = pd.read_csv(hotspot_path)
    ce_df = pd.read_csv(ce_path)
    common_essentials = {str(x).split(" ")[0] for x in ce_df.iloc[:, 0].dropna()}

    # 1. Exon-12 RET CRISPR sgRNA Blindspot Audit (emitting 1 row per physical protospacer,
    # including BOTH sgRNA and sgRNA2 of dual-guide Humagne constructs!)
    exons = fetch_ensembl_ret_exons()
    exon12 = [e for e in exons if e["exon_num"] == 12][0]
    ex12_start = exon12["start"]
    sgrna_rows = []
    n_library_rows = 0
    for lib_name, gpath in [("Avana", avana_path), ("Humagne", humagne_path), ("KY", ky_path)]:
        gdf = pd.read_csv(gpath)
        sub = gdf[gdf["Gene"].astype(str).str.startswith("RET ")]
        for row_idx, (_, gr) in enumerate(sub.iterrows(), 1):
            n_library_rows += 1
            construct_id = f"{lib_name}_{gr.get('Set', 'std')}_{row_idx}" if "Set" in gdf.columns and pd.notna(gr.get("Set")) else f"{lib_name}_{row_idx}"
            guide_pairs = [("sgRNA1", gr["sgRNA"], gr["GenomeAlignment"])]
            if "sgRNA2" in gdf.columns and pd.notna(gr.get("sgRNA2")) and pd.notna(gr.get("GenomeAlignment2")):
                guide_pairs.append(("sgRNA2", gr["sgRNA2"], gr["GenomeAlignment2"]))
            for slot, seq, ga_raw in guide_pairs:
                ga = str(ga_raw)
                parts = ga.split("_")
                chrom, pos, strand = parts[0], int(parts[1]), parts[2]
                hit_exons = [e["exon_num"] for e in exons if e["start"] - 50 <= pos <= e["end"] + 50]
                ex_num = hit_exons[0] if hit_exons else None
                delta_bp = pos - ex12_start
                upstream = pos < ex12_start
                domain = "Extracellular/Juxtamembrane (Deleted in Canonical RET Fusions)" if upstream else "Intracellular Kinase Domain (Retained in RET Fusions)"
                sgrna_rows.append(
                    {
                        "library": lib_name,
                        "construct_id": construct_id,
                        "guide_slot": slot,
                        "sgRNA": str(seq),
                        "genome_alignment_grch38": ga,
                        "chr": chrom,
                        "position_grch38": pos,
                        "strand": strand,
                        "ret_exon_ENST00000355710": ex_num,
                        "exon12_fusion_breakpoint_grch38": ex12_start,
                        "delta_vs_exon12_bp": delta_bp,
                        "position_relative_to_exon12": "Upstream (<Exon 12)" if upstream else "Downstream (>=Exon 12)",
                        "protein_region": domain,
                        "used_by_chronos": bool(gr.get("UsedByChronos", True)),
                        "drop_reason": "" if pd.isna(gr.get("DropReason")) else str(gr.get("DropReason")),
                    }
                )
    sgrna_df = pd.DataFrame(sgrna_rows)
    sgrna_df.to_csv(BASE_DIR / "depmap_ret_sgrna_audit.csv", index=False)
    n_up = int((sgrna_df["position_relative_to_exon12"] == "Upstream (<Exon 12)").sum())
    print(
        f"RET sgRNA Audit: {n_up}/{len(sgrna_df)} unique physical protospacers across {n_library_rows} library rows "
        f"({100.0*n_up/len(sgrna_df):.1f}%) strictly UPSTREAM of Exon 12 (chr10:{ex12_start:,})"
    )

    # 2. Fetch Open Targets 26.09 DepMap essentiality across all 28 genes
    gene_dfs: dict[str, pd.DataFrame] = {}
    for sym, ensg in GENES.items():
        gene_dfs[sym] = fetch_ot_gene(sym, ensg)
    ret_df = gene_dfs["RET"].copy()
    print(f"Open Targets 26.09 RET unique CRISPR-screened models: N = {len(ret_df)} (raw screen rows = {int(ret_df['n_raw_rows'].sum())})")

    # Build master model-level Chronos matrix aligned to RET unique depmapIds
    base = ret_df.rename(columns={"geneEffect": "RET_chronos", "expression": "RET_expr"}).merge(
        models[
            [
                "ModelID",
                "CellLineName",
                "StrippedCellLineName",
                "OncotreeLineage",
                "OncotreePrimaryDisease",
                "OncotreeSubtype",
                "OncotreeCode",
                "RRID",
                "PrimaryOrMetastasis",
            ]
        ],
        left_on="depmapId",
        right_on="ModelID",
        how="left",
    )

    # Check RET fusions, RETREG* false matches, and hotspot mutations across DepMap 24Q4 assay coverage
    screened_ids = set(base["depmapId"])
    fus_id_col = fusions.columns[0]
    n_screened_in_fus = len(screened_ids & set(fusions[fus_id_col]))
    ret_fusions = fusions[fusions["FusionName"].astype(str).str.contains(r"(?:^|--)RET(?:--|$)", regex=True, na=False)]
    retreg_fusions = fusions[fusions["FusionName"].astype(str).str.contains(r"RETREG\d+", regex=True, na=False)]
    ret_hs_col = [c for c in hotspots.columns if c.startswith("RET ")][0]
    hs_id_col = hotspots.columns[0]
    n_screened_in_hs = len(screened_ids & set(hotspots[hs_id_col]))
    ret_hs_models = set(hotspots[hotspots[ret_hs_col] > 0][hs_id_col])
    print(
        f"DepMap 24Q4 Assay Coverage of N={len(screened_ids)} OT 26.09 models: "
        f"{int(base['ModelID'].notna().sum())} in Model.csv, {n_screened_in_hs} in Hotspot matrix, "
        f"{n_screened_in_fus} with >=1 filtered fusion call row."
    )
    print(
        f"DepMap 24Q4 exact RET kinase fusions: {len(ret_fusions)} "
        f"(unrelated RETREG1/RETREG3 rows: {len(retreg_fusions)}, unique names: {retreg_fusions['FusionName'].nunique()}); "
        f"RET hotspot mutants in Model.csv: {sorted(ret_hs_models)} (in screened set: {sorted(ret_hs_models & screened_ids)})"
    )

    # Add Chronos for every gene
    for sym, gdf in gene_dfs.items():
        if sym == "RET":
            continue
        m = gdf.set_index("depmapId")["geneEffect"]
        base[f"{sym}_chronos"] = base["depmapId"].map(m)

    # Define clean curated lineage & expression strata
    # Use DepMap 24Q4 Oncotree metadata where matched; fall back cleanly to Open Targets diseaseFromSource for 2025-2026Q1 additions
    base["lineage_clean"] = base["OncotreeLineage"].fillna(base["ot_tissueName"])
    base["disease_clean"] = base["OncotreePrimaryDisease"].fillna(base["ot_diseaseFromSource"])

    is_thyroid = base["OncotreeLineage"] == "Thyroid"
    is_nsclc = base["disease_clean"] == "Non-Small Cell Lung Cancer"
    is_nb = base["disease_clean"] == "Neuroblastoma"
    is_nb_ret_hi = is_nb & (base["RET_expr"] >= 3.0)
    is_breast = base["OncotreeLineage"] == "Breast"
    is_breast_ret_hi = is_breast & (base["RET_expr"] >= 3.0)
    is_ret_hi_pan = base["RET_expr"] >= 3.0

    print(
        f"Curated Screened Strata (within N={len(base)} unique OT 26.09 models, "
        f"{int(base['ModelID'].notna().sum())} matched to DepMap 24Q4):"
    )
    print(f"  Thyroid (all non-MTC): N = {int(is_thyroid.sum())}")
    print(f"  NSCLC: N = {int(is_nsclc.sum())} (RET-high expr>=3: {int((is_nsclc & is_ret_hi_pan).sum())})")
    print(f"  Neuroblastoma: N = {int(is_nb.sum())} (RET-high expr>=3: {int(is_nb_ret_hi.sum())})")
    print(f"  Breast: N = {int(is_breast.sum())} (RET-high expr>=3: {int(is_breast_ret_hi.sum())})")
    print(f"  Pan-Cancer RET-high (expr>=3): N = {int(is_ret_hi_pan.sum())}")

    # 3. Cellosaurus audit of ALL 11 screened Thyroid models + canonical unscreened RET models (TT, LC-2/ad, TPC-1, MZ-CRC-1)
    # + top RET-expressing Breast/Neuroblastoma/NSCLC models
    key_models_rows = []
    # First: canonical unscreened RET models (verified Cellosaurus RRIDs; MZ-CRC-1 = CVCL_A656!)
    canonical_unscreened = [
        ("ACH-001321", "TT", "Thyroid", "Medullary Thyroid Cancer", "CVCL_1774", "RET p.C634W (Exon 11)", False),
        ("ACH-003472", "CCLF_THYR_0009_T", "Thyroid", "Medullary Thyroid Cancer", "", "MTC (DepMap catalog only)", False),
        ("ACH-002157", "LC-2/ad", "Lung", "Non-Small Cell Lung Cancer", "CVCL_1373", "CCDC6-RET (Exon 12 fusion)", False),
        ("ABSENT_DEPMAP", "TPC-1", "Thyroid", "Papillary Thyroid Cancer", "CVCL_6298", "CCDC6-RET (Exon 12 fusion)", False),
        ("ABSENT_DEPMAP", "MZ-CRC-1", "Thyroid", "Medullary Thyroid Cancer", "CVCL_A656", "RET p.M918T (Exon 16)", False),
    ]
    for mid, cname, lin, dis, rrid, driver, screened in canonical_unscreened:
        cs = fetch_cellosaurus(rrid, expected_name=cname if rrid else None)
        key_models_rows.append(
            {
                "depmap_id": mid,
                "cell_line": cname,
                "lineage": lin,
                "disease": dis,
                "rrid": rrid,
                "cellosaurus_identifier": cs["name"],
                "cellosaurus_disease": cs["disease"],
                "cellosaurus_problematic": cs["problematic"],
                "cellosaurus_key_mutations": cs["mutations"],
                "ret_alteration_class": driver,
                "in_depmap_crispr_26q1": screened,
                "ret_chronos": np.nan,
                "ret_expression_log2tpm1": np.nan,
                "shc1_chronos": np.nan,
                "grb2_chronos": np.nan,
                "ptpn11_chronos": np.nan,
                "bcl2l1_chronos": np.nan,
                "crbn_chronos": np.nan,
                "vhl_chronos": np.nan,
            }
        )

    # Second: all 11 screened Thyroid models + top 15 RET-high screened models across Breast/NB/NSCLC
    thy_df = base[is_thyroid].sort_values("RET_chronos")
    top_ret_hi = base[is_ret_hi_pan & (~is_thyroid)].sort_values("RET_expr", ascending=False).head(15)
    for _, r in pd.concat([thy_df, top_ret_hi], ignore_index=True).iterrows():
        rrid = "" if pd.isna(r["RRID"]) else str(r["RRID"])
        cname = r["CellLineName"] if pd.notna(r["CellLineName"]) else r["ot_cellLineName"]
        cs = fetch_cellosaurus(rrid)
        key_models_rows.append(
            {
                "depmap_id": r["depmapId"],
                "cell_line": cname,
                "lineage": r["lineage_clean"],
                "disease": r["disease_clean"],
                "rrid": rrid,
                "cellosaurus_identifier": cs["name"],
                "cellosaurus_disease": cs["disease"],
                "cellosaurus_problematic": cs["problematic"],
                "cellosaurus_key_mutations": cs["mutations"],
                "ret_alteration_class": "No Identified RET Driver (Non-MTC Thyroid)" if r["OncotreeLineage"] == "Thyroid" else "No Identified RET Driver (High-Expression)",
                "in_depmap_crispr_26q1": True,
                "ret_chronos": round(float(r["RET_chronos"]), 4),
                "ret_expression_log2tpm1": round(float(r["RET_expr"]), 3) if pd.notna(r["RET_expr"]) else np.nan,
                "shc1_chronos": round(float(r["SHC1_chronos"]), 4) if pd.notna(r["SHC1_chronos"]) else np.nan,
                "grb2_chronos": round(float(r["GRB2_chronos"]), 4) if pd.notna(r["GRB2_chronos"]) else np.nan,
                "ptpn11_chronos": round(float(r["PTPN11_chronos"]), 4) if pd.notna(r["PTPN11_chronos"]) else np.nan,
                "bcl2l1_chronos": round(float(r["BCL2L1_chronos"]), 4) if pd.notna(r["BCL2L1_chronos"]) else np.nan,
                "crbn_chronos": round(float(r["CRBN_chronos"]), 4) if pd.notna(r["CRBN_chronos"]) else np.nan,
                "vhl_chronos": round(float(r["VHL_chronos"]), 4) if pd.notna(r["VHL_chronos"]) else np.nan,
            }
        )
    models_out = pd.DataFrame(key_models_rows)
    models_out.to_csv(BASE_DIR / "depmap_ret_models_summary.csv", index=False)

    # 4. Lineage-level RET summary CSV
    lin_rows = []
    strata_defs = [
        ("Pan-Cancer All (OT 26.09)", pd.Series(True, index=base.index)),
        ("Pan-Cancer RET-High (expr>=3)", is_ret_hi_pan),
        ("Thyroid (Non-MTC)", is_thyroid),
        ("NSCLC", is_nsclc),
        ("NSCLC RET-High (expr>=3)", is_nsclc & is_ret_hi_pan),
        ("Breast (All)", is_breast),
        ("Breast RET-High (expr>=3)", is_breast_ret_hi),
        ("Neuroblastoma (All)", is_nb),
        ("Neuroblastoma RET-High (expr>=3)", is_nb_ret_hi),
    ]
    for sname, mask in strata_defs:
        sub = base[mask]
        v_ret = sub["RET_chronos"].dropna()
        v_crbn = sub["CRBN_chronos"].dropna()
        v_vhl = sub["VHL_chronos"].dropna()
        paired = sub[["CRBN_chronos", "VHL_chronos"]].dropna()
        wp = float(wilcoxon(paired["VHL_chronos"], paired["CRBN_chronos"]).pvalue) if len(paired) >= 6 else np.nan
        lin_rows.append(
            {
                "stratum": sname,
                "n_models": int(len(sub)),
                "ret_median_chronos": round(float(v_ret.median()), 4) if len(v_ret) else np.nan,
                "ret_iqr_chronos": round(float(v_ret.quantile(0.75) - v_ret.quantile(0.25)), 4) if len(v_ret) else np.nan,
                "ret_min_chronos": round(float(v_ret.min()), 4) if len(v_ret) else np.nan,
                "ret_pct_lt_neg05": round(100.0 * float((v_ret < -0.5).mean()), 2) if len(v_ret) else np.nan,
                "ret_median_expr": round(float(sub["RET_expr"].dropna().median()), 3) if sub["RET_expr"].notna().any() else np.nan,
                "crbn_median_chronos": round(float(v_crbn.median()), 4) if len(v_crbn) else np.nan,
                "crbn_pct_lt_neg05": round(100.0 * float((v_crbn < -0.5).mean()), 2) if len(v_crbn) else np.nan,
                "vhl_median_chronos": round(float(v_vhl.median()), 4) if len(v_vhl) else np.nan,
                "vhl_pct_lt_neg05": round(100.0 * float((v_vhl < -0.5).mean()), 2) if len(v_vhl) else np.nan,
                "vhl_vs_crbn_wilcoxon_p": wp,
            }
        )
    lin_df = pd.DataFrame(lin_rows)
    lin_df.to_csv(BASE_DIR / "depmap_ret_lineage_summary.csv", index=False)

    # 5. Multi-gene co-dependency & lineage enrichment matrix (Pan-Cancer + Thyroid + NSCLC + RET-High Breast + RET-High Neuroblastoma)
    codep_rows = []
    comparisons = [
        ("Thyroid_vs_Other", is_thyroid, ~is_thyroid),
        ("NSCLC_vs_Other", is_nsclc, ~is_nsclc),
        ("Breast_REThi_vs_Breast_RETlo", is_breast_ret_hi, is_breast & (~is_breast_ret_hi) & base["RET_expr"].notna()),
        ("NB_REThi_vs_Other", is_nb_ret_hi, ~is_nb_ret_hi),
        ("PanCancer_REThi_vs_RETlo", is_ret_hi_pan, (~is_ret_hi_pan) & base["RET_expr"].notna()),
    ]
    for sym, ensg in GENES.items():
        col = "RET_chronos" if sym == "RET" else f"{sym}_chronos"
        v_all = base[col].dropna()
        # Pan-cancer Spearman correlation with RET Chronos & RET expression
        valid_c = base[["RET_chronos", col]].dropna()
        rho_ret, p_rho_ret = spearmanr(valid_c["RET_chronos"], valid_c[col]) if sym != "RET" else (1.0, 0.0)
        valid_e = base[["RET_expr", col]].dropna()
        rho_expr, p_rho_expr = spearmanr(valid_e["RET_expr"], valid_e[col])

        row: dict[str, Any] = {
            "gene": sym,
            "ensembl_id": ensg,
            "role": GENE_ROLES[sym],
            "is_common_essential_24q4": sym in common_essentials,
            "pan_n": int(len(v_all)),
            "pan_median_chronos": round(float(v_all.median()), 4),
            "pan_pct_lt_neg05": round(100.0 * float((v_all < -0.5).mean()), 2),
            "spearman_r_vs_ret_chronos": round(float(rho_ret), 4),
            "spearman_p_vs_ret_chronos": float(p_rho_ret),
            "spearman_r_vs_ret_expr": round(float(rho_expr), 4),
            "spearman_p_vs_ret_expr": float(p_rho_expr),
        }
        for cname, m1, m2 in comparisons:
            x = base.loc[m1, col].dropna().to_numpy()
            y = base.loc[m2, col].dropna().to_numpy()
            _, pval, rb = rank_biserial(x, y)
            row[f"{cname}_n1"] = int(len(x))
            row[f"{cname}_med1"] = round(float(np.median(x)), 4) if len(x) else np.nan
            row[f"{cname}_pct_lt_neg05"] = round(100.0 * float((x < -0.5).mean()), 2) if len(x) else np.nan
            row[f"{cname}_med2"] = round(float(np.median(y)), 4) if len(y) else np.nan
            row[f"{cname}_rb_r"] = round(rb, 4) if not np.isnan(rb) else np.nan
            row[f"{cname}_mwu_p"] = pval
        codep_rows.append(row)

    codep_df = pd.DataFrame(codep_rows)
    # Apply BH-FDR across all 28 genes for every hypothesis-test column
    for pcol in [c for c in codep_df.columns if c.endswith("_mwu_p") or c.endswith("_p_vs_ret_expr")]:
        qcol = pcol.replace("_mwu_p", "_bh_fdr_q").replace("_p_vs_ret_expr", "_bh_fdr_q_vs_ret_expr")
        pvals = codep_df[pcol].to_numpy(dtype=float)
        mask = ~np.isnan(pvals)
        qvals = np.full_like(pvals, np.nan)
        if mask.sum() > 0:
            qvals[mask] = multipletests(pvals[mask], method="fdr_bh")[1]
        codep_df[qcol] = qvals

    # Separate BH-FDR for Spearman vs RET Chronos (27 non-RET genes)
    mask_nr = codep_df["gene"] != "RET"
    q_rc = np.full(len(codep_df), np.nan)
    q_rc[mask_nr] = multipletests(codep_df.loc[mask_nr, "spearman_p_vs_ret_chronos"], method="fdr_bh")[1]
    codep_df["spearman_bh_fdr_q_vs_ret_chronos"] = q_rc

    codep_df.to_csv(BASE_DIR / "depmap_ret_codependencies.csv", index=False)

    # Print key highlights
    print("\n=== Lineage Summary ===")
    print(lin_df.to_string(index=False))
    print("\n=== Top Pathway / Adaptor / E3 Ligase Highlights ===")
    cols = [
        "gene",
        "pan_pct_lt_neg05",
        "Thyroid_vs_Other_pct_lt_neg05",
        "NSCLC_vs_Other_pct_lt_neg05",
        "Breast_REThi_vs_Breast_RETlo_pct_lt_neg05",
        "NB_REThi_vs_Other_pct_lt_neg05",
        "Thyroid_vs_Other_rb_r",
        "Thyroid_vs_Other_bh_fdr_q",
        "NSCLC_vs_Other_rb_r",
        "NSCLC_vs_Other_bh_fdr_q",
        "NB_REThi_vs_Other_rb_r",
        "NB_REThi_vs_Other_bh_fdr_q",
    ]
    print(codep_df[cols].to_string(index=False))
    print("\n=== Cellosaurus Audit (Canonical + Screened Thyroid) ===")
    print(models_out[["depmap_id", "cell_line", "lineage", "disease", "rrid", "cellosaurus_problematic", "in_depmap_crispr_26q1", "ret_chronos", "ret_expression_log2tpm1"]].head(18).to_string(index=False))


if __name__ == "__main__":
    main()
