# Functional Genomics Blindspots, Multi-Cohort Transcriptomics, Indication-Stratified Pharmacovigilance, and G810R/V804M-Compatible PROTAC Architecture for Oncogenic *RET*

**Author:** Jacob M. Bailey (Independent Researcher)  
**ORCID:** [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)  
**Target:** *RET* (`ENSG00000165731`; UniProt `P07949`; canonical `RET51` isoform `ENST00000355710`)  
**Date:** December 7, 2026  
**Preprint:** [RET_Translational_Pharmacology_Preprint.pdf](RET_Translational_Pharmacology_Preprint.pdf) ([Markdown source](RET_Translational_Pharmacology_Preprint.md))  
**License:** CC-BY-4.0

---

## Executive Summary

This repository contains all reproducible Python pipelines, primary-source analytical CSV tables, tracked zero-shot `CellGemma` perturbation outputs, 300-DPI publication figures, and the compiled 11-page preprint for a multi-modal translational pharmacology investigation of oncogenic *RET* across six live primary data resources:

1. **Dual DepMap CRISPR Blindspot & E3-Ligase Essentiality Asymmetry (`Open Targets Platform 26.09` / `DepMap 2026Q1`, `N = 1,208` unique models; `Broad DepMap 24Q4`):**
   - `0/1,208` screened models carry a canonical *RET* kinase fusion (`LC-2/ad` `ACH-002157` unscreened; `TPC-1` absent; `OmicsFusionFiltered.csv` has 0 *RET* kinase rearrangements) or medullary thyroid carcinoma (MTC) *RET* hotspot mutation (`TT` `ACH-001321` `C634W` unscreened; `MZ-CRC-1` absent). All `11` screened thyroid models are Cellosaurus-clean non-MTC (`7` ATC, `1` PDTC, `3` WDTC).
   - `11/11` (`100.0%`) Broad/Sanger DepMap sgRNAs (`4/4` Avana exons 1–3, `2/2` Humagne exons 5 & 10, `5/5` KY exons 2–7) cut strictly upstream (`−2,913` to `−39,302 bp`) of the canonical exon-12 fusion breakpoint (`chr10:43,116,584`, `RET51` `ENST00000355710`) inside deleted extracellular exons.
   - Across all *RET*-relevant lineages, `CRBN` is `0.00%` essential (`0.17%` pan-cancer) whereas `VHL` is `72.73%–90.91%` essential (`76.99%` pan-cancer; paired two-sided Wilcoxon `p = 3.25 × 10⁻¹⁹⁵`), highlighting a stark evolutionary barrier favoring `VHL`-hardened degraders against lossless E3-knockout escape. `NSCLC` shows enriched `SHC1` dependency (`19.39%`, `r = −0.176`, `q = 0.0181`), and `BCL2L1` (`90.82%` NSCLC) / `MCL1` (`59.18%` NSCLC) represent conserved survival vulnerabilities.

2. **Five-Cohort Human *RET*-Fusion Bulk RNA-Seq (`N = 59` profiles; 10 contrasts) & Tracked Zero-Shot `CellGemma` Audit:**
   - Re-analysis of `GSE261830` (`PMID: 39495173`), `GSE168526` (`PMID: 33795352`), `GSE211371` (`PMID: 36990046`), `GSE199021`/`GSE199018` (`PMID: 35510953`), and `GSE98030` (`PMID: 28500237`) resolves conserved acute `RET`/MAPK collapse (`DUSP6 −0.59` to `−3.54`, `ETV4 −0.56` to `−2.94`), deep mitotic/lipogenic suppression (`MKI67`, `AURKA/B`, `FASN`, `SCD`, `LDLR`, `GDF15 −2.54`), and adaptive bypass via `ERBB3` (`+0.61` to `+3.88`), `CCN1` (`CYR61`, `+0.63` to `+2.53`), `EGFR` (`+2.21`), and `AXL` (`+4.56`).
   - Benchmarking five sequential zero-shot `CellGemma` e4b runs (`cellgemma_ret_predictions.json`) exposes severe prompt-token divergence: `"selpercatinib"` (`31.18%`, `29/93`, `p = 3.66 × 10⁻⁴`, `61` false `+RPL/RPS` calls, `0/10` MAPK recall) and `"pralsetinib"` (`36.62%–36.90%`) fail below chance at `24–48 h`, whereas `"RET PROTAC degrader"` achieves **`96.52%`** (`222/230`, `p = 2.06 × 10⁻⁵⁵`; UP `90.6%`, DOWN `98.8%`) on `LC-2/ad` selpercatinib and **`95.90%`** (`187/195`, `p = 1.86 × 10⁻⁴⁵`) on `TPC-1` pralsetinib—while still falsifying p53-axis `+GDF15/+MDM2/+CDKN1A` and universal `-BCL2L1`.

3. **27-Quarter Primary-Source FDA FAERS (`2020Q1–2026Q3`, `N = 9,779,939` Unique Cases), Strictly Disjoint DDIs & Verbatim Oct–Dec 2026 DailyMed Labels:**
   - Zero-leakage indication strata (`NSCLC_Only N = 70,131`; `Thyroid_MTC_Only N = 7,365`; `MTC_Only N = 491`; `0.0%` cross-stratum overlap) resolve orthogonal selective-TKI toxicity profiles:
     - **Selpercatinib (`RETEVMO`, Dec 3, 2026 label, No Boxed Warning) > Pralsetinib:** strict chylothorax (Global `ROR 129.11`, `q = 2.63 × 10⁻¹⁶`; `NSCLC_Only ROR 20.84`; H2H `OR 6.53`, `q = 0.011`), hepatotoxicity (`NSCLC_Only OR 4.06`, `q = 1.02 × 10⁻¹⁰`; `Thyroid_MTC OR 6.09`), hypersensitivity (`NSCLC_Only OR 17.66`, `q = 4.72 × 10⁻⁸`), and strict QTc/TdP (Global `OR 9.94`, `q = 3.94 × 10⁻⁷`).
     - **Pralsetinib (`GAVRETO`, Rigel Pharmaceuticals, Nov 23, 2026 label — updated FDA Boxed Warning for `SERIOUS INFECTIONS, INCLUDING OPPORTUNISTIC INFECTIONS` & confirmed MTC withdrawal) > Selpercatinib:** serious/opportunistic infections (`NSCLC_Only 12.75% vs. 3.05%`, `OR 4.65`, `q = 1.90 × 10⁻⁶`, `24.4%` all-cause mortality), cytopenias (`21.81% vs. 11.63%`, `OR 2.12`, `q = 3.80 × 10⁻⁴`), and ILD/pneumonitis (`9.92% vs. 2.22%`, `OR 4.86`, `q = 1.84 × 10⁻⁵`).
     - **Vandetanib (`CAPRELSA`, Nov 4, 2026 QTc/TdP Boxed Warning) > Selpercatinib in `MTC_Only`:** QTc/TdP `18.03% vs. 3.36%` (`OR 6.33`, `q = 1.63 × 10⁻³`).
   - **Disjoint (`0`-overlap) DDI testing:** `Selpercatinib + ICI` (`PS+SS`) amplifies hypersensitivity `14.90`-fold globally (`q = 1.65 × 10⁻⁹`), `11.41`-fold in `NSCLC_Only` (`q = 4.11 × 10⁻⁷`), and hepatotoxicity `4.80`-fold (`q = 2.31 × 10⁻⁵`) vs. `0/18` (`0.00%`) for `Pralsetinib + ICI`. `Selpercatinib + QTc co-medications` elevates QTc/TdP `16.96`-fold (`q = 3.00 × 10⁻⁸`) and **`19.57`-fold** (`q = 1.36 × 10⁻⁸`) after excluding Class IA/III antiarrhythmics. Statin negative controls are null (`0/38` chylothorax; `OR 1.20`, `q = 0.976` hypersensitivity).

4. **14-Structure Human RET Kinase Atlas (`1.64–2.75 Å`) & Standalone RDKit PROTAC Blueprints:**
   - Kabsch superposition quantifies `2IVU` vandetanib clash with `6I83` `Met804` (`1.37 Å`), wrap-around `7JU6` selpercatinib (`4.99 Å`) and `7JU5` pralsetinib (`4.63 Å`) bypass of `V804M` paired with outward `G810R` solvent-front clashes (`1.78–2.81 Å`), and Taiho's `1.64 Å` `7DUA` (vepafestinib pyrrolo[2,3-*d*]pyrimidine core) **`G810R` clearance at `4.02 Å`** with `0.00 Å²` biological-assembly burial and `12` accessible ubiquitination lysines (`K728` `117.25 Å²` at `11.61 Å`; `0` unresolved `NZ` atoms).
   - Standalone RDKit validation (`8/8` mandatory negative/positive unit tests passing) aligns `BasN_pH7.4` basic amine tiers directly with real-world FAERS QTc risk (`Vandetanib BasN=1, cLogP=5.00` > `Selpercatinib BasN=1, cLogP=3.28` > `Pralsetinib BasN=0`) and nominates two `G810R/V804M`-compatible, `BasN = 0` QTc-de-risked, non-Michael leads:
     - **`RET-PROTAC-5` (`7DUA/Vepa C6 → CRBN`):** `MW 801.86 Da`, `cLogP 2.17`, `TPSA 211.39 Å²`, `HBD = 3`, `Rot = 10`, `0` PAINS, `InChIKey: MBAREWJLJUTZKL-PMERELPUSA-N`.
     - **`RET-PROTAC-6` (`7DUA/Vepa C6 → VHL`):** `MW 890.08 Da`, `cLogP 5.09`, `TPSA 215.92 Å²`, `HBD = 5`, `Rot = 14`, `0` PAINS, `InChIKey: BLKUIZLWXNRTFS-BPASPBFNSA-N`.

---

## Repository Contents

| Category | Files | Description |
| :--- | :--- | :--- |
| **Preprint** | `RET_Translational_Pharmacology_Preprint.md`, `RET_Translational_Pharmacology_Preprint.pdf`, `build_pdf.py` | Complete 11-page manuscript (6 tables, 4 embedded 300-DPI figures, 37 verified references) and Chrome-headless HTML→PDF compiler |
| **Pillar 1 (DepMap)** | `depmap_ret_analysis.py`, `depmap_ret_codependencies.csv`, `depmap_ret_sgrna_audit.csv`, `depmap_ret_lineage_summary.csv`, `depmap_ret_models_summary.csv` | Open Targets `26.09` (`DepMap 2026Q1`, `N = 1,208`), DepMap `24Q4` metadata/guides, Ensembl `RET51` exon-12 coordinates, Cellosaurus curation |
| **Pillar 2 (RNA-Seq & `CellGemma`)** | `geo_ret_rnaseq_audit.py`, `cellgemma_ret_predictions.json`, `geo_ret_rnaseq_summary.csv`, `cellgemma_ret_concordance_audit.csv`, `geo_ret_cohort_metadata.csv` | Five human *RET*-fusion GEO bulk RNA-seq series (`N = 59` profiles) and directional concordance audit across 5 tracked `CellGemma` e4b runs |
| **Pillar 3 (FDA FAERS & Labels)** | `faers_ret_analysis.py`, `faers_ret_disproportionality.csv`, `faers_ret_head_to_head.csv`, `faers_ret_ddi_summary.csv`, `faers_ret_cohort_demographics.csv`, `faers_ret_temporal_trends.csv`, `faers_ret_label_audit.csv` | 27-quarter (`2020Q1–2026Q3`) deduplicated FDA FAERS ASCII pipeline (`N = 9,779,939`), zero-leakage strata, disjoint DDIs, Oct–Dec 2026 DailyMed XML audit |
| **Pillar 4 (Structure & PROTACs)** | `pdb_ret_structure_sasa.py`, `ret_pdb_sasa_summary.csv`, `ret_pdb_exit_vectors.csv`, `ret_pdb_lysines.csv`, `validate_ret_protacs_rdkit.py`, `ret_protac_candidates.csv` | 14-structure Kabsch superposition, 160-point Shrake–Rupley SASA & lysine map, standalone RDKit PROTAC stereochemistry & `BasN_pH7.4` validation |
| **Figures** | `make_ret_figures.py`, `figures/fig1_ret_depmap_codependency.png`, `figures/fig2_ret_transcriptomics_cellgemma.png`, `figures/fig3_ret_faers_safety.png`, `figures/fig4_ret_structure_protac.png` | Publication-grade 300-DPI figures rendered deterministically from tracked CSV tables |
| **Metadata & CI** | `CITATION.cff`, `.gitignore`, `.github/workflows/ci.yml` | Citation metadata and automated Python syntax, portability, and deliverable checks |

---

## Reproduction

All scripts auto-populate a gitignored `.cache/` directory from public APIs (Open Targets GraphQL, Ensembl REST, Cellosaurus REST, NCBI GEO FTP, FDA FAERS QDE, NIH DailyMed REST, and RCSB PDB) and contain zero hardcoded local paths.

```bash
# 1. Create a Python 3.12 virtual environment and install dependencies
python3 -m venv .cache/venv
source .cache/venv/bin/activate
pip install numpy scipy pandas matplotlib statsmodels rdkit pymupdf markdown requests biopython xlrd openpyxl

# 2. Run Pillar 1–4 analytical pipelines (regenerates all tracked CSVs)
python3 depmap_ret_analysis.py
python3 geo_ret_rnaseq_audit.py
python3 faers_ret_analysis.py
python3 pdb_ret_structure_sasa.py
python3 validate_ret_protacs_rdkit.py

# 3. Regenerate all 4 300-DPI figures directly from tracked CSVs and compile the PDF
python3 make_ret_figures.py
python3 build_pdf.py
```

---

## Citation

If you use these analyses, tables, or reproducible scripts, please cite this repository via [`CITATION.cff`](CITATION.cff):

> Bailey JM. Functional Genomics Blindspots, Multi-Cohort Transcriptomics, Indication-Stratified Pharmacovigilance, and G810R/V804M-Compatible PROTAC Architecture for Oncogenic *RET*. 2026. Repository: https://github.com/jmbailey-bio/RET
