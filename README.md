# Functional Genomics Blindspots, Multi-Cohort Transcriptomics, Indication-Stratified Pharmacovigilance, and Structure-Guided PROTAC Design Hypotheses for Oncogenic *RET*

Not yet passed internal AI review.

**Author:** Jacob M. Bailey (Independent Researcher)  
**ORCID:** [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)  
**Target:** *RET* (`ENSG00000165731`; UniProt `P07949`; canonical `RET51` isoform `ENST00000355710`)  
**Date:** December 7, 2026  
**Preprint:** [RET_Translational_Pharmacology_Preprint.pdf](RET_Translational_Pharmacology_Preprint.pdf) ([Markdown source](RET_Translational_Pharmacology_Preprint.md)) | **DOI:** [10.5281/zenodo.24921263](https://doi.org/10.5281/zenodo.24921263)  
**License:** CC-BY-4.0

---

## Executive Summary

This repository contains all reproducible Python pipelines, primary-source analytical CSV tables, archived zero-shot `CellGemma` perturbation outputs, 300-DPI publication figures, and the compiled preprint for a multi-modal translational pharmacology investigation of oncogenic *RET* across six primary data resources:

1. **Dual DepMap CRISPR Blindspot & 2D-Normoxia E3-Ligase Asymmetry (`Open Targets Platform 26.09` / `DepMap 2026Q1`, N = 1,208 unique models; `Broad DepMap 24Q4`):**
   - Canonical *RET*-fusion (`LC-2/ad` `ACH-002157` unscreened; `TPC-1` absent; 0 exact *RET* kinase fusions among 1,115 screened models with `24Q4` filtered fusion rows) and MTC *RET*-mutant (`TT` `ACH-001321` `p.C634W` unscreened; `MZ-CRC-1` `CVCL_A656` `p.M918T` absent) models are absent from the screened cohort. All 11 screened thyroid models are Cellosaurus-clean non-MTC (`BRAF`/`RAS`/`TP53`-driven).
   - **13/13 (100.0%) physical Broad/Sanger DepMap sgRNA protospacers across 11 library rows** (`4/4` Avana exons 1–3, `4/4` Humagne across 2 dual-guide constructs exons 4/5/7/10, `5/5` KY exons 2–7) cut strictly upstream (−2,913 to −39,302 bp) of the canonical exon-12 fusion breakpoint (`chr10:43,116,584`, `RET51` `ENST00000355710`). This guide blindspot applies specifically to rearranged *RET* fusions (exons 1–11 deleted), whereas MTC omission reflects model coverage alone.
   - Across *RET*-relevant lineages in 2D normoxic screens, `CRBN` is 0.00% essential (0.17% pan-cancer) whereas `VHL` is 72.73%–90.91% essential (76.99% pan-cancer; paired Wilcoxon p = 3.25 × 10⁻¹⁹⁵)—explicitly caveated for the 2D-normoxia `VHL`/HIF1α CRISPR artifact and BBB trade-offs.

2. **Five-Cohort Human *RET*-Fusion Bulk RNA-Seq (57 Unique Profiles; 6 GEO Accessions; 10 Contrasts; 4 Parental Lines) & Archived Zero-Shot `CellGemma` Audit:**
   - Re-analysis of `GSE261830` (`PMID: 39495173`, Katayama Y & Yamada T), `GSE168526` (`PMID: 33795352`), `GSE211371` (`PMID: 36990046`), `GSE199021`/`GSE199018` (`PMID: 35510953`), and `GSE98030` (`PMID: 28500237`) resolves acute `RET`/MAPK collapse across the 6 responsive acute contrasts (`DUSP6` −0.59 to −3.54, `ETV4` −0.56 to −2.94; refractory `CUTO32` +0.13/+0.12), mitotic/lipogenic suppression (`MKI67`, `AURKA/B`, `FASN`, `SCD`, `LDLR`, `GDF15` −2.54), and adaptive `ERBB3` (+0.61 to +3.88), `CCN1` (+0.63 to +2.53; −0.46 at 6 h), `EGFR`, and `AXL` shifts.
   - Benchmarking five archived zero-shot `CellGemma` e4b runs (`cellgemma_ret_predictions.json`) exposes severe prompt-token divergence: `"selpercatinib"` (31.18%, 29/93, 61 `+RPL/RPS` calls with `LC-2/ad` median −0.148, 0/10 MAPK recall) and `"pralsetinib"` (36.62%–36.90% at 24–48 h) fail below chance, whereas `"RET PROTAC degrader"` reaches 96.52% (222/230) on `LC-2/ad` largely via a generic cell-cycle-arrest attractor (54.9% [139/253] codified cell-cycle/replication DOWN, 2/10 MAPK, collapsing to 63.10% at 6 h, and predicting 8/8 p53 targets UP when 5/8 decreased in `LC-2/ad` at 48 h while 3/8 increased; matched-gene concordance on the 8 shared nominal DEGs is 8/8 vs. 6/8).

3. **27-Quarter Primary-Source FDA FAERS (`2020Q1–2026Q3`, N = 9,779,939 Unique Latest-Version Reports), Strictly Disjoint Contrasts & Verbatim Oct–Dec 2026 DailyMed Labels:**
   - Mutually disjoint `NSCLC_Only` (N = 70,131) and `Thyroid_MTC_Only` (N = 7,365; enclosing `MTC_Only` N = 491) cohorts resolve orthogonal selective-TKI profiles:
     - **Selpercatinib (`RETEVMO`, Dec 3, 2026 label, No Boxed Warning) > Pralsetinib:** strict chylothorax (Global ROR 129.11, q = 2.63 × 10⁻¹⁶; `NSCLC_Only` ROR 20.84, q = 2.86 × 10⁻⁵ vs. pralsetinib 1/353 [0.28%, NS]; Global H2H OR 6.53, q = 0.011), hepatotoxicity (`NSCLC_Only` OR 4.06, q = 1.02 × 10⁻¹⁰; `Thyroid_MTC` OR 6.09), hypersensitivity (`NSCLC_Only` OR 17.66, q = 4.72 × 10⁻⁸), and strict QTc/TdP (Global OR 9.94, q = 3.94 × 10⁻⁷; `NSCLC_Only` selp 9/361 vs. pral 2/353 [0.57%, NS]; `Thyroid_MTC` pral 0/368).
     - **Pralsetinib (`GAVRETO`, Rigel Pharmaceuticals, Nov 23, 2026 label — updated Boxed Warning for `SERIOUS INFECTIONS, INCLUDING OPPORTUNISTIC INFECTIONS` & MTC withdrawal) > Selpercatinib:** infection PTs (`NSCLC_Only` 12.75% vs. 3.05%, OR 4.65, q = 1.90 × 10⁻⁶, 24.4% all-cause death), cytopenias (21.81% vs. 11.63%, OR 2.12, q = 3.80 × 10⁻⁴), and ILD/pneumonitis (9.92% vs. 2.22%, OR 4.86, q = 1.84 × 10⁻⁵).
     - **Vandetanib (`CAPRELSA`, Nov 4, 2026 QTc/TdP Boxed Warning) > Selpercatinib in `MTC_Only`:** QTc/TdP 18.03% vs. 3.36% (OR 6.33, q = 0.00163).
   - **Co-reporting DDI audit (caveated for `PS+SS` ascertainment bias & sparse `THER` dates):** `Selp + ICI` (`PS+SS`) shows hypersensitivity OR 14.90 globally (0/15 deaths; 1/15 complete `THER` dates), OR 11.41 in `NSCLC_Only` (0/14 deaths; 0/14 complete dates), and hepatotoxicity OR 4.80 (**8/20 [40.0%] all-cause report deaths**), vs. 0/18 for `Pral + ICI`. `Selp + QTc co-medications` shows OR 16.96 (All) and OR 19.57 excluding Class IA/IC/III antiarrhythmics. Statin negative controls are null.

4. **14-Structure Human RET Kinase Atlas (1.64–2.75 Å, `Cα` RMSD 0.43–2.07 Å) & Standalone RDKit PROTAC Design Hypotheses:**
   - Kabsch alignment (retaining modified polymer `PTR 900/905/928`) quantifies `2IVU` vandetanib clash with `6I83` `Met804` (1.37 Å), wrap-around `7JU6`/`7JU5` `Met804` clearance (4.63–4.99 Å) with linear `G810R`-ray clash (`7JU6` 1.87 Å, `7JU5` 2.81 Å; `7DU8` selpercatinib replicate 1.78 Å), and `1.64 Å` `7DUA` (`TAS-C1`/`HJ0`, WT RET) clearance of the virtual `G810 Cβ` proxy (4.02 Å from `N14`; terminal 5.65 Å ray point at 6.33 Å; `C11` bond-based exit narrows 3.45 → 1.42 Å at `Phe735`; 11–13 anchor-referenced accessible lysines).
   - Standalone RDKit validation (10/10 mandatory positive/negative unit tests, chirality-aware graph linker lengths, pKa-attenuated `BasN = 0` for vepafestinib's propargyl-morpholine, and 3-butynamide allene rejection) defines six **predicted peripherally restricted (BBB-excluded)** starting hypotheses, led by allene-free `4-pentynamide` **`RET-PROTAC-5`** (`7DUA`/Vepa `C11` → CRBN: MW 815.89 Da, cLogP 2.56, TPSA 211.39 Å², HBD 3, Rot 11, `InChIKey: FSDLEQRAESFNRL-HKBQPEDESA-N`) and VHL pair **`RET-PROTAC-6`** (`7DUA`/Vepa `C11` → VHL: MW 890.08 Da, cLogP 5.09, TPSA 215.92 Å², `InChIKey: BLKUIZLWXNRTFS-BPASPBFNSA-N`), benchmarked against 2024–2026 published RET degraders (`PMID: 40823490`, `39731581`, `39772547`, `39437163`, `42161102`).

---

## Repository Contents

| Category | Files | Description |
| :--- | :--- | :--- |
| **Preprint** | `RET_Translational_Pharmacology_Preprint.md`, `RET_Translational_Pharmacology_Preprint.pdf`, `build_pdf.py` | Complete manuscript (6 tables, 4 embedded 300-DPI figures, 50 verified references) and Chrome-headless HTML→PDF compiler with automated HTTPS link hygiene verification |
| **Pillar 1 (DepMap)** | `depmap_ret_analysis.py`, `depmap_ret_codependencies.csv`, `depmap_ret_sgrna_audit.csv`, `depmap_ret_lineage_summary.csv`, `depmap_ret_models_summary.csv` | Open Targets `26.09` (`DepMap 2026Q1`, N = 1,208), DepMap `24Q4` metadata & 13/13 physical guides, Ensembl `RET51` exon-12 coordinates, Cellosaurus curation (`MZ-CRC-1` `CVCL_A656`) |
| **Pillar 2 (RNA-Seq & `CellGemma`)** | `geo_ret_rnaseq_audit.py`, `cellgemma_ret_predictions.json`, `geo_ret_rnaseq_summary.csv`, `cellgemma_ret_concordance_audit.csv`, `geo_ret_cohort_metadata.csv` | Five human *RET*-fusion GEO bulk RNA-seq studies (57 unique profiles, 10 contrasts) and directional concordance audit across 5 archived `CellGemma` e4b runs |
| **Pillar 3 (FDA FAERS & Labels)** | `faers_ret_analysis.py`, `faers_ret_disproportionality.csv`, `faers_ret_head_to_head.csv`, `faers_ret_ddi_summary.csv`, `faers_ret_cohort_demographics.csv`, `faers_ret_temporal_trends.csv`, `faers_ret_label_audit.csv` | 27-quarter (`2020Q1–2026Q3`) deduplicated FDA FAERS ASCII pipeline (N = 9,779,939), mutually disjoint strata, disjoint DDIs, Oct–Dec 2026 DailyMed XML audit |
| **Pillar 4 (Structure & PROTACs)** | `pdb_ret_structure_sasa.py`, `ret_pdb_sasa_summary.csv`, `ret_pdb_exit_vectors.csv`, `ret_pdb_lysines.csv`, `validate_ret_protacs_rdkit.py`, `ret_protac_candidates.csv` | 14-structure Kabsch superposition, 160-point Shrake–Rupley SASA, centroid & bond-ray exit vectors, anchor-referenced lysine map, and 10-test RDKit validation |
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

> Bailey JM. Functional Genomics Blindspots, Multi-Cohort Transcriptomics, Indication-Stratified Pharmacovigilance, and Structure-Guided PROTAC Design Hypotheses for Oncogenic *RET*. *Zenodo*. 2026. DOI: https://doi.org/10.5281/zenodo.24921263 | Repository: https://github.com/jmbailey-bio/RET
