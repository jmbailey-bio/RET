#!/usr/bin/env python3
"""Standalone RDKit Cheminformatics Validation, Explicit CIP Stereochemistry Audit,
pKa-Attenuated Basic Amine (BasN at pH 7.4) & Basic-Lipophilic Risk Flagging, CNS/BBB MPO
Exclusion Audit, Chemical Stability (Hemiaminal / Anhydride / 3-Butynamide Allene Liability) /
PAINS / Brenk Filtering, Graph-Computed Linker Shortest-Path Verification, and Mandatory
10-Test Positive/Negative-Control Unit-Test Suite for Clinical RET Inhibitors and Six
Crystal-Anchored RET PROTAC Blueprints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, QED, rdMolDescriptors

BASE_DIR = Path(__file__).resolve().parent

# Independent expected clinical reference molecules (stereochemistry verified via RCSB CCD & PubChem).
# Stereochemical representation provenance:
#   - Selpercatinib: RCSB CCD Q6G specifies explicit meso 3,6-diazabicyclo[3.1.1]heptane bridgeheads
#     (InChIKey XIIOFHFUYBLOLW-ZRZAMGCNSA-N); default PubChem flat-bridge record is XIIOFHFUYBLOLW-UHFFFAOYSA-N.
#   - Pralsetinib: RCSB CCD Q4J & GAVRETO SPL specify cis-1,4-cyclohexane + (S)-alpha-methyl center
#     (InChIKey GBLBJPZSROAGMF-BATDWUPUSA-N; RDKit reports 3 stereocenters S,r,S including pseudoasymmetry);
#     default PubChem record is GBLBJPZSROAGMF-SIYOEGHHSA-N.
#   - Vepafestinib: propargyl-morpholine (C#CCN3CCOCC3) has inductive beta-O + beta-alkyne attenuation
#     (pKa ~5.4-5.7, >98% neutral at pH 7.4 -> BasN (pH 7.4) = 0, pka_attenuated_amine_n = 1).
CLINICAL_REFERENCES: list[dict[str, Any]] = [
    {
        "id": "REF-Selpercatinib",
        "name": "Selpercatinib (RETEVMO)",
        "class": "Selective RET TKI (Wrap-around)",
        "pdb_ref": "7JU6 (Q6G)",
        "smiles": "CC(C)(COc1cc(c2c(cnn2c1)C#N)c3ccc(nc3)N4C[C@H]5C[C@@H](C4)N5Cc6ccc(nc6)OC)O",
        "expected_inchikey": "XIIOFHFUYBLOLW-ZRZAMGCNSA-N",
        "expected_stereo_centers": 2,
        "expected_basn": 1,
    },
    {
        "id": "REF-Pralsetinib",
        "name": "Pralsetinib (GAVRETO)",
        "class": "Selective RET TKI (Wrap-around)",
        "pdb_ref": "7JU5 (Q4J)",
        "smiles": "Cc1cc(Nc2cc(C)nc([C@H]3CC[C@@](OC)(C(=O)N[C@@H](C)c4ccc(-n5cc(F)cn5)nc4)CC3)n2)[nH]n1",
        "expected_inchikey": "GBLBJPZSROAGMF-BATDWUPUSA-N",
        "expected_stereo_centers": 3,  # (1s,4S)-cis-1,4-cyclohexane (pseudoasymmetric r) + (S) alpha-methyl
        "expected_basn": 0,
    },
    {
        "id": "REF-Vepafestinib",
        "name": "Vepafestinib (TAS0953/HM06)",
        "class": "Next-Gen G810R/V804M RET TKI",
        "pdb_ref": "7DUA core (HJ0)",
        "smiles": "COCc1ccc(NC(=O)c2c(C#CCN3CCOCC3)n(C3(C)CC3)c3ncnc(N)c23)cc1",
        "expected_inchikey": "SFXVRNLGOSAWIV-UHFFFAOYSA-N",
        "expected_stereo_centers": 0,
        "expected_basn": 0,  # propargyl-morpholine pKa ~5.4-5.7 (>98% unprotonated/neutral at pH 7.4)
    },
    {
        "id": "REF-Zeteletinib",
        "name": "Zeteletinib (BOS172738)",
        "class": "Next-Gen Selective RET TKI",
        "pdb_ref": "Homology",
        "smiles": "COc1cc2ncc(-c3ccc(CC(=O)Nc4cc(C(C)(C)C(F)(F)F)no4)cn3)cc2cc1OC",
        "expected_inchikey": "KOLQINCWMXQEOF-UHFFFAOYSA-N",
        "expected_stereo_centers": 0,
        "expected_basn": 0,
    },
    {
        "id": "REF-Vandetanib",
        "name": "Vandetanib (CAPRELSA)",
        "class": "Multi-Kinase RET/VEGFR2 TKI",
        "pdb_ref": "2IVU (ZD6)",
        "smiles": "CN1CCC(CC1)COc2cc3c(cc2OC)c(ncn3)Nc4ccc(cc4F)Br",
        "expected_inchikey": "UHTHHESEBZOYNR-UHFFFAOYSA-N",
        "expected_stereo_centers": 0,
        "expected_basn": 1,
    },
    {
        "id": "REF-Cabozantinib",
        "name": "Cabozantinib (COMETRIQ)",
        "class": "Multi-Kinase RET/MET/VEGFR2 TKI",
        "pdb_ref": "Homology (DFG-out)",
        "smiles": "COc1cc2nccc(Oc3ccc(NC(=O)C4(C(=O)Nc5ccc(F)cc5)CC4)cc3)c2cc1OC",
        "expected_inchikey": "ONIQOQHATWINJY-UHFFFAOYSA-N",
        "expected_stereo_centers": 0,
        "expected_basn": 0,
    },
    {
        "id": "REF-Lenvatinib",
        "name": "Lenvatinib (LENVIMA)",
        "class": "Multi-Kinase VEGFR/RET TKI",
        "pdb_ref": "Homology (DFG-out)",
        "smiles": "COc1cc2nccc(Oc3ccc(NC(=O)NC4CC4)c(Cl)c3)c2cc1C(N)=O",
        "expected_inchikey": "WOSKHXYHFSIKNG-UHFFFAOYSA-N",
        "expected_stereo_centers": 0,
        "expected_basn": 0,
    },
]

# Chirality-verified warhead & E3 recruiter fragment templates for graph-computed linker-length validation.
# Endpoint convention:
#   - Series A (7JU6 Selpercatinib): retained phenolic ether OAF (atom 0; replaces distal -CH2-C(Me)2-OH tail)
#   - Series B (7JU5 Pralsetinib): retained cyclohexane ether OAU (atom 0; replaces methoxy methyl CAV)
#   - Series C (7DUA/Vepafestinib): pyrrole C6 carbon corresponding to HJ0 C11 (atom 0)
#   - CRBN recruiter: substituted aromatic C4 of (S)-lenalidomide (atom 1; atom 0 is linker O4 ether)
#   - VHL recruiter: recruiter amide N of (2S,4R)-VH032 tert-leucine (atom 0)
WARHEAD_FRAGMENTS: dict[str, tuple[Chem.Mol, int, str]] = {
    "SELP_7JU6_OAF": (
        Chem.MolFromSmiles("Oc1cc(-c2ccc(N3C[C@H]4C[C@@H](C3)N4Cc3ccc(OC)nc3)nc2)c2c(C#N)cnn2c1"),
        0,
        "Q6G OAF (2.01 A^2; replaces CAE/OAC tail)",
    ),
    "PRAL_7JU5_OAU": (
        Chem.MolFromSmiles("O[C@]1(C(=O)N[C@@H](C)c2ccc(-n3cc(F)cn3)nc2)CC[C@@H](c2nc(C)cc(Nc3cc(C)n[nH]3)n2)CC1"),
        0,
        "Q4J OAU (6.70 A^2; replaces CAV methoxy)",
    ),
    "VEPA_7DUA_C11": (
        Chem.MolFromSmiles("c1n(C2(C)CC2)c2ncnc(N)c2c1C(=O)Nc1ccc(COC)cc1"),
        0,
        "HJ0 C11/C6 (4.53 A^2; vepafestinib C6-alkyne)",
    ),
}

E3_FRAGMENTS: dict[str, tuple[Chem.Mol, int, bool]] = {
    "CRBN_S_LENA": (
        Chem.MolFromSmiles("Oc1cccc2c1CN([C@H]1CCC(=O)NC1=O)C2=O"),
        1,  # C4 aromatic anchor; atom 0 (O4) belongs to the linker
        True,
    ),
    "VHL_2S4R_VH032": (
        Chem.MolFromSmiles("N[C@H](C(=O)N1C[C@H](O)C[C@H]1C(=O)N[C@@H](C)c1ccc(-c2scnc2C)cc1)C(C)(C)C"),
        0,  # amide N anchor
        False,
    ),
}

# Six Crystal-Anchored RET PROTAC Blueprints (peripherally restricted extracranial/MTC starting topologies;
# MW > 815 Da and TPSA > 208 A^2 imply BBB exclusion in CNS-metastatic RET+ NSCLC).
# Note: RET-PROTAC-5 upgraded from 3-butynamide to stable 4-pentynamide (C#CCCC(=O)N) to eliminate
# physiological-pH prototropic allene-isomerization Michael-acceptor liability!
PROTAC_CANDIDATES: list[dict[str, Any]] = [
    {
        "id": "RET-PROTAC-1",
        "name": "Selp-7JU6-OAF-Pipz-CRBN",
        "series": "Series A (7JU6 Wrap-Around)",
        "warhead_key": "SELP_7JU6_OAF",
        "e3_key": "CRBN_S_LENA",
        "warhead_pdb": "7JU6 (Q6G OAF 2.01 A^2, replaces OAC/CAE tail)",
        "e3_ligase": "CRBN (0.0% 2D DepMap essential)",
        "resistance_coverage": "Hypothesized WT/V804M/M918T (untested; G810R-clashing parent)",
        "linker_desc": "Oxy-acetyl-piperazide-acetyl to (S)-lenalidomide",
        "smiles": (
            "COc1ccc(CN2[C@H]3C[C@@H]2CN(c2ccc(c4cc(OCC(=O)N5CCN(C(=O)COc6cccc7c6CN([C@H]6CCC(=O)NC6=O)C7=O)CC5)cn5ncc(C#N)c45)cn2)C3)cn1"
        ),
    },
    {
        "id": "RET-PROTAC-2",
        "name": "Selp-7JU6-OAF-PEG1-VHL",
        "series": "Series A (7JU6 Wrap-Around + VHL)",
        "warhead_key": "SELP_7JU6_OAF",
        "e3_key": "VHL_2S4R_VH032",
        "warhead_pdb": "7JU6 (Q6G OAF 2.01 A^2, replaces OAC/CAE tail)",
        "e3_ligase": "VHL (2D normoxia essential; HIF1a caveated)",
        "resistance_coverage": "Hypothesized WT/V804M/M918T (untested; VHL pair)",
        "linker_desc": "PEG1-acetyl (2-ethoxyacetyl) amide to (2S,4R)-VH032",
        "smiles": (
            "COc1ccc(CN2[C@H]3C[C@@H]2CN(c2ccc(c4cc(OCCOCC(=O)N[C@H](C(=O)N5C[C@H](O)C[C@H]5C(=O)N[C@@H](C)c5ccc(-c6scnc6C)cc5)C(C)(C)C)cn5ncc(C#N)c45)cn2)C3)cn1"
        ),
    },
    {
        "id": "RET-PROTAC-3",
        "name": "Pral-7JU5-OAU-Pipz-CRBN",
        "series": "Series B (7JU5 Wrap-Around / BasN=0)",
        "warhead_key": "PRAL_7JU5_OAU",
        "e3_key": "CRBN_S_LENA",
        "warhead_pdb": "7JU5 (Q4J OAU 6.70 A^2, replaces CAV methoxy)",
        "e3_ligase": "CRBN (0.0% 2D DepMap essential)",
        "resistance_coverage": "Hypothesized WT/V804M/M918T (untested; BasN=0)",
        "linker_desc": "Oxy-acetyl-piperazide-acetyl to (S)-lenalidomide (BasN=0)",
        "smiles": (
            "Cc1cc(Nc2cc(C)nc([C@H]3CC[C@@](OCC(=O)N4CCN(C(=O)COc5cccc6c5CN([C@H]5CCC(=O)NC5=O)C6=O)CC4)(C(=O)N[C@@H](C)c4ccc(-n5cc(F)cn5)nc4)CC3)n2)[nH]n1"
        ),
    },
    {
        "id": "RET-PROTAC-4",
        "name": "Pral-7JU5-OAU-PEG1-VHL",
        "series": "Series B (7JU5 Wrap-Around / BasN=0 + VHL)",
        "warhead_key": "PRAL_7JU5_OAU",
        "e3_key": "VHL_2S4R_VH032",
        "warhead_pdb": "7JU5 (Q4J OAU 6.70 A^2, replaces CAV methoxy)",
        "e3_ligase": "VHL (2D normoxia essential; HIF1a caveated)",
        "resistance_coverage": "Hypothesized WT/V804M/M918T (untested; BasN=0 + VHL)",
        "linker_desc": "PEG1-acetyl (2-ethoxyacetyl) amide to (2S,4R)-VH032 (BasN=0)",
        "smiles": (
            "Cc1cc(Nc2cc(C)nc([C@H]3CC[C@@](OCCOCC(=O)N[C@H](C(=O)N4C[C@H](O)C[C@H]4C(=O)N[C@@H](C)c4ccc(-c5scnc5C)cc4)C(C)(C)C)(C(=O)N[C@@H](C)c4ccc(-n5cc(F)cn5)nc4)CC3)n2)[nH]n1"
        ),
    },
    {
        "id": "RET-PROTAC-5",
        "name": "Vepa-7DUA-C6Pentyn-CRBN",
        "series": "Series C (7DUA/Vepafestinib C6-Alkyne Hypothesis)",
        "warhead_key": "VEPA_7DUA_C11",
        "e3_key": "CRBN_S_LENA",
        "warhead_pdb": "7DUA/Vepa (HJ0 C11 4.53 A^2; 4.02 A to virtual G810 CB)",
        "e3_ligase": "CRBN (0.0% 2D DepMap essential)",
        "resistance_coverage": "Hypothesized WT/G810R/V804M (from parent vepafestinib; untested)",
        "linker_desc": "4-Pentynamide-piperazide-oxyacetyl to (S)-lenalidomide (allene-free, BasN=0)",
        "smiles": (
            "COCc1ccc(NC(=O)c2c(C#CCCC(=O)N3CCN(C(=O)COc4cccc5c4CN([C@H]4CCC(=O)NC4=O)C5=O)CC3)n(C3(C)CC3)c3ncnc(N)c23)cc1"
        ),
    },
    {
        "id": "RET-PROTAC-6",
        "name": "Vepa-7DUA-C6Propargyl-VHL",
        "series": "Series C (7DUA/Vepafestinib C6-Alkyne + VHL)",
        "warhead_key": "VEPA_7DUA_C11",
        "e3_key": "VHL_2S4R_VH032",
        "warhead_pdb": "7DUA/Vepa (HJ0 C11 4.53 A^2; 4.02 A to virtual G810 CB)",
        "e3_ligase": "VHL (2D normoxia essential; HIF1a caveated)",
        "resistance_coverage": "Hypothesized WT/G810R/V804M (from parent vepafestinib; VHL pair)",
        "linker_desc": "Propargyl-oxy-acetyl amide to (2S,4R)-VH032 (allene-free, BasN=0)",
        "smiles": (
            "COCc1ccc(NC(=O)c2c(C#CCOCC(=O)N[C@H](C(=O)N3C[C@H](O)C[C@H]3C(=O)N[C@@H](C)c3ccc(-c4scnc4C)cc3)C(C)(C)C)n(C3(C)CC3)c3ncnc(N)c23)cc1"
        ),
    },
]

# SMARTS patterns for stability & pKa-attenuated basic aliphatic amine counting
BASIC_AMINE_BASE_SMARTS = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NC=S);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]")
HEMIAMINAL_SMARTS = Chem.MolFromSmarts("[#7;X3;!a]-[CH2,CH1;X4]-[OX2;!a]")
ANHYDRIDE_SMARTS = Chem.MolFromSmarts("C(=O)OC(=O)")
# 3-Butynamide / beta,gamma-alkynamide (C#C-CH2-C(=O)N) prone to physiological-pH allene-amide Michael isomerization
BUTYNAMIDE_ALLENE_SMARTS = Chem.MolFromSmarts("[CX2]#[CX2]-[CH2]-C(=O)[#7]")


def build_filter_catalogs() -> tuple[FilterCatalog.FilterCatalog, FilterCatalog.FilterCatalog]:
    pains_p = FilterCatalog.FilterCatalogParams()
    pains_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_p = FilterCatalog.FilterCatalogParams()
    brenk_p.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(pains_p), FilterCatalog.FilterCatalog(brenk_p)


PAINS_CAT, BRENK_CAT = build_filter_catalogs()


def count_basic_amines_ph74(mol: Chem.Mol) -> tuple[int, int]:
    """Count basic aliphatic amines substantially protonated at physiological pH 7.4 (BasN at pH 7.4).
    Explicitly accounts for inductive pKa attenuation:
      - >=2 beta-F atoms OR (>=1 beta-F with beta-O morpholine) OR tertiary beta-fluoroamine -> attenuated
      - propargyl-morpholine (beta-O morpholine + beta-alkyne, e.g., vepafestinib: pKa ~5.4-5.7, >98% neutral at pH 7.4) -> attenuated
    Returns (basn_ph74, pka_attenuated_amine_count).
    """
    cand_matches = mol.GetSubstructMatches(BASIC_AMINE_BASE_SMARTS)
    basn = 0
    attenuated = 0
    for (n_idx,) in cand_matches:
        atom = mol.GetAtomWithIdx(n_idx)
        beta_f = 0
        beta_o = 0
        beta_alkyne = 0
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() == 6 and nbr.GetHybridization() == Chem.rdchem.HybridizationType.SP3:
                for nbr2 in nbr.GetNeighbors():
                    if nbr2.GetIdx() == n_idx:
                        continue
                    if nbr2.GetAtomicNum() == 9:
                        beta_f += 1
                    elif nbr2.GetAtomicNum() == 8:
                        beta_o += 1
                    elif nbr2.GetAtomicNum() == 6 and nbr2.GetHybridization() == Chem.rdchem.HybridizationType.SP:
                        beta_alkyne += 1
                    elif nbr2.GetAtomicNum() == 6 and nbr2.GetHybridization() == Chem.rdchem.HybridizationType.SP3:
                        for nbr3 in nbr2.GetNeighbors():
                            if nbr3.GetIdx() == nbr.GetIdx():
                                continue
                            if nbr3.GetAtomicNum() == 9:
                                beta_f += 1
                            elif nbr3.GetAtomicNum() == 8:
                                beta_o += 1
        if beta_f >= 2 or (beta_f >= 1 and beta_o >= 1) or (beta_o >= 1 and beta_alkyne >= 1):
            attenuated += 1
        elif beta_f >= 1:
            if atom.GetTotalNumHs() == 0:
                attenuated += 1
            else:
                basn += 1
        else:
            basn += 1
    return basn, attenuated


def compute_graph_linker_metrics(
    mol: Chem.Mol,
    warhead_frag: Chem.Mol,
    warhead_anchor_idx: int,
    e3_frag: Chem.Mol,
    e3_anchor_idx: int,
    e3_drop_atom0_from_core: bool = False,
) -> tuple[int, int]:
    """Compute exact shortest-path intervening heavy-atom count AND total linker heavy-atom count
    directly from the RDKit molecular graph using chirality-aware substructure matching (uniquify=False).
    """
    wm = mol.GetSubstructMatches(warhead_frag, useChirality=True, uniquify=False)
    em = mol.GetSubstructMatches(e3_frag, useChirality=True, uniquify=False)
    if not wm:
        raise ValueError("Chirality-aware warhead substructure match failed")
    if not em:
        raise ValueError("Chirality-aware E3 recruiter substructure match failed")

    best_path_len: int | None = None
    best_total_linker: int | None = None
    for w_hit in wm:
        w_set = set(w_hit)
        w_anc = w_hit[warhead_anchor_idx]
        for e_hit in em:
            e_set = set(e_hit) - ({e_hit[0]} if e3_drop_atom0_from_core else set())
            if w_set & e_set:
                continue
            e_anc = e_hit[e3_anchor_idx]
            path = Chem.rdmolops.GetShortestPath(mol, w_anc, e_anc)
            intervening = len(path) - 2
            total_linker = mol.GetNumHeavyAtoms() - len(w_set) - len(e_set)
            if best_path_len is None or intervening < best_path_len:
                best_path_len = intervening
                best_total_linker = total_linker
    if best_path_len is None or best_total_linker is None:
        raise ValueError("Warhead and E3 recruiter substructures overlapped (no disjoint linker)")
    return best_path_len, best_total_linker


def format_cip_clean(chiral_centers: list[tuple[int, str]]) -> str:
    """Format CIP stereochemistry cleanly without leaking internal RDKit atom indices."""
    if not chiral_centers:
        return "Achiral"
    return ",".join(cip for _, cip in chiral_centers)


def analyze_molecule(
    smiles: str,
    mol_id: str,
    require_assigned_stereo: bool = True,
    warhead_key: str | None = None,
    e3_key: str | None = None,
    min_shortest_path: int | None = None,
    min_total_linker: int | None = None,
) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"{mol_id}: Invalid SMILES failed RDKit sanitization")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    unassigned = [c for c in chiral_centers if c[1] == "?"]
    if require_assigned_stereo and unassigned:
        raise ValueError(f"{mol_id}: Unassigned chiral centers detected: {unassigned}")

    hemi_hits = len(mol.GetSubstructMatches(HEMIAMINAL_SMARTS))
    anh_hits = len(mol.GetSubstructMatches(ANHYDRIDE_SMARTS))
    allene_hits = len(mol.GetSubstructMatches(BUTYNAMIDE_ALLENE_SMARTS))
    if hemi_hits > 0:
        raise ValueError(f"{mol_id}: Unstable hemiaminal motif detected ({hemi_hits})")
    if anh_hits > 0:
        raise ValueError(f"{mol_id}: Unstable anhydride motif detected ({anh_hits})")
    if allene_hits > 0:
        raise ValueError(f"{mol_id}: 3-Butynamide allene-isomerization liability detected ({allene_hits})")

    sp_linker = 0
    tot_linker = 0
    if warhead_key and e3_key:
        wf, wi, _ = WARHEAD_FRAGMENTS[warhead_key]
        ef, ei, edrop = E3_FRAGMENTS[e3_key]
        sp_linker, tot_linker = compute_graph_linker_metrics(mol, wf, wi, ef, ei, edrop)
        if min_shortest_path is not None and sp_linker < min_shortest_path:
            raise ValueError(
                f"{mol_id}: Graph shortest-path linker too short ({sp_linker} < {min_shortest_path} intervening heavy atoms)"
            )
        if min_total_linker is not None and tot_linker < min_total_linker:
            raise ValueError(
                f"{mol_id}: Total linker heavy atoms too few ({tot_linker} < {min_total_linker})"
            )

    basn, pka_att = count_basic_amines_ph74(mol)
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_val = float(QED.qed(mol))
    can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    inchikey = Chem.MolToInchiKey(mol)

    pains_entries = [m.GetDescription() for m in PAINS_CAT.GetMatches(mol)]
    brenk_entries = [m.GetDescription() for m in BRENK_CAT.GetMatches(mol)]

    # Physicochemical basic-amine + lipophilicity motif flag (descriptive; non-basic hERG blockade is NOT excluded)
    if basn == 0:
        herg_tier = "Neutral (BasN=0; non-basic hERG not excluded)"
    elif basn == 1 and clogp < 4.5:
        herg_tier = "Moderate basic-lipophilic (BasN=1, cLogP<4.5)"
    else:
        herg_tier = "Elevated basic-lipophilic (BasN>=1, cLogP>=4.5)"

    # Explicit CNS/BBB penetration flag (classic CNS MPO boundary: MW <= 500, TPSA <= 90-120, HBD <= 2)
    if mw > 600 or tpsa > 140 or hbd > 3:
        cns_flag = "BBB-Excluded (Peripheral / Extracranial)"
    elif tpsa <= 115 and hbd <= 2 and mw <= 535:
        cns_flag = "CNS-Compatible TKI Range"
    else:
        cns_flag = "Borderline CNS Penetration"

    return {
        "canonical_smiles": can_smi,
        "inchikey": inchikey,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "fsp3": round(fsp3, 3),
        "qed": round(qed_val, 3),
        "basn_ph74": basn,
        "pka_attenuated_amine_n": pka_att,
        "linker_shortest_path_atoms": sp_linker,
        "linker_total_heavy_atoms": tot_linker,
        "chiral_centers_n": len(chiral_centers),
        "unassigned_stereo_n": len(unassigned),
        "cip_summary": format_cip_clean(chiral_centers),
        "cip_labels": ";".join(f"{idx}:{cip}" for idx, cip in chiral_centers) if chiral_centers else "Achiral",
        "hemiaminal_n": hemi_hits,
        "anhydride_n": anh_hits,
        "butynamide_allene_n": allene_hits,
        "pains_alerts": "; ".join(pains_entries) if pains_entries else "None",
        "brenk_alerts": "; ".join(brenk_entries) if brenk_entries else "None",
        "herg_qtc_tier": herg_tier,
        "cns_bbb_flag": cns_flag,
    }


def run_negative_control_unit_tests() -> list[dict[str, str]]:
    """Execute 10 mandatory positive & negative control RDKit unit tests."""
    results = []

    # Test 1 (Negative Control): Unassigned stereocenter must raise ValueError
    try:
        analyze_molecule("CC(O)c1ccccc1", "NEG-UnassignedStereo", require_assigned_stereo=True)
        raise AssertionError("Failed to reject unassigned stereocenter!")
    except ValueError:
        results.append({"test": "NC1_reject_unassigned_stereocenter", "status": "PASS"})

    # Test 2 (Negative Control): Unstable hemiaminal (N-CH2-O) must raise ValueError
    try:
        analyze_molecule("CN(C)COC", "NEG-Hemiaminal", require_assigned_stereo=False)
        raise AssertionError("Failed to reject hemiaminal!")
    except ValueError:
        results.append({"test": "NC2_reject_hemiaminal_N_CH2_O", "status": "PASS"})

    # Test 3 (Negative Control): Unstable anhydride must raise ValueError
    try:
        analyze_molecule("CC(=O)OC(=O)C", "NEG-Anhydride", require_assigned_stereo=False)
        raise AssertionError("Failed to reject anhydride!")
    except ValueError:
        results.append({"test": "NC3_reject_anhydride", "status": "PASS"})

    # Test 4 (Negative Control): Graph-computed short 2-atom clash linker must raise ValueError
    short_protac = (
        "COc1ccc(CN2[C@H]3C[C@@H]2CN(c2ccc(c4cc(OCC(=O)N[C@H](C(=O)N5C[C@H](O)C[C@H]5C(=O)N[C@@H](C)c5ccc(-c6scnc6C)cc5)C(C)(C)C)cn5ncc(C#N)c45)cn2)C3)cn1"
    )
    try:
        analyze_molecule(
            short_protac,
            "NEG-ShortGraphLinker",
            require_assigned_stereo=True,
            warhead_key="SELP_7JU6_OAF",
            e3_key="VHL_2S4R_VH032",
            min_shortest_path=5,
            min_total_linker=6,
        )
        raise AssertionError("Failed to reject 2-intervening-atom clash linker via graph shortest path!")
    except ValueError:
        results.append({"test": "NC4_reject_short_2atom_graph_linker", "status": "PASS"})

    # Test 5 (Positive/Negative Pair): Beta-fluoroamine pKa attenuation check
    m_basic = Chem.MolFromSmiles("CCN(CC)CC")  # Triethylamine (pKa ~10.7 -> BasN = 1)
    m_bfluo = Chem.MolFromSmiles("FC(F)CN(CC)CC")  # Beta,beta-difluoro-triethylamine (pKa ~5.5 -> BasN = 0)
    b1, a1 = count_basic_amines_ph74(m_basic)
    b2, a2 = count_basic_amines_ph74(m_bfluo)
    assert (b1, a1) == (1, 0), f"Expected triethylamine (1,0), got {(b1, a1)}"
    assert (b2, a2) == (0, 1), f"Expected beta,beta-difluoroamine (0,1), got {(b2, a2)}"
    results.append({"test": "NC5_beta_fluoroamine_pKa_attenuation", "status": "PASS"})

    # Test 6 (Negative Control): PAINS alert detector must flag rhodanine/catechol
    pains_res = analyze_molecule("O=C1NC(=S)SC1=Cc1ccc(O)c(O)c1", "NEG-PAINS-Rhodanine", require_assigned_stereo=False)
    assert pains_res["pains_alerts"] != "None", "PAINS filter failed to detect rhodanine/catechol!"
    results.append({"test": "NC6_pains_filter_detects_rhodanine_catechol", "status": "PASS"})

    # Test 7 (Negative Control): True enantiomer/epimer InChIKey discrimination (flipping chiral center)
    pral_s = analyze_molecule(CLINICAL_REFERENCES[1]["smiles"], "CHK-Pral-S")
    # Flip (S) alpha-methyl to (R) alpha-methyl epimer
    pral_r_smi = CLINICAL_REFERENCES[1]["smiles"].replace("N[C@@H](C)", "N[C@H](C)")
    pral_r = analyze_molecule(pral_r_smi, "CHK-Pral-R-Epimer")
    assert pral_s["inchikey"] == CLINICAL_REFERENCES[1]["expected_inchikey"], "Pralsetinib InChIKey mismatch!"
    assert pral_s["inchikey"] != pral_r["inchikey"], "Failed to distinguish (S) vs (R) pralsetinib epimer!"
    # Also test (S) vs (R) lenalidomide enantiomer in RET-PROTAC-5
    p5_s = analyze_molecule(PROTAC_CANDIDATES[4]["smiles"], "CHK-P5-S")
    p5_r = analyze_molecule(PROTAC_CANDIDATES[4]["smiles"].replace("[C@H]4CCC(=O)NC4=O", "[C@@H]4CCC(=O)NC4=O"), "CHK-P5-R")
    assert p5_s["inchikey"] != p5_r["inchikey"], "Failed to distinguish (S) vs (R) lenalidomide PROTAC enantiomer!"
    results.append({"test": "NC7_enantiomer_epimer_inchikey_discrimination", "status": "PASS"})

    # Test 8 (Negative Control): Invalid chemical valence must raise ValueError
    try:
        analyze_molecule("C(C)(C)(C)(C)C", "NEG-PentavalentCarbon", require_assigned_stereo=False)
        raise AssertionError("Failed to reject pentavalent carbon!")
    except ValueError:
        results.append({"test": "NC8_reject_invalid_valence", "status": "PASS"})

    # Test 9 (Negative Control): 3-Butynamide allene-isomerization trap must raise ValueError
    try:
        analyze_molecule("c1ccccc1C#CCC(=O)N2CCOCC2", "NEG-3ButynamideAllene", require_assigned_stereo=False)
        raise AssertionError("Failed to reject 3-butynamide allene-isomerization liability!")
    except ValueError:
        results.append({"test": "NC9_reject_3butynamide_allene_liability", "status": "PASS"})

    # Test 10 (Positive/Negative Pair): Propargyl-morpholine (pKa ~5.5) attenuated to BasN=0 vs basic N-Me-piperidine (BasN=1)
    m_pmorph = Chem.MolFromSmiles("C#CCN1CCOCC1")
    m_pip = Chem.MolFromSmiles("CN1CCCCC1")
    bp1, ap1 = count_basic_amines_ph74(m_pmorph)
    bp2, ap2 = count_basic_amines_ph74(m_pip)
    assert (bp1, ap1) == (0, 1), f"Expected propargyl-morpholine (0,1), got {(bp1, ap1)}"
    assert (bp2, ap2) == (1, 0), f"Expected N-methylpiperidine (1,0), got {(bp2, ap2)}"
    results.append({"test": "NC10_propargyl_morpholine_pKa_attenuation", "status": "PASS"})

    return results


def main() -> None:
    print("=== Pillar 4b: Standalone RDKit Clinical Reference & RET PROTAC Validation ===")
    ut_results = run_negative_control_unit_tests()
    print(f"Mandatory Unit Tests: {len(ut_results)}/{len(ut_results)} PASSED")
    for r in ut_results:
        print(f"  [PASS] {r['test']}")

    rows: list[dict[str, Any]] = []

    # 1. Validate all 7 clinical references with exact InChIKey, stereocenter & BasN assertions
    for ref in CLINICAL_REFERENCES:
        props = analyze_molecule(ref["smiles"], ref["id"], require_assigned_stereo=True)
        assert props["inchikey"] == ref["expected_inchikey"], (
            f"{ref['id']} InChIKey mismatch: got {props['inchikey']}, expected {ref['expected_inchikey']}"
        )
        assert props["basn_ph74"] == ref["expected_basn"], (
            f"{ref['id']} BasN mismatch: got {props['basn_ph74']}, expected {ref['expected_basn']}"
        )
        assert props["chiral_centers_n"] == ref["expected_stereo_centers"], (
            f"{ref['id']} chiral centers mismatch: got {props['chiral_centers_n']}, expected {ref['expected_stereo_centers']}"
        )
        assert props["pains_alerts"] == "None", f"{ref['id']} triggered PAINS: {props['pains_alerts']}"
        rows.append(
            {
                "id": ref["id"],
                "name": ref["name"],
                "role": "Clinical Reference",
                "series": ref["class"],
                "warhead_pdb": ref["pdb_ref"],
                "e3_ligase": "N/A (TKI)",
                "resistance_coverage": ref["class"],
                "linker_desc": "N/A",
                **props,
            }
        )

    # 2. Validate all 6 RET PROTAC blueprints with chirality-aware graph linker, stereo, stability & PAINS gates
    for cand in PROTAC_CANDIDATES:
        props = analyze_molecule(
            cand["smiles"],
            cand["id"],
            require_assigned_stereo=True,
            warhead_key=cand["warhead_key"],
            e3_key=cand["e3_key"],
            min_shortest_path=5,
            min_total_linker=6,
        )
        assert props["unassigned_stereo_n"] == 0, f"{cand['id']} has unassigned stereocenters"
        assert props["hemiaminal_n"] == 0 and props["anhydride_n"] == 0 and props["butynamide_allene_n"] == 0
        assert props["pains_alerts"] == "None", f"{cand['id']} triggered PAINS: {props['pains_alerts']}"
        rows.append(
            {
                "id": cand["id"],
                "name": cand["name"],
                "role": "PROTAC Blueprint",
                "series": cand["series"],
                "warhead_pdb": cand["warhead_pdb"],
                "e3_ligase": cand["e3_ligase"],
                "resistance_coverage": cand["resistance_coverage"],
                "linker_desc": cand["linker_desc"],
                **props,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(BASE_DIR / "ret_protac_candidates.csv", index=False)

    show = [
        "id", "name", "mw", "clogp", "tpsa", "hbd", "rot_bonds",
        "basn_ph74", "pka_attenuated_amine_n", "linker_shortest_path_atoms", "linker_total_heavy_atoms",
        "chiral_centers_n", "cip_summary", "brenk_alerts", "cns_bbb_flag",
    ]
    print("\n=== Validated Clinical Benchmarks & 6 RET PROTAC Blueprints ===")
    print(out_df[show].to_string(index=False))
    print("\nInChIKeys:")
    for _, r in out_df.iterrows():
        print(f"  {r['id']:18s} | {r['inchikey']} | {r['cip_summary']} | {r['herg_qtc_tier']}")


if __name__ == "__main__":
    main()
