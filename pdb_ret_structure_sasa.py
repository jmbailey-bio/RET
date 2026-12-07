#!/usr/bin/env python3
"""Atomic-Resolution 3D Structural Biology, Kabsch Superposition, V804M Gatekeeper &
G810R/S/C Solvent-Front Clash Geometry, 160-Point Fibonacci Shrake-Rupley SASA
(Monomer vs. Biological Assembly Ablation), Exit-Vector Clearance (+2/+4/+6 A),
and Solvent-Exposed Ubiquitination Lysine Mapping for Human RET Kinase (UniProt P07949).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB.MMCIFParser import MMCIFParser

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "pdb"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 14 curated atomic-resolution (1.64-2.75 A) human RET kinase X-ray crystal structures
STRUCTURES: list[dict[str, Any]] = [
    {"pdb": "7JU6", "lig": "Q6G", "drug_label": "Selpercatinib (WT)", "genotype": "WT", "res": 2.06, "pmid": "33161056", "asm_type": "dimeric", "mode": "Wrap-around selective"},
    {"pdb": "7DU8", "lig": "Q6G", "drug_label": "Selpercatinib (WT rep.)", "genotype": "WT", "res": 2.75, "pmid": "", "asm_type": "dimeric", "mode": "Wrap-around selective"},
    {"pdb": "7JU5", "lig": "Q4J", "drug_label": "Pralsetinib (WT)", "genotype": "WT", "res": 1.90, "pmid": "33161056", "asm_type": "dimeric", "mode": "Wrap-around selective"},
    {"pdb": "7DU9", "lig": "Q4J", "drug_label": "Pralsetinib (WT rep.)", "genotype": "WT", "res": 2.31, "pmid": "", "asm_type": "dimeric", "mode": "Wrap-around selective"},
    {"pdb": "7DUA", "lig": "HJ0", "drug_label": "Taiho Vepafestinib-Core (HJ0)", "genotype": "WT", "res": 1.64, "pmid": "", "asm_type": "dimeric", "mode": "Next-gen pyrrolo[2,3-d]pyrimidine"},
    {"pdb": "2IVU", "lig": "ZD6", "drug_label": "Vandetanib (WT)", "genotype": "WT", "res": 2.50, "pmid": "16928683", "asm_type": "dimeric", "mode": "Type-I quinazoline"},
    {"pdb": "6NEC", "lig": "XIN", "drug_label": "Nintedanib (WT)", "genotype": "WT", "res": 1.87, "pmid": "31118272", "asm_type": "monomeric", "mode": "Type-I indolinone"},
    {"pdb": "6I83", "lig": "H72", "drug_label": "PDD00018366 (V804M)", "genotype": "V804M", "res": 1.88, "pmid": "32292556", "asm_type": "dimeric", "mode": "V804M gatekeeper-active"},
    {"pdb": "6I82", "lig": "H6W", "drug_label": "Pyrazolopyrimidine H6W (V804M)", "genotype": "V804M", "res": 2.05, "pmid": "32292556", "asm_type": "dimeric", "mode": "V804M gatekeeper-active"},
    {"pdb": "6NE7", "lig": "AMP", "drug_label": "AMP (G810A Solvent-Front)", "genotype": "G810A", "res": 1.99, "pmid": "31118272", "asm_type": "monomeric", "mode": "Solvent-front mutant ref."},
    {"pdb": "4CKI", "lig": "ADN", "drug_label": "Adenosine (M918T MTC)", "genotype": "M918T", "res": 2.12, "pmid": "24560924", "asm_type": "dimeric", "mode": "Oncogenic A-loop mutant"},
    {"pdb": "6FEK", "lig": "ADN", "drug_label": "Adenosine (S904F)", "genotype": "S904F", "res": 2.30, "pmid": "29434222", "asm_type": "monomeric", "mode": "Allosteric oncogenic mutant"},
    {"pdb": "6VHG", "lig": "QX1", "drug_label": "Pyrazolo[1,5-a]pyrimidine QX1", "genotype": "WT", "res": 2.30, "pmid": "32292564", "asm_type": "monomeric", "mode": "Type-I hinge scaffold"},
    {"pdb": "7NZN", "lig": "VJH", "drug_label": "JB-48 (WT)", "genotype": "WT", "res": 2.39, "pmid": "35081714", "asm_type": "dimeric", "mode": "Type-II/DFG-out comparator"},
]

VDW_RADII: dict[str, float] = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80,
    "P": 1.80, "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98,
}
PROBE_RADIUS = 1.40
N_FIB_POINTS = 160


def fibonacci_sphere(n: int = N_FIB_POINTS) -> np.ndarray:
    """Deterministic 160-point Golden-Spiral Fibonacci sphere on unit S^2."""
    i = np.arange(n, dtype=float)
    phi = np.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (2.0 * (i + 0.5) / n)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * i
    return np.column_stack([np.cos(theta) * r, y, np.sin(theta) * r])


FIB_UNIT = fibonacci_sphere(N_FIB_POINTS)


def compute_sasa_points(coords: np.ndarray, radii: np.ndarray, target_indices: list[int] | None = None) -> np.ndarray:
    """Exact 160-point Shrake-Rupley SASA (A^2) for target_indices within full heavy-atom coordinate set."""
    n_all = len(coords)
    if target_indices is None:
        target_indices = list(range(n_all))
    ext_r = radii + PROBE_RADIUS
    ext_r2 = ext_r * ext_r
    out = np.zeros(len(target_indices), dtype=float)
    for out_i, idx in enumerate(target_indices):
        c_i = coords[idx]
        r_i = ext_r[idx]
        # Neighbor pre-filter
        diff = coords - c_i
        d2 = np.einsum("ij,ij->i", diff, diff)
        max_d = r_i + ext_r
        nbrs = np.where((d2 > 1e-8) & (d2 < max_d * max_d))[0]
        pts = c_i + r_i * FIB_UNIT
        if len(nbrs) == 0:
            exposed_frac = 1.0
        else:
            nc = coords[nbrs]
            nr2 = ext_r2[nbrs]
            # (160, k) squared distances
            pd2 = np.sum((pts[:, None, :] - nc[None, :, :]) ** 2, axis=2)
            buried = np.any(pd2 < nr2[None, :], axis=1)
            exposed_frac = float(np.mean(~buried))
        out[out_i] = 4.0 * math.pi * (r_i * r_i) * exposed_frac
    return out


def ensure_cif(pdb_id: str, assembly: bool = False) -> Path:
    if assembly:
        p = CACHE_DIR / f"{pdb_id.lower()}-assembly1.cif"
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}-assembly1.cif"
    else:
        p = CACHE_DIR / f"{pdb_id.lower()}.cif"
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
    if p.exists() and p.stat().st_size > 2000:
        return p
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    p.write_bytes(r.content)
    return p


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Find rotation R and translation t minimizing ||(P @ R.T + t) - Q||_F."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ S @ U.T
    t = cQ - cP @ R.T
    P_al = P @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=1))))
    return R, t, rmsd


def get_primary_chain_and_ligand(structure, lig_ccd: str):
    """Select the protein chain holding lig_ccd (closest heavy atom), returning (chain, lig_residue)."""
    model = next(structure.get_models())
    prot_chains = []
    lig_res_list = []
    for ch in model:
        aa_count = sum(1 for res in ch if res.id[0] == " ")
        if aa_count >= 150:
            prot_chains.append(ch)
        for res in ch:
            if res.resname.strip().upper() == lig_ccd.upper():
                lig_res_list.append((ch, res))
    assert prot_chains, "No protein chain found"
    assert lig_res_list, f"Ligand {lig_ccd} not found"
    # Choose chain A / first ligand with minimal distance to a protein chain
    best_pair = None
    best_dist = 1e9
    for _, lres in lig_res_list:
        l_coords = np.array([a.get_coord() for a in lres if a.element.upper() != "H"], dtype=float)
        if len(l_coords) == 0:
            continue
        for pch in prot_chains:
            ca_coords = np.array([res["CA"].get_coord() for res in pch if res.id[0] == " " and "CA" in res], dtype=float)
            dmin = float(np.min(np.linalg.norm(l_coords[:, None, :] - ca_coords[None, :, :], axis=2)))
            if dmin < best_dist:
                best_dist = dmin
                best_pair = (pch, lres)
    return best_pair


def extract_heavy_atoms(residues) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    coords = []
    radii = []
    meta = []
    for res in residues:
        for atom in res:
            el = (atom.element or atom.get_name()[0]).strip().upper()
            if el == "H" or el == "D":
                continue
            coords.append(atom.get_coord().astype(float))
            radii.append(VDW_RADII.get(el, 1.70))
            meta.append(
                {
                    "resname": res.resname.strip(),
                    "resseq": int(res.id[1]),
                    "hetflag": res.id[0],
                    "atom_name": atom.get_name().strip(),
                    "element": el,
                    "bfactor": float(atom.get_bfactor()),
                }
            )
    return np.array(coords, dtype=float), np.array(radii, dtype=float), meta


def min_dist(A: np.ndarray, B: np.ndarray) -> float:
    if len(A) == 0 or len(B) == 0:
        return float("nan")
    return float(np.min(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)))


def main() -> None:
    print("=== Pillar 4a: 14-Structure Atomic-Resolution Human RET Kinase Structural Atlas & SASA ===")
    parser = MMCIFParser(QUIET=True)

    # First parse reference 7JU6 (WT + Selpercatinib) and 6I83 (V804M) and 6NE7 (G810A)
    parsed_structs = {}
    for spec in STRUCTURES:
        pid = spec["pdb"]
        cif_p = ensure_cif(pid, assembly=False)
        asm_p = ensure_cif(pid, assembly=True)
        parsed_structs[pid] = {
            "spec": spec,
            "au": parser.get_structure(pid, str(cif_p)),
            "asm": parser.get_structure(f"{pid}_asm", str(asm_p)),
        }

    # Build reference Cα map from 7JU6 primary chain
    ref_ch, ref_lig = get_primary_chain_and_ligand(parsed_structs["7JU6"]["au"], "Q6G")
    ref_ca = {int(res.id[1]): res["CA"].get_coord().astype(float) for res in ref_ch if res.id[0] == " " and "CA" in res and 715 <= int(res.id[1]) <= 1005}

    # Pre-align 6I83 (V804M) and 6NE7 (G810A) onto 7JU6 frame to extract experimental Met804 & Ala810 side chains!
    def get_aligned_residue_coords(pdb_id: str, lig_id: str, resnum: int, sidechain_only: bool = True) -> np.ndarray:
        ch, _ = get_primary_chain_and_ligand(parsed_structs[pdb_id]["au"], lig_id)
        ca_map = {int(res.id[1]): res["CA"].get_coord().astype(float) for res in ch if res.id[0] == " " and "CA" in res}
        common = sorted(set(ref_ca) & set(ca_map))
        R, t, _ = kabsch_align(np.array([ca_map[r] for r in common]), np.array([ref_ca[r] for r in common]))
        for res in ch:
            if res.id[0] == " " and int(res.id[1]) == resnum:
                pts = []
                for a in res:
                    if a.element.upper() == "H":
                        continue
                    if sidechain_only and a.get_name().strip() in {"N", "CA", "C", "O"}:
                        continue
                    pts.append(a.get_coord().astype(float) @ R.T + t)
                return np.array(pts, dtype=float)
        return np.zeros((0, 3))

    met804_sc_ref = get_aligned_residue_coords("6I83", "H72", 804, sidechain_only=True)
    ala810_cb_ref = get_aligned_residue_coords("6NE7", "AMP", 810, sidechain_only=True)
    # Construct canonical outward G810R side-chain projection along Gly810 CA -> Ala810 CB vector (+1.53 A CB, +3.0 A CG, +4.5 A CD, +5.8 A NE/CZ guanidinium)
    g810_ca_ref = ref_ca[810]
    g810_dir = ala810_cb_ref[0] - g810_ca_ref
    g810_dir = g810_dir / np.linalg.norm(g810_dir)
    # Solvent-front mutant side-chain steric probe points: G810S OG (~2.45 A from CA), G810R CG/CD/CZ (~3.0, 4.4, 5.8 A along solvent-front vector)
    g810s_probe = g810_ca_ref + 2.45 * g810_dir
    g810r_probes = np.array([g810_ca_ref + d * g810_dir for d in (1.53, 2.95, 4.35, 5.65)])

    summary_rows = []
    exit_rows = []
    lysine_rows = []

    for spec in STRUCTURES:
        pid = spec["pdb"]
        lig_ccd = spec["lig"]
        ch, lres = get_primary_chain_and_ligand(parsed_structs[pid]["au"], lig_ccd)

        # Kabsch superposition onto 7JU6
        ca_map = {int(res.id[1]): res["CA"].get_coord().astype(float) for res in ch if res.id[0] == " " and "CA" in res}
        common = sorted(set(ref_ca) & set(ca_map))
        R, t, rmsd = kabsch_align(np.array([ca_map[r] for r in common]), np.array([ref_ca[r] for r in common]))

        # Check active-site & missing loops across residues 715..1005
        present_res = {int(res.id[1]) for res in ch if res.id[0] == " "}
        missing_725_925 = sorted(set(range(725, 926)) - present_res)
        missing_str = f"{len(missing_725_925)} aa" if missing_725_925 else "Complete (725-925)"

        # Extract monomer protein + ligand heavy atoms
        prot_res = [res for res in ch if res.id[0] == " "]
        p_coords, p_radii, p_meta = extract_heavy_atoms(prot_res)
        l_coords, l_radii, l_meta = extract_heavy_atoms([lres])

        # Align ligand into 7JU6 reference frame for cross-structure V804M / G810R clash comparison
        l_coords_al = l_coords @ R.T + t
        p_coords_al = p_coords @ R.T + t

        # Key native distances in monomer
        res_coords = {}
        for rnum in [730, 758, 775, 804, 806, 807, 810, 811, 892, 893, 918]:
            pts = np.array([p_coords[i] for i, m in enumerate(p_meta) if m["resseq"] == rnum], dtype=float)
            res_coords[rnum] = pts

        d_l730 = min_dist(l_coords, res_coords[730])
        d_v804 = min_dist(l_coords, res_coords[804])
        d_y806 = min_dist(l_coords, res_coords[806])
        d_g810 = min_dist(l_coords, res_coords[810])
        d_dfg_d892 = min_dist(l_coords, res_coords[892])

        # Salt-bridge K758 NZ - E775 OE1/OE2 and DFG-in/out classification (F893 CZ to K758 NZ vs E775)
        k758_nz = np.array([p_coords[i] for i, m in enumerate(p_meta) if m["resseq"] == 758 and m["atom_name"] == "NZ"])
        e775_oe = np.array([p_coords[i] for i, m in enumerate(p_meta) if m["resseq"] == 775 and m["atom_name"] in {"OE1", "OE2"}])
        d_ke_salt = min_dist(k758_nz, e775_oe)
        f893_cz = np.array([p_coords[i] for i, m in enumerate(p_meta) if m["resseq"] == 893 and m["atom_name"] in {"CZ", "CE1", "CE2"}])
        k758_ca = np.array([p_coords[i] for i, m in enumerate(p_meta) if m["resseq"] == 758 and m["atom_name"] == "CA"])
        d_f893_k758 = min_dist(f893_cz, k758_ca)
        dfg_state = "DFG-out" if (not np.isnan(d_f893_k758) and d_f893_k758 < 8.5) else "DFG-in"

        # Superposed steric clash distances to experimental 6I83 Met804 side chain & 6NE7 Ala810 CB / G810S / G810R vector
        d_sup_met804 = min_dist(l_coords_al, met804_sc_ref)
        d_sup_ala810cb = min_dist(l_coords_al, ala810_cb_ref)
        d_sup_g810s = min_dist(l_coords_al, g810s_probe[None, :])
        d_sup_g810r = min_dist(l_coords_al, g810r_probes)

        # 160-point Shrake-Rupley SASA on Monomer intact complex
        comb_c = np.vstack([p_coords, l_coords])
        comb_r = np.concatenate([p_radii, l_radii])
        lig_idx_mon = list(range(len(p_coords), len(comb_c)))
        lig_sasa_mon = compute_sasa_points(comb_c, comb_r, lig_idx_mon)
        tot_lig_sasa_mon = float(np.sum(lig_sasa_mon))

        # Biological Assembly 1 ablation: compare exact same ligand + its parent chain alone vs full biological assembly!
        asm_model = next(parsed_structs[pid]["asm"].get_models())
        asm_prot_chains = [c for c in asm_model if sum(1 for res in c if res.id[0] == " ") >= 150]
        n_asm_chains = len(asm_prot_chains)
        asm_ligs = [res for c in asm_model for res in c if res.resname.strip().upper() == lig_ccd.upper()]
        if asm_ligs and asm_prot_chains:
            l_cent = l_coords.mean(axis=0)
            asm_lig_chosen = min(
                asm_ligs,
                key=lambda r: float(np.linalg.norm(np.mean([a.get_coord() for a in r if a.element.upper() != "H"], axis=0) - l_cent)),
            )
            al_c, al_r, _ = extract_heavy_atoms([asm_lig_chosen])
            # Identify parent chain inside assembly1 closest to asm_lig_chosen
            parent_asm_ch = min(
                asm_prot_chains,
                key=lambda c: min_dist(al_c, np.array([res["CA"].get_coord() for res in c if res.id[0] == " " and "CA" in res], dtype=float)),
            )
            mon_p_c, mon_p_r, _ = extract_heavy_atoms([res for res in parent_asm_ch if res.id[0] == " "])
            mon_comb_c = np.vstack([mon_p_c, al_c])
            mon_comb_r = np.concatenate([mon_p_r, al_r])
            lig_sasa_mon_asmframe = compute_sasa_points(mon_comb_c, mon_comb_r, list(range(len(mon_p_c), len(mon_comb_c))))

            asm_prot_res = [res for c in asm_prot_chains for res in c if res.id[0] == " "]
            ap_c, ap_r, _ = extract_heavy_atoms(asm_prot_res)
            acomb_c = np.vstack([ap_c, al_c])
            acomb_r = np.concatenate([ap_r, al_r])
            lig_sasa_asm = compute_sasa_points(acomb_c, acomb_r, list(range(len(ap_c), len(acomb_c))))

            tot_lig_sasa_mon = float(np.sum(lig_sasa_mon_asmframe))
            tot_lig_sasa_asm = float(np.sum(lig_sasa_asm))
            lig_sasa_mon = lig_sasa_mon_asmframe
        else:
            tot_lig_sasa_asm = tot_lig_sasa_mon
            lig_sasa_asm = lig_sasa_mon

        delta_asm_sasa = max(0.0, tot_lig_sasa_mon - tot_lig_sasa_asm)

        # Identify best solvent-exposed ligand exit-vector atom & compute +2/+4/+6 A clearance
        best_i = int(np.argmax(lig_sasa_mon))
        best_atom = l_meta[best_i]["atom_name"]
        best_atom_sasa = float(lig_sasa_mon[best_i])
        best_atom_asm_sasa = float(lig_sasa_asm[best_i]) if best_i < len(lig_sasa_asm) else best_atom_sasa

        # Outward exit direction = vector from ligand centroid (or nearest pocket center) through best_atom
        lig_cent = l_coords.mean(axis=0)
        v_out = l_coords[best_i] - lig_cent
        v_norm = float(np.linalg.norm(v_out))
        v_unit = v_out / v_norm if v_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        clr_2 = float(np.min(np.linalg.norm(p_coords - (l_coords[best_i] + 2.0 * v_unit), axis=1)))
        clr_4 = float(np.min(np.linalg.norm(p_coords - (l_coords[best_i] + 4.0 * v_unit), axis=1)))
        clr_6 = float(np.min(np.linalg.norm(p_coords - (l_coords[best_i] + 6.0 * v_unit), axis=1)))

        # Mean ligand B-factor
        lig_bfac = float(np.mean([m["bfactor"] for m in l_meta]))

        summary_rows.append(
            {
                "pdb_id": pid,
                "ligand_ccd": lig_ccd,
                "drug_label": spec["drug_label"],
                "genotype": spec["genotype"],
                "resolution_A": spec["res"],
                "pmid": spec["pmid"] or "RCSB_Direct",
                "binding_mode": spec["mode"],
                "assembly_type": spec["asm_type"],
                "assembly_chains": n_asm_chains,
                "ca_rmsd_vs_7ju6_A": round(rmsd, 3),
                "dfg_state": dfg_state,
                "k758_e775_salt_A": round(d_ke_salt, 2) if not np.isnan(d_ke_salt) else np.nan,
                "missing_res_725_925": missing_str,
                "min_dist_L730_A": round(d_l730, 2),
                "min_dist_V804_native_A": round(d_v804, 2),
                "min_dist_Y806_A": round(d_y806, 2),
                "min_dist_G810_native_A": round(d_g810, 2),
                "superposed_Met804_6I83_A": round(d_sup_met804, 2),
                "superposed_Ala810CB_6NE7_A": round(d_sup_ala810cb, 2),
                "superposed_G810S_probe_A": round(d_sup_g810s, 2),
                "superposed_G810R_probe_A": round(d_sup_g810r, 2),
                "lig_sasa_monomer_A2": round(tot_lig_sasa_mon, 2),
                "lig_sasa_assembly_A2": round(tot_lig_sasa_asm, 2),
                "delta_sasa_asm_burial_A2": round(delta_asm_sasa, 2),
                "top_exit_atom": best_atom,
                "top_exit_atom_sasa_A2": round(best_atom_sasa, 2),
                "top_exit_atom_asm_sasa_A2": round(best_atom_asm_sasa, 2),
                "exit_clearance_2A": round(clr_2, 2),
                "exit_clearance_4A": round(clr_4, 2),
                "exit_clearance_6A": round(clr_6, 2),
                "lig_mean_bfactor": round(lig_bfac, 1),
            }
        )

        # Save detailed per-atom top 5 exit vectors for key PROTAC anchor structures (7JU6, 7JU5, 7DUA, 6I83, 2IVU)
        if pid in {"7JU6", "7JU5", "7DUA", "6I83", "2IVU"}:
            order = np.argsort(-lig_sasa_mon)[:8]
            for rank, idx in enumerate(order, 1):
                vi = l_coords[idx] - lig_cent
                vn = float(np.linalg.norm(vi))
                vu = vi / vn if vn > 1e-6 else np.array([1.0, 0.0, 0.0])
                c2 = float(np.min(np.linalg.norm(p_coords - (l_coords[idx] + 2.0 * vu), axis=1)))
                c4 = float(np.min(np.linalg.norm(p_coords - (l_coords[idx] + 4.0 * vu), axis=1)))
                c6 = float(np.min(np.linalg.norm(p_coords - (l_coords[idx] + 6.0 * vu), axis=1)))
                dg810_atom = float(np.min(np.linalg.norm(res_coords[810] - l_coords[idx], axis=1)))
                exit_rows.append(
                    {
                        "pdb_id": pid,
                        "ligand_ccd": lig_ccd,
                        "drug_label": spec["drug_label"],
                        "rank": rank,
                        "atom_name": l_meta[idx]["atom_name"],
                        "element": l_meta[idx]["element"],
                        "sasa_monomer_A2": round(float(lig_sasa_mon[idx]), 2),
                        "sasa_assembly_A2": round(float(lig_sasa_asm[idx]), 2) if idx < len(lig_sasa_asm) else np.nan,
                        "dist_to_G810_A": round(dg810_atom, 2),
                        "clearance_2A": round(c2, 2),
                        "clearance_4A": round(c4, 2),
                        "clearance_6A": round(c6, 2),
                    }
                )

        # Compute full solvent-exposed lysine ubiquitination audit for primary anchor crystals (7JU6 Selpercatinib & 7DUA Vepafestinib-core & 7JU5 Pralsetinib)
        if pid in {"7JU6", "7JU5", "7DUA"}:
            # Compute SASA of all protein atoms in monomer intact complex
            prot_sasa = compute_sasa_points(comb_c, comb_r, list(range(len(p_coords))))
            exit_pt = l_coords[best_i]
            lys_resnums = sorted({m["resseq"] for m in p_meta if m["resname"] == "LYS"})
            for rnum in lys_resnums:
                idxs = [i for i, m in enumerate(p_meta) if m["resseq"] == rnum]
                sc_idxs = [i for i in idxs if p_meta[i]["atom_name"] not in {"N", "CA", "C", "O"}]
                nz_idxs = [i for i in idxs if p_meta[i]["atom_name"] == "NZ"]
                ca_idxs = [i for i in idxs if p_meta[i]["atom_name"] == "CA"]
                sc_sasa = float(np.sum(prot_sasa[sc_idxs])) if sc_idxs else 0.0
                nz_resolved = len(nz_idxs) > 0
                nz_sasa = float(prot_sasa[nz_idxs[0]]) if nz_resolved else np.nan
                anchor_pt = p_coords[nz_idxs[0]] if nz_resolved else (p_coords[ca_idxs[0]] if ca_idxs else p_coords[idxs[0]])
                dist_exit = float(np.linalg.norm(anchor_pt - exit_pt))
                dist_lig = float(np.min(np.linalg.norm(l_coords - anchor_pt, axis=1)))
                ub_eligible = (sc_sasa >= 40.0) and (dist_exit <= 30.0)
                lysine_rows.append(
                    {
                        "pdb_id": pid,
                        "ligand_ccd": lig_ccd,
                        "lys_residue": f"K{rnum}",
                        "resseq": rnum,
                        "nz_resolved": nz_resolved,
                        "sc_sasa_A2": round(sc_sasa, 2),
                        "nz_sasa_A2": round(nz_sasa, 2) if nz_resolved else np.nan,
                        "dist_to_top_exit_A": round(dist_exit, 2),
                        "min_dist_to_ligand_A": round(dist_lig, 2),
                        "ub_accessible_sc40_30A": ub_eligible,
                    }
                )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(BASE_DIR / "ret_pdb_sasa_summary.csv", index=False)
    exit_df = pd.DataFrame(exit_rows)
    exit_df.to_csv(BASE_DIR / "ret_pdb_exit_vectors.csv", index=False)
    lys_df = pd.DataFrame(lysine_rows)
    lys_df.to_csv(BASE_DIR / "ret_pdb_lysines.csv", index=False)

    print("\n=== 14-Structure RET Kinase Structural Atlas Summary ===")
    show_cols = [
        "pdb_id", "ligand_ccd", "genotype", "resolution_A", "dfg_state",
        "min_dist_L730_A", "superposed_Met804_6I83_A", "min_dist_G810_native_A",
        "superposed_G810R_probe_A", "lig_sasa_monomer_A2", "delta_sasa_asm_burial_A2",
        "top_exit_atom", "top_exit_atom_sasa_A2", "exit_clearance_4A", "exit_clearance_6A",
    ]
    print(sum_df[show_cols].to_string(index=False))

    print("\n=== Top Exit Vectors (7JU6 Selpercatinib, 7JU5 Pralsetinib, 7DUA HJ0) ===")
    print(exit_df[exit_df["pdb_id"].isin(["7JU6", "7JU5", "7DUA"]) & (exit_df["rank"] <= 5)].to_string(index=False))

    print("\n=== Solvent-Exposed Lysines in 7JU6 & 7DUA (SC SASA >= 40 A^2, <= 30 A) + Any Unresolved NZ ===")
    sub_k = lys_df[(lys_df["pdb_id"].isin(["7JU6", "7DUA"])) & (lys_df["ub_accessible_sc40_30A"] | (~lys_df["nz_resolved"]))]
    print(sub_k.sort_values(["pdb_id", "dist_to_top_exit_A"]).to_string(index=False))


if __name__ == "__main__":
    main()
