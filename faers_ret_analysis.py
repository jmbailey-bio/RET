#!/usr/bin/env python3
"""Primary-Source FDA FAERS Quarterly ASCII (2020Q1-2026Q3, 27 Quarters) Pharmacovigilance,
Indication-Stratified Disproportionality (Global, Strictly NSCLC_Only, Strictly Thyroid_MTC_Only,
and Pure MTC_Only), Strictly Disjoint Fisher DDIs with THER Overlap Verification, Year-by-Year
Weber/Notoriety Trend Audit, and Verbatim 2025-2026 NIH DailyMed FDA Label Audit for RET TKIs.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "faers"
QDE_DIR = CACHE_DIR / "qde"
LABEL_DIR = CACHE_DIR / "labels"
QDE_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS: list[str] = [
    f"{yr}q{q}"
    for yr in range(2020, 2027)
    for q in range(1, 5)
    if not (yr == 2026 and q == 4)
]

# Six focal drugs (matched against uppercase DRUGNAME / PROD_AI; Primary Suspect ROLE_COD == 'PS')
DRUG_PATTERNS: dict[str, re.Pattern[str]] = {
    "selpercatinib": re.compile(r"\b(SELPERCATINIB|RETEVMO|RETSEVMO|LOXO-?292)\b"),
    "pralsetinib": re.compile(r"\b(PRALSETINIB|GAVRETO|BLU-?667)\b"),
    "cabozantinib": re.compile(r"\b(CABOZANTINIB|CABOMETYX|COMETRIQ|XL-?184)\b"),
    "vandetanib": re.compile(r"\b(VANDETANIB|CAPRELSA|ZD-?6474)\b"),
    "lenvatinib": re.compile(r"\b(LENVATINIB|LENVIMA|KISPLYX|E-?7080)\b"),
    "osimertinib": re.compile(r"\b(OSIMERTINIB|TAGRISSO|AZD-?9291)\b"),
}

# Co-medications for strictly disjoint DDI testing (any role: PS/SS/C/I)
COMED_PATTERNS: dict[str, re.Pattern[str]] = {
    "ici": re.compile(
        r"\b(PEMBROLIZUMAB|KEYTRUDA|NIVOLUMAB|OPDIVO|ATEZOLIZUMAB|TECENTRIQ|"
        r"DURVALUMAB|IMFINZI|IPILIMUMAB|YERVOY|CEMIPLIMAB|LIBTAYO|TREMELIMUMAB|IMJUDO)\b"
    ),
    "ppi_h2ra": re.compile(
        r"\b(OMEPRAZOLE|PRILOSEC|PANTOPRAZOLE|PROTONIX|ESOMEPRAZOLE|NEXIUM|"
        r"LANSOPRAZOLE|PREVACID|RABEPRAZOLE|ACIPHEX|DEXLANSOPRAZOLE|DEXILANT|"
        r"FAMOTIDINE|PEPCID|RANITIDINE|ZANTAC|CIMETIDINE|TAGAMET|NIZATIDINE)\b"
    ),
    # FDA Table 3-2 Strong & Moderate CYP3A4 Inhibitors
    "cyp3a_inhibitor": re.compile(
        r"\b(ITRACONAZOLE|SPORANOX|KETOCONAZOLE|VORICONAZOLE|VFEND|POSACONAZOLE|NOXAFIL|"
        r"CLARITHROMYCIN|BIAXIN|RITONAVIR|NORVIR|PAXLOVID|NIRMATRELVIR|COBICISTAT|"
        r"FLUCONAZOLE|DIFLUCAN|DILTIAZEM|CARDIZEM|VERAPAMIL|ERYTHROMYCIN|APREPITANT|EMEND|"
        r"CIPROFLOXACIN|CYCLOSPORINE|CICLOSPORIN|ISAVUCONAZOLE|AMIODARONE)\b"
    ),
    # Strict FDA Table 3-2 STRONG CYP3A4 Inducers ONLY (excluding moderate inducers
    # rifabutin, phenobarbital, primidone, efavirenz, bosentan, modafinil)
    "strong_cyp3a_inducer": re.compile(
        r"\b(RIFAMPIN|RIFAMPICIN|PHENYTOIN|DILANTIN|FOSPHENYTOIN|CARBAMAZEPINE|TEGRETOL|"
        r"APALUTAMIDE|ERLEADA|ENZALUTAMIDE|XTANDI|MITOTANE|LYSODREN|ST\.?\s*JOHN'?S\s*WORT|HYPERICUM)\b"
    ),
    # Known QTc-prolonging co-medications (CredibleMeds Known Risk list)
    "qtc_all": re.compile(
        r"\b(AMIODARONE|SOTALOL|DOFETILIDE|IBUTILIDE|DRONEDARONE|PROCAINAMIDE|QUINIDINE|DISOPYRAMIDE|"
        r"ONDANSETRON|ZOFRAN|GRANISETRON|HALOPERIDOL|HALDOL|CITALOPRAM|CELEXA|ESCITALOPRAM|LEXAPRO|"
        r"AZITHROMYCIN|ZITHROMAX|CLARITHROMYCIN|LEVOFLOXACIN|LEVAQUIN|MOXIFLOXACIN|AVELOX|CIPROFLOXACIN|"
        r"FLUCONAZOLE|METHADONE|CHLORPROMAZINE|DOMPERIDONE|HYDROXYCHLOROQUINE|CHLOROQUINE|FLECAINIDE)\b"
    ),
    # Sensitivity QTc co-meds EXCLUDING Class IA/IC/III antiarrhythmics (isolating non-antiarrhythmic QTc DDI; note flecainide is Class IC)
    "qtc_no_class3": re.compile(
        r"\b(ONDANSETRON|ZOFRAN|GRANISETRON|HALOPERIDOL|HALDOL|CITALOPRAM|CELEXA|ESCITALOPRAM|LEXAPRO|"
        r"AZITHROMYCIN|ZITHROMAX|CLARITHROMYCIN|LEVOFLOXACIN|LEVAQUIN|MOXIFLOXACIN|AVELOX|CIPROFLOXACIN|"
        r"FLUCONAZOLE|METHADONE|CHLORPROMAZINE|DOMPERIDONE|HYDROXYCHLOROQUINE|CHLOROQUINE)\b"
    ),
    "class3_antiarrhythmic": re.compile(
        r"\b(AMIODARONE|SOTALOL|DOFETILIDE|IBUTILIDE|DRONEDARONE|PROCAINAMIDE|QUINIDINE|DISOPYRAMIDE|FLECAINIDE)\b"
    ),
    # Negative control co-medication
    "statin_negctrl": re.compile(
        r"\b(ATORVASTATIN|LIPITOR|ROSUVASTATIN|CRESTOR|SIMVASTATIN|ZOCOR|PRAVASTATIN|PITAVASTATIN|LOVASTATIN)\b"
    ),
}

# Strict NSCLC_Only inclusion & zero-leakage cross-malignancy/benign exclusion patterns (uppercase INDI_PT)
NSCLC_INCLUDE_RE = re.compile(
    r"(NON[- ]?SMALL CELL LUNG|LUNG ADENOCARCINOMA|ADENOCARCINOMA OF LUNG|"
    r"LUNG SQUAMOUS|SQUAMOUS CELL CARCINOMA OF LUNG|LARGE CELL LUNG|"
    r"ADENOSQUAMOUS.*LUNG|BRONCHOALVEOLAR|NSCLC)"
)
NSCLC_EXCLUDE_RE = re.compile(
    r"((?<!NON[- ])(?<!NON)SMALL CELL LUNG|\bSCLC\b|RENAL CELL|KIDNEY CANCER|"
    r"HEPATOCELLULAR|LIVER CANCER|THYROID|MEDULLARY THYROID|BREAST CANCER|"
    r"PROSTATE CANCER|COLORECTAL|COLON CANCER|RECTAL CANCER|GASTRIC CANCER|"
    r"OESOPHAGEAL|ESOPHAGEAL|PANCREATIC|MELANOMA|OVARIAN|ENDOMETRIAL|UROTHELIAL|"
    r"BLADDER CANCER|LEUKAEMIA|LEUKEMIA|LYMPHOMA|MYELOMA|GLIOBLASTOMA|SARCOMA|"
    r"NEUROENDOCRINE TUMOUR|NEUROENDOCRINE CARCINOMA|MESOTHELIOMA|BENIGN)"
)

# Strict Thyroid_MTC_Only malignant inclusion & zero-leakage benign/cross-malignancy exclusion patterns
THYROID_INCLUDE_RE = re.compile(
    r"(THYROID CANCER|MEDULLARY THYROID|PAPILLARY THYROID|FOLLICULAR THYROID|"
    r"ANAPLASTIC THYROID|THYROID CARCINOMA|THYROID GLAND CANCER|THYROID MALIGNAN|"
    r"HURTHLE CELL|DIFFERENTIATED THYROID|THYROID ADENOCARCINOMA|POORLY DIFFERENTIATED THYROID|"
    r"METASTATIC THYROID|MULTIPLE ENDOCRINE NEOPLASIA TYPE 2)"
)
MTC_ONLY_RE = re.compile(r"(MEDULLARY THYROID|MULTIPLE ENDOCRINE NEOPLASIA TYPE 2)")
THYROID_EXCLUDE_RE = re.compile(
    r"(BENIGN|GOITRE|GOITER|THYROID ADENOMA|THYROID NODULE|THYROID CYST|"
    r"THYROIDITIS|HYPOTHYROIDISM|HYPERTHYROIDISM|GRAVES|HASHIMOTO|"
    r"NON[- ]?SMALL CELL LUNG|LUNG ADENOCARCINOMA|LUNG CANCER|LUNG NEOPLASM|\bNSCLC\b|\bSCLC\b|SMALL CELL LUNG|"
    r"RENAL CELL|KIDNEY CANCER|HEPATOCELLULAR|LIVER CANCER|ENDOMETRIAL|"
    r"BREAST CANCER|PROSTATE CANCER|COLORECTAL|COLON CANCER|RECTAL CANCER|GASTRIC CANCER|"
    r"PANCREATIC|MELANOMA|OVARIAN|UROTHELIAL|BLADDER CANCER|LEUKAEMIA|LEUKEMIA|"
    r"LYMPHOMA|MYELOMA|GLIOBLASTOMA|SARCOMA|MESOTHELIOMA)"
)

# Mechanistically defined MedDRA Preferred Term (PT) toxicity clusters
AE_CLUSTERS: dict[str, set[str]] = {
    "strict_chylothorax_chylous": {
        "CHYLOTHORAX", "CHYLOUS ASCITES", "CHYLOPERICARDIUM", "CHYLURIA",
        "CHYLE LEAK", "CHYLOUS EFFUSION", "LYMPHOCELE", "LYMPHANGIECTASIA",
    },
    "all_effusions_chylous": {
        "CHYLOTHORAX", "CHYLOUS ASCITES", "CHYLOPERICARDIUM", "CHYLURIA",
        "CHYLE LEAK", "CHYLOUS EFFUSION", "PLEURAL EFFUSION", "ASCITES", "PERICARDIAL EFFUSION",
    },
    "hypertension_crisis": {
        "HYPERTENSION", "HYPERTENSIVE CRISIS", "HYPERTENSIVE EMERGENCY",
        "HYPERTENSIVE URGENCY", "HYPERTENSIVE ENCEPHALOPATHY",
        "BLOOD PRESSURE INCREASED", "MALIGNANT HYPERTENSION", "SYSTOLIC HYPERTENSION",
    },
    "strict_qtc_tdp": {
        "ELECTROCARDIOGRAM QT PROLONGED", "TORSADE DE POINTES", "LONG QT SYNDROME",
        "ELECTROCARDIOGRAM QTC INTERVAL PROLONGED",
    },
    "qtc_torsades_arrhythmia": {
        "ELECTROCARDIOGRAM QT PROLONGED", "TORSADE DE POINTES", "LONG QT SYNDROME",
        "ELECTROCARDIOGRAM QTC INTERVAL PROLONGED", "VENTRICULAR TACHYCARDIA",
        "VENTRICULAR FIBRILLATION", "VENTRICULAR ARRHYTHMIA", "CARDIAC ARREST",
        "SUDDEN CARDIAC DEATH",
    },
    "hepatotoxicity_dili": {
        "ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED",
        "HEPATOTOXICITY", "DRUG-INDUCED LIVER INJURY", "HEPATITIS", "HEPATIC FUNCTION ABNORMAL",
        "TRANSAMINASES INCREASED", "HYPERBILIRUBINAEMIA", "BLOOD BILIRUBIN INCREASED",
        "LIVER DISORDER", "HEPATIC FAILURE", "ACUTE HEPATIC FAILURE", "CHOLESTASIS",
        "LIVER INJURY", "HEPATIC ENZYME INCREASED", "LIVER FUNCTION TEST INCREASED",
        "LIVER FUNCTION TEST ABNORMAL", "HEPATOCELLULAR INJURY",
    },
    "ild_pneumonitis": {
        "INTERSTITIAL LUNG DISEASE", "PNEUMONITIS", "PULMONARY FIBROSIS",
        "LUNG INFILTRATION", "ACUTE RESPIRATORY DISTRESS SYNDROME", "ORGANISING PNEUMONIA",
        "ALVEOLITIS", "PULMONARY TOXICITY", "IDIOPATHIC PULMONARY FIBROSIS",
        "ACUTE INTERSTITIAL PNEUMONITIS",
    },
    "hypersensitivity_reaction": {
        "HYPERSENSITIVITY", "DRUG HYPERSENSITIVITY", "ANAPHYLACTIC REACTION",
        "ANAPHYLACTIC SHOCK", "DRUG REACTION WITH EOSINOPHILIA AND SYSTEMIC SYMPTOMS",
        "TYPE I HYPERSENSITIVITY", "TYPE IV HYPERSENSITIVITY", "CYTOKINE RELEASE SYNDROME",
        "ANGIOEDEMA", "STEVENS-JOHNSON SYNDROME", "TOXIC EPIDERMAL NECROLYSIS",
        "SERUM SICKNESS",
    },
    "hemorrhage": {
        "HAEMORRHAGE", "GASTROINTESTINAL HAEMORRHAGE", "HAEMOPTYSIS",
        "CEREBRAL HAEMORRHAGE", "INTRACRANIAL HAEMORRHAGE", "EPISTAXIS",
        "HAEMATURIA", "RECTAL HAEMORRHAGE", "UPPER GASTROINTESTINAL HAEMORRHAGE",
        "LOWER GASTROINTESTINAL HAEMORRHAGE", "PULMONARY HAEMORRHAGE",
        "SUBDURAL HAEMATOMA", "HAEMATOMA", "TUMOUR HAEMORRHAGE",
    },
    "cytopenias_myelosuppression": {
        "NEUTROPENIA", "NEUTROPHIL COUNT DECREASED", "FEBRILE NEUTROPENIA",
        "ANAEMIA", "HAEMOGLOBIN DECREASED", "THROMBOCYTOPENIA",
        "PLATELET COUNT DECREASED", "LEUKOPENIA", "WHITE BLOOD CELL COUNT DECREASED",
        "LYMPHOPENIA", "LYMPHOCYTE COUNT DECREASED", "PANCYTOPENIA",
    },
    "hypothyroidism": {
        "HYPOTHYROIDISM", "BLOOD THYROID STIMULATING HORMONE INCREASED",
        "THYROIDITIS", "PRIMARY HYPOTHYROIDISM", "CENTRAL HYPOTHYROIDISM",
    },
    "tumor_lysis_syndrome": {
        "TUMOUR LYSIS SYNDROME",
    },
    "serious_opportunistic_infections": {
        "PNEUMONIA", "SEPSIS", "SEPTIC SHOCK", "TUBERCULOSIS", "PULMONARY TUBERCULOSIS",
        "DISSEMINATED TUBERCULOSIS", "PNEUMOCYSTIS JIROVECII PNEUMONIA", "ASPERGILLOSIS",
        "BRONCHOPULMONARY ASPERGILLOSIS", "INVASIVE ASPERGILLOSIS", "FUNGAL PNEUMONIA",
        "CYTOMEGALOVIRUS INFECTION", "HERPES ZOSTER", "OPPORTUNISTIC INFECTION",
        "BACTERIAL PNEUMONIA", "ATYPICAL MYCOBACTERIAL INFECTION", "CRYPTOCOCCOSIS",
        "BACTERAEMIA", "UROSEPSIS", "LOWER RESPIRATORY TRACT INFECTION",
    },
    "efficacy_loss_progression": {
        "DRUG INEFFECTIVE", "DISEASE PROGRESSION", "MALIGNANT NEOPLASM PROGRESSION",
        "THERAPEUTIC RESPONSE DECREASED", "THERAPEUTIC PRODUCT EFFECT DECREASED",
        "NEOPLASM PROGRESSION",
    },
}


def openfda_count_fallback(search_expr: str) -> int:
    """OpenFDA count helper with explicit NOT_FOUND->0 vs RuntimeError distinction."""
    r = requests.get(
        "https://api.fda.gov/drug/event.json",
        params={"search": search_expr, "limit": 1},
        timeout=20,
    )
    if r.status_code == 404:
        payload = r.json()
        code = (payload.get("error") or {}).get("code", "")
        if code == "NOT_FOUND":
            return 0
        raise RuntimeError(f"OpenFDA 404 non-NOT_FOUND error: {payload}")
    if r.status_code != 200:
        raise RuntimeError(f"OpenFDA HTTP {r.status_code}: {r.text[:200]}")
    return int(r.json().get("meta", {}).get("results", {}).get("total", 0))


def ensure_qde_zips() -> list[Path]:
    paths: list[Path] = []
    for q in QUARTERS:
        zp = QDE_DIR / f"faers_ascii_{q}.zip"
        if not zp.exists() or zp.stat().st_size < 1_000_000:
            url = f"https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"
            print(f"Downloading official FDA FAERS ASCII {q}...")
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with zp.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
        paths.append(zp)
    return paths


def parse_age_years(age_str: str, unit_str: str) -> float | None:
    if not age_str:
        return None
    try:
        val = float(age_str)
    except ValueError:
        return None
    u = unit_str.strip().upper()
    if u in {"YR", ""}:
        yrs = val
    elif u == "DEC":
        yrs = val * 10.0
    elif u == "MON":
        yrs = val / 12.0
    elif u == "WK":
        yrs = val / 52.1775
    elif u == "DY":
        yrs = val / 365.25
    elif u == "HR":
        yrs = val / 8766.0
    else:
        return None
    return yrs if 0.0 <= yrs <= 120.0 else None


def parse_date_int(dt_str: str) -> int | None:
    s = dt_str.strip()
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    except ValueError:
        return None
    return int(s)


def compute_ror_fisher(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact 2x2 ROR (95% CI), Information Component normal-approximation lower bound (IC025_approx),
    and two-sided Fisher's exact p. Suppresses Haldane a=0 inflation by returning None when a==0 or c==0.
    Note: IC025_approx = log2[(a+0.5)/(E+0.5)] - 1.96 * SE_delta (descriptive normal approximation, not posterior MCMC).
    """
    _, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    n_drug = a + b
    rate_pct = round(100.0 * a / n_drug, 2) if n_drug > 0 else 0.0
    n_total = a + b + c + d
    exp_a = ((a + b) * (a + c)) / n_total if n_total > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_a + 0.5)) if exp_a >= 0 else 0.0
    ic_sd = math.sqrt(1.0 / (a + 0.5) + 1.0 / (exp_a + 0.5)) / math.log(2.0)
    ic025 = round(ic - 1.96 * ic_sd, 3)

    if a == 0 or b == 0 or c == 0 or d == 0:
        return {
            "a": a, "b": b, "c": c, "d": d,
            "n_drug": n_drug, "rate_pct": rate_pct,
            "ror": None, "ci_lo": None, "ci_hi": None,
            "ic025": ic025, "fisher_p": float(pval),
        }
    ror = (a * d) / (b * c)
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_lo = math.exp(math.log(ror) - 1.96 * se)
    ci_hi = math.exp(math.log(ror) + 1.96 * se)
    return {
        "a": a, "b": b, "c": c, "d": d,
        "n_drug": n_drug, "rate_pct": rate_pct,
        "ror": round(ror, 2), "ci_lo": round(ci_lo, 2), "ci_hi": round(ci_hi, 2),
        "ic025": ic025, "fisher_p": float(pval),
    }


def find_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    for n in zf.namelist():
        bn = n.split("/")[-1].upper()
        if bn.startswith(prefix) and bn.endswith(".TXT"):
            return n
    return None


def fetch_dailymed_labels() -> pd.DataFrame:
    """Download verbatim latest 2025-2026 NIH DailyMed SPL XML labels for RET TKIs."""
    targets = [
        ("selpercatinib", "RETEVMO", "RETEVMO"),
        ("pralsetinib", "GAVRETO", "GAVRETO"),
        ("vandetanib", "CAPRELSA", "CAPRELSA"),
        ("cabozantinib_mtc", "COMETRIQ", "COMETRIQ"),
        ("cabozantinib_rcc", "CABOMETYX", "CABOMETYX"),
        ("lenvatinib", "LENVIMA", "LENVIMA"),
    ]
    rows = []
    for drug_key, brand, qterm in targets:
        meta_file = LABEL_DIR / f"{drug_key}_meta.json"
        xml_file = LABEL_DIR / f"{drug_key}.xml"
        if not xml_file.exists() or not meta_file.exists():
            r = requests.get(
                "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
                params={"drug_name": qterm, "pagesize": 10},
                timeout=30,
            )
            r.raise_for_status()
            hits = r.json().get("data", [])
            # Prefer exact brand match in title
            chosen = None
            for h in hits:
                t = (h.get("title") or "").upper()
                if brand in t:
                    chosen = h
                    break
            if not chosen and hits:
                chosen = hits[0]
            if not chosen:
                rows.append({"drug": drug_key, "brand": brand, "setid": "", "published_date": "", "boxed_warning": "", "section_5_warnings": "", "section_7_ddis": ""})
                continue
            setid = chosen["setid"]
            meta_file.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
            xr = requests.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=45)
            xr.raise_for_status()
            xml_file.write_bytes(xr.content)
            time.sleep(0.25)

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        root = ET.fromstring(xml_file.read_bytes())
        ns = {"hl7": "urn:hl7-org:v3"}

        def get_sec_text(loinc_code: str) -> str:
            for sec in root.findall(".//hl7:section", ns):
                code = sec.find("hl7:code", ns)
                if code is not None and code.attrib.get("code") == loinc_code:
                    titles = ["".join(t.itertext()).strip() for t in sec.findall(".//hl7:title", ns)]
                    txt = " ".join(" ".join(sec.itertext()).split())
                    return (" | ".join(t for t in titles if t)[:400] + " || " + txt[:1200]).strip()
            return ""

        boxed = get_sec_text("34066-1")
        sec5 = get_sec_text("43685-7")
        sec7 = get_sec_text("34073-7")
        sec14 = get_sec_text("34092-7")
        eff = ""
        et_el = root.find("hl7:effectiveTime", ns)
        if et_el is not None:
            eff = et_el.attrib.get("value", "")

        rows.append(
            {
                "drug": drug_key,
                "brand": brand,
                "setid": meta.get("setid", ""),
                "published_date": meta.get("published_date", ""),
                "effective_time": eff,
                "title": meta.get("title", ""),
                "has_boxed_warning": bool(boxed),
                "boxed_warning_excerpt": boxed[:500],
                "section_5_excerpt": sec5[:800],
                "section_7_excerpt": sec7[:800],
                "section_14_excerpt": sec14[:400],
            }
        )
    ldf = pd.DataFrame(rows)
    ldf.to_csv(BASE_DIR / "faers_ret_label_audit.csv", index=False)
    return ldf


def main() -> None:
    zips = ensure_qde_zips()
    print(f"=== Pillar 3: Scanning {len(zips)} Official FDA FAERS ASCII Quarters ({QUARTERS[0]}..{QUARTERS[-1]}) ===")

    # PASS 1: Deduplicate every caseid globally by latest (caseversion, fda_dt, primaryid), honoring DELET files
    deleted_cases: set[str] = set()
    latest_case: dict[str, tuple[int, int, int, int, int, float | None, str, str]] = {}

    for qi, zp in enumerate(zips):
        with zipfile.ZipFile(zp) as zf:
            for n in zf.namelist():
                if "DELET" in n.upper() and n.lower().endswith(".txt"):
                    with zf.open(n) as fh:
                        for raw in fh:
                            cid = raw.decode("utf-8", errors="replace").strip()
                            if cid and cid.isdigit():
                                deleted_cases.add(cid)

            demo_m = find_member(zf, "DEMO")
            assert demo_m is not None, f"Missing DEMO in {zp}"
            with zf.open(demo_m) as fh:
                hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                idx_pid = hdr.index("primaryid")
                idx_cid = hdr.index("caseid")
                idx_ver = hdr.index("caseversion")
                idx_fdt = hdr.index("fda_dt")
                idx_age = hdr.index("age")
                idx_acod = hdr.index("age_cod")
                idx_sex = hdr.index("sex")
                idx_ctry = hdr.index("occr_country") if "occr_country" in hdr else -1
                for raw in fh:
                    parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max(idx_pid, idx_cid, idx_ver, idx_fdt, idx_sex):
                        continue
                    cid = parts[idx_cid].strip()
                    if not cid:
                        continue
                    try:
                        pid = int(parts[idx_pid].strip())
                        ver = int(parts[idx_ver].strip() or "0")
                        fdt_s = parts[idx_fdt].strip()[:8]
                        fdt = int(fdt_s) if fdt_s.isdigit() else 0
                        fyr = int(fdt_s[:4]) if len(fdt_s) >= 4 and fdt_s[:4].isdigit() else 0
                    except ValueError:
                        continue
                    prev = latest_case.get(cid)
                    if prev is None or (ver, fdt, pid) > (prev[0], prev[1], prev[2]):
                        age_yr = parse_age_years(parts[idx_age].strip(), parts[idx_acod].strip())
                        sex = parts[idx_sex].strip().upper()
                        ctry = parts[idx_ctry].strip().upper() if idx_ctry >= 0 and idx_ctry < len(parts) else ""
                        latest_case[cid] = (ver, fdt, pid, qi, fyr, age_yr, sex, ctry)

    # Remove FDA-deleted caseids
    n_before_del = len(latest_case)
    for cid in deleted_cases:
        latest_case.pop(cid, None)
    n_deleted_applied = n_before_del - len(latest_case)

    # Map surviving primaryid -> (qi, fyr, age_yr, sex, ctry)
    active_by_q: dict[int, set[int]] = defaultdict(set)
    pid_meta: dict[int, tuple[int, float | None, str, str]] = {}
    for _, (_, _, pid, qi, fyr, age_yr, sex, ctry) in latest_case.items():
        active_by_q[qi].add(pid)
        pid_meta[pid] = (fyr, age_yr, sex, ctry)
    total_global_cases = len(pid_meta)
    print(f"Pass 1 complete: {total_global_cases:,} unique deduplicated FAERS cases ({n_deleted_applied:,} FDA-deleted cases removed).")
    del latest_case

    # PASS 2: Stream INDI, DRUG, REAC, OUTC, THER over surviving primaryids
    # Global cluster counts across all 10M+ cases
    global_ae_counts: Counter[str] = Counter()
    nsclc_pids: set[int] = set()
    thyroid_pids: set[int] = set()
    mtc_pids: set[int] = set()
    # Audit exclusion counters (NEVER hardcoded!)
    audit_excl = Counter()

    # Focal drug case sets (PS only, plus Any-Suspect PS+SS sensitivity sets for dual-suspect DDIs)
    focal_ps_pids: dict[str, set[int]] = {d: set() for d in DRUG_PATTERNS}
    focal_any_suspect_pids: dict[str, set[int]] = {d: set() for d in DRUG_PATTERNS}
    # For every focal-drug case, store: ae_set, comeds_set, is_death, drug_seqs, comed_seqs
    focal_all_pids: set[int] = set()
    pid_aes: dict[int, set[str]] = defaultdict(set)
    pid_comeds: dict[int, set[str]] = defaultdict(set)
    pid_death: set[int] = set()
    # For THER temporal overlap verification on focal cases: retain ALL valid (start, end) intervals per drug sequence
    pid_focal_seqs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_focal_ps_seqs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_comed_seqs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_ther_dates: dict[int, dict[str, list[tuple[int | None, int | None]]]] = defaultdict(lambda: defaultdict(list))
    # Drug-sequence-linked indication audit for focal PS cases
    pid_indi_by_seq: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_all_indi: dict[int, set[str]] = defaultdict(set)
    # Blinded cabozantinib/XL184 SS audit counter
    blinded_cabo_ss_pids: set[int] = set()

    # Stratum AE totals (for NSCLC_Only, Thyroid_MTC_Only, MTC_Only denominators)
    nsclc_ae_counts: Counter[str] = Counter()
    thyroid_ae_counts: Counter[str] = Counter()
    mtc_ae_counts: Counter[str] = Counter()

    # Build PT -> clusters reverse lookup for O(1) REAC classification
    pt_to_clusters: dict[str, list[str]] = defaultdict(list)
    for cl, pts in AE_CLUSTERS.items():
        for pt in pts:
            pt_to_clusters[pt].append(cl)

    for qi, zp in enumerate(zips):
        act = active_by_q.get(qi)
        if not act:
            continue
        q_nsclc_inc: set[int] = set()
        q_nsclc_exc: set[int] = set()
        q_thy_inc: set[int] = set()
        q_thy_exc: set[int] = set()
        q_mtc_inc: set[int] = set()
        q_focal_pids: set[int] = set()

        with zipfile.ZipFile(zp) as zf:
            # 2a. DRUG first: identify focal PS/SS cases + all-role co-medications so INDI only buffers focal cases
            drug_m = find_member(zf, "DRUG")
            if drug_m:
                with zf.open(drug_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_seq = hdr.index("drug_seq")
                    idx_role = hdr.index("role_cod")
                    idx_name = hdr.index("drugname")
                    idx_ai = hdr.index("prod_ai") if "prod_ai" in hdr else -1
                    q_comed_tmp: dict[int, list[tuple[str, str]]] = defaultdict(list)
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(idx_pid, idx_seq, idx_role, idx_name):
                            continue
                        try:
                            pid = int(parts[idx_pid].strip())
                        except ValueError:
                            continue
                        if pid not in act:
                            continue
                        role = parts[idx_role].strip().upper()
                        seq = parts[idx_seq].strip()
                        dtxt = parts[idx_name].strip().upper()
                        if idx_ai >= 0 and idx_ai < len(parts) and parts[idx_ai].strip():
                            dtxt = dtxt + " " + parts[idx_ai].strip().upper()

                        if role in {"PS", "SS"}:
                            if role == "SS" and "BLIND" in dtxt and ("CABOZANTINIB" in dtxt or "XL184" in dtxt or "XL-184" in dtxt):
                                blinded_cabo_ss_pids.add(pid)
                            for dk, pat in DRUG_PATTERNS.items():
                                if pat.search(dtxt):
                                    focal_any_suspect_pids[dk].add(pid)
                                    q_focal_pids.add(pid)
                                    pid_focal_seqs[pid][dk].add(seq)
                                    if role == "PS":
                                        focal_ps_pids[dk].add(pid)
                                        pid_focal_ps_seqs[pid][dk].add(seq)
                        for ck, cpat in COMED_PATTERNS.items():
                            if cpat.search(dtxt):
                                q_comed_tmp[pid].append((ck, seq))
                    for pid in q_focal_pids:
                        for ck, seq in q_comed_tmp.get(pid, []):
                            pid_comeds[pid].add(ck)
                            pid_comed_seqs[pid][ck].add(seq)
            focal_all_pids.update(q_focal_pids)

            # 2b. INDI: classify NSCLC_Only, Thyroid_MTC_Only, MTC_Only (0 mutual overlap between NSCLC and Thyroid)
            indi_m = find_member(zf, "INDI")
            if indi_m:
                with zf.open(indi_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_dseq = hdr.index("indi_drug_seq") if "indi_drug_seq" in hdr else -1
                    idx_pt = hdr.index("indi_pt")
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(idx_pid, idx_pt):
                            continue
                        try:
                            pid = int(parts[idx_pid].strip())
                        except ValueError:
                            continue
                        if pid not in act:
                            continue
                        pt = parts[idx_pt].strip().upper()
                        if not pt:
                            continue
                        if NSCLC_INCLUDE_RE.search(pt):
                            q_nsclc_inc.add(pid)
                        if NSCLC_EXCLUDE_RE.search(pt):
                            q_nsclc_exc.add(pid)
                        if THYROID_INCLUDE_RE.search(pt):
                            q_thy_inc.add(pid)
                            if MTC_ONLY_RE.search(pt):
                                q_mtc_inc.add(pid)
                        if THYROID_EXCLUDE_RE.search(pt):
                            q_thy_exc.add(pid)
                        if pid in q_focal_pids:
                            pid_all_indi[pid].add(pt)
                            if idx_dseq >= 0 and idx_dseq < len(parts):
                                dseq = parts[idx_dseq].strip()
                                if dseq:
                                    pid_indi_by_seq[pid][dseq].add(pt)

            q_nsclc_clean = q_nsclc_inc - q_nsclc_exc
            q_thy_clean = q_thy_inc - q_thy_exc
            q_mtc_clean = q_mtc_inc - q_thy_exc
            audit_excl["nsclc_raw_candidates"] += len(q_nsclc_inc)
            audit_excl["nsclc_excluded_cross_or_benign"] += len(q_nsclc_inc & q_nsclc_exc)
            audit_excl["thyroid_raw_candidates"] += len(q_thy_inc)
            audit_excl["thyroid_excluded_cross_or_benign"] += len(q_thy_inc & q_thy_exc)
            audit_excl["mtc_raw_candidates"] += len(q_mtc_inc)
            audit_excl["mtc_excluded_cross_or_benign"] += len(q_mtc_inc & q_thy_exc)

            # Mutual disjointness sanity assertion: NSCLC_Only and Thyroid_MTC_Only MUST share 0 cases
            assert len(q_nsclc_clean & q_thy_clean) == 0, "Stratum overlap detected between NSCLC_Only and Thyroid_MTC_Only!"

            nsclc_pids.update(q_nsclc_clean)
            thyroid_pids.update(q_thy_clean)
            mtc_pids.update(q_mtc_clean)

            # 2c. REAC: collect matched AE clusters per case (set per pid so duplicate PTs in one case count once)
            reac_m = find_member(zf, "REAC")
            if reac_m:
                q_case_clusters: dict[int, set[str]] = defaultdict(set)
                with zf.open(reac_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_pt = hdr.index("pt")
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(idx_pid, idx_pt):
                            continue
                        try:
                            pid = int(parts[idx_pid].strip())
                        except ValueError:
                            continue
                        if pid not in act:
                            continue
                        pt = parts[idx_pt].strip().upper()
                        cls_list = pt_to_clusters.get(pt)
                        if cls_list:
                            q_case_clusters[pid].update(cls_list)
                for pid, clset in q_case_clusters.items():
                    for cl in clset:
                        global_ae_counts[cl] += 1
                    if pid in q_nsclc_clean:
                        for cl in clset:
                            nsclc_ae_counts[cl] += 1
                    if pid in q_thy_clean:
                        for cl in clset:
                            thyroid_ae_counts[cl] += 1
                    if pid in q_mtc_clean:
                        for cl in clset:
                            mtc_ae_counts[cl] += 1
                    if pid in q_focal_pids:
                        pid_aes[pid].update(clset)

            # 2d. OUTC: record all-cause report-level mortality (OUTC_COD == 'DE') for focal cases
            outc_m = find_member(zf, "OUTC")
            if outc_m and q_focal_pids:
                with zf.open(outc_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_oc = hdr.index("outc_cod")
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(idx_pid, idx_oc):
                            continue
                        try:
                            pid = int(parts[idx_pid].strip())
                        except ValueError:
                            continue
                        if pid in q_focal_pids and parts[idx_oc].strip().upper() == "DE":
                            pid_death.add(pid)

            # 2e. THER: explicit YYYYMMDD start_dt & end_dt for focal drug + co-med temporal overlap verification
            ther_m = find_member(zf, "THER")
            if ther_m and q_focal_pids:
                with zf.open(ther_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_seq = hdr.index("dsg_drug_seq")
                    idx_sdt = hdr.index("start_dt")
                    idx_edt = hdr.index("end_dt")
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(idx_pid, idx_seq, idx_sdt, idx_edt):
                            continue
                        try:
                            pid = int(parts[idx_pid].strip())
                        except ValueError:
                            continue
                        if pid in q_focal_pids:
                            seq = parts[idx_seq].strip()
                            sdt = parse_date_int(parts[idx_sdt])
                            edt = parse_date_int(parts[idx_edt])
                            if sdt is not None or edt is not None:
                                pid_ther_dates[pid][seq].append((sdt, edt))

    print("Pass 2 complete!")
    print(f"  Global deduplicated FAERS cases: N = {total_global_cases:,}")
    print(f"  Strictly NSCLC_Only: N = {len(nsclc_pids):,} (excluded {audit_excl['nsclc_excluded_cross_or_benign']:,} of {audit_excl['nsclc_raw_candidates']:,} raw NSCLC candidates)")
    print(f"  Strictly Thyroid_MTC_Only: N = {len(thyroid_pids):,} (excluded {audit_excl['thyroid_excluded_cross_or_benign']:,} of {audit_excl['thyroid_raw_candidates']:,} raw Thyroid candidates)")
    print(f"  Pure MTC_Only: N = {len(mtc_pids):,} (excluded {audit_excl['mtc_excluded_cross_or_benign']:,} of {audit_excl['mtc_raw_candidates']:,} raw MTC candidates)")

    # 3. Export Cohort Demographics + Year-by-Year Reporting Trend (Weber/Notoriety Audit)
    demo_rows = []
    trend_rows = []
    for dk in DRUG_PATTERNS:
        pset = focal_ps_pids[dk]
        ages = [pid_meta[p][1] for p in pset if pid_meta[p][1] is not None]
        sexes = Counter(pid_meta[p][2] for p in pset)
        n_de = sum(1 for p in pset if p in pid_death)
        n_nsclc = len(pset & nsclc_pids)
        n_thy = len(pset & thyroid_pids)
        n_mtc = len(pset & mtc_pids)
        yrs = Counter(pid_meta[p][0] for p in pset)
        demo_rows.append(
            {
                "drug": dk,
                "global_ps_n": len(pset),
                "nsclc_only_ps_n": n_nsclc,
                "thyroid_mtc_only_ps_n": n_thy,
                "mtc_only_ps_n": n_mtc,
                "median_age_yr": round(float(np.median(ages)), 1) if ages else np.nan,
                "age_nonmissing_n": len(ages),
                "female_pct": round(100.0 * sexes["F"] / max(1, sexes["F"] + sexes["M"]), 1),
                "all_cause_death_n": n_de,
                "all_cause_death_pct": round(100.0 * n_de / max(1, len(pset)), 2),
            }
        )
        for yr in range(2020, 2027):
            yr_pids = [p for p in pset if pid_meta[p][0] == yr]
            trend_rows.append(
                {
                    "drug": dk,
                    "year": yr,
                    "total_ps_cases": len(yr_pids),
                    "nsclc_cases": sum(1 for p in yr_pids if p in nsclc_pids),
                    "thyroid_cases": sum(1 for p in yr_pids if p in thyroid_pids),
                    "strict_chylothorax_n": sum(1 for p in yr_pids if "strict_chylothorax_chylous" in pid_aes.get(p, set())),
                    "strict_qtc_tdp_n": sum(1 for p in yr_pids if "strict_qtc_tdp" in pid_aes.get(p, set())),
                    "hypersensitivity_n": sum(1 for p in yr_pids if "hypersensitivity_reaction" in pid_aes.get(p, set())),
                    "hepatotoxicity_n": sum(1 for p in yr_pids if "hepatotoxicity_dili" in pid_aes.get(p, set())),
                    "serious_opportunistic_infections_n": sum(1 for p in yr_pids if "serious_opportunistic_infections" in pid_aes.get(p, set())),
                }
            )
    demo_df = pd.DataFrame(demo_rows)
    demo_df.to_csv(BASE_DIR / "faers_ret_cohort_demographics.csv", index=False)
    trend_df = pd.DataFrame(trend_rows)
    trend_df.to_csv(BASE_DIR / "faers_ret_temporal_trends.csv", index=False)

    # 4. Disproportionality across 4 Strata (Global, NSCLC_Only, Thyroid_MTC_Only, MTC_Only)
    strata_specs = [
        ("Global", total_global_cases, None, global_ae_counts),
        ("NSCLC_Only", len(nsclc_pids), nsclc_pids, nsclc_ae_counts),
        ("Thyroid_MTC_Only", len(thyroid_pids), thyroid_pids, thyroid_ae_counts),
        ("MTC_Only", len(mtc_pids), mtc_pids, mtc_ae_counts),
    ]
    disp_rows = []
    for sname, s_total, s_pids, s_ae_totals in strata_specs:
        for dk in DRUG_PATTERNS:
            d_pids = focal_ps_pids[dk] if s_pids is None else (focal_ps_pids[dk] & s_pids)
            n_d = len(d_pids)
            if n_d == 0:
                continue
            for cl in AE_CLUSTERS:
                a = sum(1 for p in d_pids if cl in pid_aes.get(p, set()))
                b = n_d - a
                tot_ae = s_ae_totals[cl]
                c = max(0, tot_ae - a)
                d = max(0, (s_total - n_d) - c)
                st = compute_ror_fisher(a, b, c, d)
                n_de_ae = sum(1 for p in d_pids if cl in pid_aes.get(p, set()) and p in pid_death)
                disp_rows.append(
                    {
                        "stratum": sname,
                        "stratum_total_n": s_total,
                        "drug": dk,
                        "ae_cluster": cl,
                        "a_drug_ae": st["a"],
                        "b_drug_no_ae": st["b"],
                        "c_other_ae": st["c"],
                        "d_other_no_ae": st["d"],
                        "n_drug": st["n_drug"],
                        "rate_pct": st["rate_pct"],
                        "ror": st["ror"],
                        "ci_lo": st["ci_lo"],
                        "ci_hi": st["ci_hi"],
                        "ic025": st["ic025"],
                        "fisher_p": st["fisher_p"],
                        "ae_all_cause_death_n": n_de_ae,
                        "ae_all_cause_death_pct": round(100.0 * n_de_ae / a, 1) if a > 0 else np.nan,
                    }
                )
    disp_df = pd.DataFrame(disp_rows)
    # Apply BH-FDR per stratum across all drug x AE raw-float Fisher p-values
    disp_df["bh_fdr_q"] = np.nan
    for sname in disp_df["stratum"].unique():
        mask = disp_df["stratum"] == sname
        disp_df.loc[mask, "bh_fdr_q"] = multipletests(disp_df.loc[mask, "fisher_p"].to_numpy(dtype=float), method="fdr_bh")[1]
    disp_df.to_csv(BASE_DIR / "faers_ret_disproportionality.csv", index=False)

    # 5. Strictly Disjoint (0-overlap) Real-World Fisher DDI Suite + Explicit THER Temporal Overlap Verification
    def check_ther_overlap(pid: int, drug_key: str, comed_key: str) -> tuple[bool, bool]:
        """Return (both_have_explicit_start_and_end, intervals_overlap).
        Strictly requires BOTH explicit calendar-valid 8-digit start_dt AND end_dt for both drugs,
        evaluating ALL retained intervals per drug sequence without overwriting!
        """
        td = pid_ther_dates.get(pid, {})
        d_iv = []
        for s in pid_focal_seqs.get(pid, {}).get(drug_key, set()):
            for sdt, edt in td.get(s, []):
                if sdt is not None and edt is not None and sdt <= edt:
                    d_iv.append((sdt, edt))
        c_iv = []
        for s in pid_comed_seqs.get(pid, {}).get(comed_key, set()):
            for sdt, edt in td.get(s, []):
                if sdt is not None and edt is not None and sdt <= edt:
                    c_iv.append((sdt, edt))
        if not d_iv or not c_iv:
            return False, False
        for ds, de in d_iv:
            for cs, ce in c_iv:
                if max(ds, cs) <= min(de, ce):
                    return True, True
        return True, False

    ddi_specs = [
        # (ddi_id, stratum_name, stratum_pids, drug, comed, exclude_comed_from_both, ae_cluster, role_mode, clinical_rationale)
        ("Selp+ICI_Hypersensitivity_Global_PS", "Global", None, "selpercatinib", "ici", None, "hypersensitivity_reaction", "PS", "Selpercatinib (PS) + any-role ICI (anti-PD-(L)1/CTLA-4) hypersensitivity (RETEVMO s5.6)"),
        ("Selp+ICI_Hypersensitivity_Global_PSSS", "Global", None, "selpercatinib", "ici", None, "hypersensitivity_reaction", "PS_SS", "Selpercatinib (PS+SS) + any-role ICI hypersensitivity sensitivity"),
        ("Selp+ICI_Hypersensitivity_NSCLC_PSSS", "NSCLC_Only", nsclc_pids, "selpercatinib", "ici", None, "hypersensitivity_reaction", "PS_SS", "NSCLC-restricted selpercatinib (PS+SS) + any-role ICI hypersensitivity"),
        ("Selp+ICI_Hepatotoxicity_Global_PS", "Global", None, "selpercatinib", "ici", None, "hepatotoxicity_dili", "PS", "Selpercatinib (PS) + any-role ICI hepatotoxicity (RETEVMO s5.1)"),
        ("Selp+ICI_Hepatotoxicity_Global_PSSS", "Global", None, "selpercatinib", "ici", None, "hepatotoxicity_dili", "PS_SS", "Selpercatinib (PS+SS) + any-role ICI hepatotoxicity sensitivity"),
        ("Pral+ICI_Hypersensitivity_Global_PSSS", "Global", None, "pralsetinib", "ici", None, "hypersensitivity_reaction", "PS_SS", "Class comparator: pralsetinib (PS+SS) + any-role ICI hypersensitivity"),
        ("Pral+ICI_ILD_Global_PSSS", "Global", None, "pralsetinib", "ici", None, "ild_pneumonitis", "PS_SS", "Class comparator: pralsetinib (PS+SS) + any-role ICI ILD/pneumonitis (GAVRETO s5.2)"),
        ("Pral+ICI_Infections_Global_PSSS", "Global", None, "pralsetinib", "ici", None, "serious_opportunistic_infections", "PS_SS", "Class comparator: pralsetinib (PS+SS) + any-role ICI serious infections (GAVRETO Boxed Warning)"),
        ("Selp+PPI_H2RA_EfficacyLoss_Global_PS", "Global", None, "selpercatinib", "ppi_h2ra", None, "efficacy_loss_progression", "PS", "pH-dependent solubility co-reporting (RETEVMO s7.1)"),
        ("Selp+PPI_H2RA_EfficacyLoss_NSCLC_PS", "NSCLC_Only", nsclc_pids, "selpercatinib", "ppi_h2ra", None, "efficacy_loss_progression", "PS", "NSCLC-restricted selpercatinib + acid reducer efficacy loss"),
        ("Selp+CYP3Ai_StrictQTc_Global_PSSS", "Global", None, "selpercatinib", "cyp3a_inhibitor", None, "strict_qtc_tdp", "PS_SS", "CYP3A4 inhibition -> selpercatinib QTc prolongation (RETEVMO s7.1)"),
        ("Selp+CYP3Ai_Hepatotoxicity_Global_PSSS", "Global", None, "selpercatinib", "cyp3a_inhibitor", None, "hepatotoxicity_dili", "PS_SS", "CYP3A4 inhibition -> selpercatinib hepatotoxicity"),
        ("Selp+StrongCYP3AInd_EfficacyLoss_PSSS", "Global", None, "selpercatinib", "strong_cyp3a_inducer", None, "efficacy_loss_progression", "PS_SS", "Strict FDA strong CYP3A4 inducer -> selpercatinib efficacy loss"),
        ("Pral+CYP3Ai_Cytopenias_Global_PS", "Global", None, "pralsetinib", "cyp3a_inhibitor", None, "cytopenias_myelosuppression", "PS", "CYP3A4 inhibition -> pralsetinib myelosuppression"),
        ("Pral+CYP3Ai_Infections_Global_PS", "Global", None, "pralsetinib", "cyp3a_inhibitor", None, "serious_opportunistic_infections", "PS", "CYP3A4 inhibition -> pralsetinib serious infections"),
        ("Selp+QTcMeds_All_StrictQTc_PSSS", "Global", None, "selpercatinib", "qtc_all", None, "strict_qtc_tdp", "PS_SS", "Selpercatinib (PS+SS) + any-role QTc co-medications (all Known-Risk)"),
        ("Selp+QTcMeds_NoClass3_StrictQTc_PSSS", "Global", None, "selpercatinib", "qtc_no_class3", "class3_antiarrhythmic", "strict_qtc_tdp", "PS_SS", "Sensitivity excluding Class IA/IC/III antiarrhythmics (PS+SS)"),
        ("Vand+QTcMeds_All_StrictQTc_PSSS", "Global", None, "vandetanib", "qtc_all", None, "strict_qtc_tdp", "PS_SS", "Vandetanib Boxed Warning (PS+SS) + any-role QTc co-medications (all Known-Risk)"),
        ("Vand+QTcMeds_NoClass3_StrictQTc_PSSS", "Global", None, "vandetanib", "qtc_no_class3", "class3_antiarrhythmic", "strict_qtc_tdp", "PS_SS", "Vandetanib sensitivity excluding Class IA/IC/III antiarrhythmics (PS+SS)"),
        ("NegCtrl_Selp+Statin_Chylothorax_PS", "Global", None, "selpercatinib", "statin_negctrl", None, "strict_chylothorax_chylous", "PS", "Negative control: statin co-med on chylothorax"),
        ("NegCtrl_Selp+Statin_Hypersens_PS", "Global", None, "selpercatinib", "statin_negctrl", None, "hypersensitivity_reaction", "PS", "Negative control: statin co-med on hypersensitivity"),
    ]

    ddi_rows = []
    for did, sname, spids, dk, ck, excl_ck, cl, rmode, rat in ddi_specs:
        src_map = focal_ps_pids if rmode == "PS" else focal_any_suspect_pids
        base_set = src_map[dk] if spids is None else (src_map[dk] & spids)
        if excl_ck:
            base_set = {p for p in base_set if excl_ck not in pid_comeds.get(p, set())}
        exposed = {p for p in base_set if ck in pid_comeds.get(p, set())}
        unexposed = base_set - exposed
        # Strictly disjoint assertion (ZERO shared cases!)
        assert len(exposed & unexposed) == 0, f"DDI overlap detected for {did}!"

        a = sum(1 for p in exposed if cl in pid_aes.get(p, set()))
        b = len(exposed) - a
        c = sum(1 for p in unexposed if cl in pid_aes.get(p, set()))
        d = len(unexposed) - c
        st = compute_ror_fisher(a, b, c, d)

        # All-cause report-level mortality & explicit THER overlap inside exposed AE cases
        exp_ae_pids = [p for p in exposed if cl in pid_aes.get(p, set())]
        exp_de = sum(1 for p in exp_ae_pids if p in pid_death)
        ther_complete = 0
        ther_overlap = 0
        for p in exp_ae_pids:
            comp, ov = check_ther_overlap(p, dk, ck)
            if comp:
                ther_complete += 1
            if ov:
                ther_overlap += 1

        ddi_rows.append(
            {
                "ddi_id": did,
                "stratum": sname,
                "role_mode": rmode,
                "drug": dk,
                "comed": ck,
                "excluded_confounder": excl_ck or "None",
                "ae_cluster": cl,
                "a_exp_ae": a,
                "n_exposed": len(exposed),
                "exp_rate_pct": round(100.0 * a / len(exposed), 2) if len(exposed) else 0.0,
                "c_unexp_ae": c,
                "n_unexposed": len(unexposed),
                "unexp_rate_pct": round(100.0 * c / len(unexposed), 2) if len(unexposed) else 0.0,
                "or": st["ror"],
                "ci_lo": st["ci_lo"],
                "ci_hi": st["ci_hi"],
                "fisher_p": st["fisher_p"],
                "exp_ae_all_cause_death_n": exp_de,
                "exp_ae_all_cause_death_pct": round(100.0 * exp_de / a, 1) if a > 0 else np.nan,
                "ther_both_dates_n": ther_complete,
                "ther_overlap_n": ther_overlap,
                "rationale": rat,
            }
        )
    ddi_df = pd.DataFrame(ddi_rows)
    ddi_df["bh_fdr_q"] = multipletests(ddi_df["fisher_p"].to_numpy(dtype=float), method="fdr_bh")[1]
    ddi_df.to_csv(BASE_DIR / "faers_ret_ddi_summary.csv", index=False)

    # 5b. Strictly Disjoint Head-to-Head Within-Class Drug Contrasts (PS only, 0 shared cases!)
    h2h_specs = [
        ("Selp_vs_Pral_Hepatotoxicity_NSCLC", "NSCLC_Only", nsclc_pids, "selpercatinib", "pralsetinib", "hepatotoxicity_dili"),
        ("Selp_vs_Pral_Hepatotoxicity_Thyroid", "Thyroid_MTC_Only", thyroid_pids, "selpercatinib", "pralsetinib", "hepatotoxicity_dili"),
        ("Selp_vs_Pral_Hypersensitivity_NSCLC", "NSCLC_Only", nsclc_pids, "selpercatinib", "pralsetinib", "hypersensitivity_reaction"),
        ("Selp_vs_Pral_StrictQTc_Global", "Global", None, "selpercatinib", "pralsetinib", "strict_qtc_tdp"),
        ("Selp_vs_Pral_StrictChylothorax_Global", "Global", None, "selpercatinib", "pralsetinib", "strict_chylothorax_chylous"),
        ("Pral_vs_Selp_ILD_NSCLC", "NSCLC_Only", nsclc_pids, "pralsetinib", "selpercatinib", "ild_pneumonitis"),
        ("Pral_vs_Selp_Cytopenias_NSCLC", "NSCLC_Only", nsclc_pids, "pralsetinib", "selpercatinib", "cytopenias_myelosuppression"),
        ("Pral_vs_Selp_Infections_Global", "Global", None, "pralsetinib", "selpercatinib", "serious_opportunistic_infections"),
        ("Pral_vs_Selp_Infections_NSCLC", "NSCLC_Only", nsclc_pids, "pralsetinib", "selpercatinib", "serious_opportunistic_infections"),
        ("Pral_vs_Selp_Infections_Thyroid", "Thyroid_MTC_Only", thyroid_pids, "pralsetinib", "selpercatinib", "serious_opportunistic_infections"),
        ("Vand_vs_Selp_StrictQTc_MTC", "MTC_Only", mtc_pids, "vandetanib", "selpercatinib", "strict_qtc_tdp"),
        ("Lenv_vs_Selp_Hypertension_Thyroid", "Thyroid_MTC_Only", thyroid_pids, "lenvatinib", "selpercatinib", "hypertension_crisis"),
    ]
    h2h_rows = []
    for hid, sname, spids, d1, d2, cl in h2h_specs:
        s1 = focal_ps_pids[d1] if spids is None else (focal_ps_pids[d1] & spids)
        s2 = focal_ps_pids[d2] if spids is None else (focal_ps_pids[d2] & spids)
        # Remove any co-reported overlap so cohorts are 100% disjoint
        overlap = s1 & s2
        s1_c = s1 - overlap
        s2_c = s2 - overlap
        assert len(s1_c & s2_c) == 0
        a = sum(1 for p in s1_c if cl in pid_aes.get(p, set()))
        b = len(s1_c) - a
        c = sum(1 for p in s2_c if cl in pid_aes.get(p, set()))
        d = len(s2_c) - c
        st = compute_ror_fisher(a, b, c, d)
        h2h_rows.append(
            {
                "contrast_id": hid,
                "stratum": sname,
                "drug1": d1,
                "drug2": d2,
                "ae_cluster": cl,
                "excluded_overlap_n": len(overlap),
                "a_drug1_ae": a,
                "n_drug1": len(s1_c),
                "rate1_pct": round(100.0 * a / max(1, len(s1_c)), 2),
                "c_drug2_ae": c,
                "n_drug2": len(s2_c),
                "rate2_pct": round(100.0 * c / max(1, len(s2_c)), 2),
                "or": st["ror"],
                "ci_lo": st["ci_lo"],
                "ci_hi": st["ci_hi"],
                "fisher_p": st["fisher_p"],
            }
        )
    h2h_df = pd.DataFrame(h2h_rows)
    h2h_df["bh_fdr_q"] = multipletests(h2h_df["fisher_p"].to_numpy(dtype=float), method="fdr_bh")[1]
    h2h_df.to_csv(BASE_DIR / "faers_ret_head_to_head.csv", index=False)

    # Drug-sequence-linked indication sensitivity audit for focal PS cases
    seq_link_audit: dict[str, dict[str, int]] = {}
    for dk in ["selpercatinib", "pralsetinib"]:
        ns_set = focal_ps_pids[dk] & nsclc_pids
        th_set = focal_ps_pids[dk] & thyroid_pids
        ns_unlinked = 0
        for p in ns_set:
            ps_pts = set().union(*(pid_indi_by_seq[p].get(s, set()) for s in pid_focal_ps_seqs[p].get(dk, set())))
            if not any(NSCLC_INCLUDE_RE.search(pt) for pt in ps_pts):
                ns_unlinked += 1
        th_unlinked = 0
        for p in th_set:
            ps_pts = set().union(*(pid_indi_by_seq[p].get(s, set()) for s in pid_focal_ps_seqs[p].get(dk, set())))
            if not any(THYROID_INCLUDE_RE.search(pt) for pt in ps_pts):
                th_unlinked += 1
        seq_link_audit[dk] = {
            "nsclc_ps_total": len(ns_set),
            "nsclc_ps_seq_unlinked": ns_unlinked,
            "thyroid_ps_total": len(th_set),
            "thyroid_ps_seq_unlinked": th_unlinked,
        }
    print(f"\nDrug-Sequence-Linked PS Indication Sensitivity Audit: {seq_link_audit}")
    print(f"Blinded cabozantinib/XL184 SS reports detected (disclosed): {len(blinded_cabo_ss_pids)}")

    # Save stratum exclusion audit summary
    audit_meta = {
        "quarters": QUARTERS,
        "n_quarters": len(QUARTERS),
        "global_dedup_cases": total_global_cases,
        "fda_deleted_cases_applied": n_deleted_applied,
        "nsclc_only_n": len(nsclc_pids),
        "thyroid_mtc_only_n": len(thyroid_pids),
        "mtc_only_n": len(mtc_pids),
        "exclusion_audit": dict(audit_excl),
        "drug_seq_linked_ps_audit": seq_link_audit,
        "blinded_cabozantinib_ss_n": len(blinded_cabo_ss_pids),
    }
    (CACHE_DIR / "faers_ret_audit_meta.json").write_text(json.dumps(audit_meta, indent=2), encoding="utf-8")

    # 6. Fetch verbatim 2025-2026 NIH DailyMed XML labels
    print("\nFetching verbatim NIH DailyMed FDA prescribing labels...")
    ldf = fetch_dailymed_labels()

    # Print crisp summaries
    print("\n=== Cohort Demographics (2020Q1-2026Q3) ===")
    print(demo_df.to_string(index=False))

    print("\n=== Key Disproportionality Highlights (NSCLC_Only & Thyroid_MTC_Only) ===")
    key_aes = [
        "strict_chylothorax_chylous", "hypertension_crisis", "strict_qtc_tdp",
        "hepatotoxicity_dili", "ild_pneumonitis", "hypersensitivity_reaction",
        "hemorrhage", "cytopenias_myelosuppression", "hypothyroidism",
    ]
    for st_name in ["NSCLC_Only", "Thyroid_MTC_Only", "MTC_Only"]:
        print(f"\n--- {st_name} ---")
        sub = disp_df[(disp_df["stratum"] == st_name) & (disp_df["ae_cluster"].isin(key_aes))][
            ["drug", "ae_cluster", "a_drug_ae", "n_drug", "rate_pct", "ror", "ci_lo", "ci_hi", "bh_fdr_q", "ae_all_cause_death_pct"]
        ]
        print(sub[sub["a_drug_ae"] >= 3].sort_values(["ae_cluster", "ror"], ascending=[True, False]).to_string(index=False))

    print("\n=== Strictly Disjoint Head-to-Head Within-Class Contrasts (PS Only) ===")
    print(h2h_df[["contrast_id", "a_drug1_ae", "n_drug1", "rate1_pct", "c_drug2_ae", "n_drug2", "rate2_pct", "or", "ci_lo", "ci_hi", "bh_fdr_q"]].to_string(index=False))
    print("\n=== Strictly Disjoint Fisher DDI Summary ===")
    print(
        ddi_df[
            ["ddi_id", "a_exp_ae", "n_exposed", "exp_rate_pct", "c_unexp_ae", "n_unexposed", "unexp_rate_pct", "or", "ci_lo", "ci_hi", "bh_fdr_q", "ther_overlap_n", "ther_both_dates_n"]
        ].to_string(index=False)
    )
    print("\n=== DailyMed FDA Labels Retrieved ===")
    print(ldf[["drug", "brand", "published_date", "effective_time", "has_boxed_warning"]].to_string(index=False))


if __name__ == "__main__":
    main()
