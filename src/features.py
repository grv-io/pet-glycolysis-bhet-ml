"""Turn the literature CSV into a numeric feature table for BHET-yield models.

The catalyst is described by what it is made of (element descriptors from
pymatgen) and how it is built (class, support, homogeneous, BET, acid/base
sites), so a catalyst the model has never seen still gets a meaningful vector.
"""
import re

import numpy as np
import pandas as pd
from pymatgen.core import Element

# Metals we accept when parsing a catalyst formula (avoids reading "DBU" as U, etc.).
METALS = {
    "Li", "Na", "K", "Cs", "Mg", "Ca", "Sr", "Ba", "Al", "Ga", "Si", "Ge", "Sn", "Pb", "Sb", "Bi",
    "Ti", "Zr", "V", "Nb", "Cr", "Mo", "W", "Mn", "Fe", "Co", "Ni", "Cu", "Ag", "Zn", "Cd", "Pd",
    "Pt", "Ce", "La", "Gd",
}
ALKALI = {"Li", "Na", "K", "Cs"}
ALKALINE_EARTH = {"Mg", "Ca", "Sr", "Ba"}

NUMERIC = [
    "temperature_C", "eg_to_pet_mass_ratio", "catalyst_wt_pct_of_pet", "bet_area_m2g",
    "acid_sites_mmolg", "base_sites_mmolg", "particle_size_nm", "calcination_temp_C",
    "pet_particle_size_mm", "cycle_number",
]
CLASSES = [
    "metal_oxide", "mixed_oxide", "spinel_ferrite", "LDH_hydrotalcite", "supported_metal_or_oxide",
    "metal_salt_homogeneous", "organocatalyst", "ionic_liquid", "DES", "polyoxometalate",
    "biomass_or_waste_derived", "MOF", "zeolite_or_clay", "carbon_based", "none_blank", "other",
]


def metals_of(row):
    """Metal symbols from active_metals, else parsed from the catalyst formula."""
    src = row.get("active_metals")
    if isinstance(src, str) and src.strip():
        toks = re.split(r"[,;/\s+]+", src)
    else:
        toks = re.findall(r"[A-Z][a-z]?", str(row.get("catalyst_formula") or ""))
    return sorted({t for t in toks if t in METALS})


def _elem_props(sym):
    e = Element(sym)
    ox = e.common_oxidation_states or e.oxidation_states or (0,)
    return {
        "X": float(e.X),
        "radius": float(e.average_ionic_radius) if e.average_ionic_radius else np.nan,
        "row": float(e.row),
        "group": float(e.group),
        "ox": float(max(ox)),
        "mass": float(e.atomic_mass),
    }


_CACHE = {}


def element_features(metals):
    out = {"n_metals": len(metals)}
    keys = ["X", "radius", "row", "group", "ox", "mass"]
    if not metals:
        for k in keys:
            for s in ("mean", "max", "min"):
                out[f"m_{k}_{s}"] = np.nan
    else:
        props = [_CACHE.setdefault(m, _elem_props(m)) for m in metals]
        for k in keys:
            v = np.array([p[k] for p in props], dtype=float)
            out[f"m_{k}_mean"], out[f"m_{k}_max"], out[f"m_{k}_min"] = np.nanmean(v), np.nanmax(v), np.nanmin(v)
    out["has_alkali"] = float(any(m in ALKALI for m in metals))
    out["has_alk_earth"] = float(any(m in ALKALINE_EARTH for m in metals))
    out["has_transition"] = float(any(_CACHE.setdefault(m, _elem_props(m))["group"] in range(3, 13) for m in metals))
    out["has_Zn"] = float("Zn" in metals)
    return out


def catalyst_key(row):
    """Identity used for leave-one-catalyst-out grouping."""
    s = str(row.get("catalyst_formula") or row.get("catalyst_name") or "unknown").lower()
    return re.sub(r"[\s\-_·•.]+", "", s)


def mol_pct(raw):
    """Catalyst loading given in mol% (or n/n %) of PET repeat units, else NaN."""
    s = str(raw or "").lower()
    if "mol" not in s and "n/n" not in s:
        return np.nan
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:mol\s*)?%", s) or re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def to_bool(x):
    if isinstance(x, str):
        return {"true": 1.0, "false": 0.0}.get(x.strip().lower(), np.nan)
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return np.nan


def build(df, target="bhet_yield_pct"):
    """Return X (DataFrame), y (Series), meta (DataFrame with groups and ids)."""
    d = df[df[target].notna() & df["temperature_C"].notna()].copy()
    d = d[(d[target] >= 0) & (d[target] <= 100.5)]
    X = pd.DataFrame(index=d.index)
    for c in NUMERIC:
        X[c] = pd.to_numeric(d[c], errors="coerce")
    X["catalyst_mol_pct"] = d["catalyst_loading_raw"].map(mol_pct)
    X["log10_time_min"] = np.log10(pd.to_numeric(d["time_min"], errors="coerce").clip(lower=0.5))
    X["homogeneous"] = d["homogeneous"].map(to_bool)
    X["microwave"] = (d["heating_mode"].astype(str).str.lower() == "microwave").astype(float)
    X["has_support"] = d["support"].notna().astype(float)
    X["src_dataset"] = (d["source_type"] == "dataset").astype(float)
    X["src_review"] = (d["source_type"] == "review_table").astype(float)
    X["pet_colored_or_mixed"] = d["pet_source"].isin(["colored_bottle", "mixed", "fiber"]).astype(float)
    for c in CLASSES:
        X[f"cls_{c}"] = (d["catalyst_class"] == c).astype(float)
    ef = pd.DataFrame([element_features(metals_of(r)) for _, r in d.iterrows()], index=d.index)
    X = pd.concat([X, ef], axis=1)
    meta = pd.DataFrame({
        "paper_id": d["paper_id"],
        "catalyst_key": [catalyst_key(r) for _, r in d.iterrows()],
        "catalyst_name": d["catalyst_formula"].fillna(d["catalyst_name"]),
        "catalyst_class": d["catalyst_class"],
    }, index=d.index)
    return X, d[target].astype(float), meta
