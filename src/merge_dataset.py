"""Merge per-paper verified JSON files into one CSV dataset.

Usage: python src/merge_dataset.py
Reads data/extraction/verified/*.json (falls back to data/extraction/raw/*.json for papers with no
verified file, marking them verify_status="not_verified") and writes
data/processed/pet_glycolysis_dataset.csv plus a short summary to stdout.
"""
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "extraction", "raw")
VER = os.path.join(ROOT, "data", "extraction", "verified")
OUT = os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv")

COLUMNS = [
    "paper_id", "doi", "title", "year", "source_location", "source_type", "original_citation",
    "catalyst_name", "catalyst_formula", "catalyst_class", "homogeneous", "support", "active_metals",
    "metal_loading_wt_pct", "catalyst_prep_method", "calcination_temp_C",
    "bet_area_m2g", "pore_size_nm", "particle_size_nm", "acid_sites_mmolg", "base_sites_mmolg",
    "pet_source", "pet_particle_size_mm", "pet_mass_g", "eg_mass_g", "eg_volume_mL",
    "pet_eg_ratio_raw", "eg_to_pet_mass_ratio", "catalyst_loading_raw", "catalyst_wt_pct_of_pet",
    "temperature_C", "time_min", "pressure_or_atmosphere", "reactor", "heating_mode", "cosolvent",
    "pet_conversion_pct", "bhet_yield_pct", "yield_type", "cycle_number",
    "verify_status", "verify_note", "verbatim_evidence", "notes",
]


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  !! could not read {os.path.basename(path)}: {e}")
        return []
    if isinstance(data, dict):  # tolerate {"rows": [...]}
        data = data.get("rows", [])
    return [r for r in data if isinstance(r, dict)]


def main():
    rows, extra_keys = [], set()
    ids = sorted({os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(RAW, "*.json")) + glob.glob(os.path.join(VER, "*.json"))})
    for pid in ids:
        vpath, rpath = os.path.join(VER, pid + ".json"), os.path.join(RAW, pid + ".json")
        if os.path.exists(vpath):
            part = load(vpath)
        else:
            part = load(rpath)
            for r in part:
                r.setdefault("verify_status", "not_verified")
        for r in part:
            r.setdefault("paper_id", pid)
            extra_keys.update(k for k in r if k not in COLUMNS)
        rows.extend(part)

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})

    def count(key):
        c = {}
        for r in rows:
            c[str(r.get(key))] = c.get(str(r.get(key)), 0) + 1
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    usable = [r for r in rows if r.get("bhet_yield_pct") not in (None, "") and r.get("temperature_C") not in (None, "")]
    print(f"papers: {len(ids)}  rows: {len(rows)}  rows with yield+temperature: {len(usable)}")
    print("verify_status:", count("verify_status"))
    print("catalyst_class:", count("catalyst_class"))
    print("source_type:", count("source_type"))
    for col in ["time_min", "eg_to_pet_mass_ratio", "catalyst_wt_pct_of_pet", "bet_area_m2g", "base_sites_mmolg", "pet_conversion_pct"]:
        filled = sum(1 for r in rows if r.get(col) not in (None, ""))
        print(f"  {col}: {filled}/{len(rows)} filled")
    if extra_keys:
        print("ignored unexpected keys:", sorted(extra_keys))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
