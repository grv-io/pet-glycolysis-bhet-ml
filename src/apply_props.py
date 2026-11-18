"""Fill missing catalyst-property cells in the dataset from data/extraction/catalyst_properties/*.json.

Only empty cells are filled (existing verified values are never overwritten).
Matching is by paper_id + normalised catalyst_formula / catalyst_name.
Run after merge_dataset.py:  python src/apply_props.py
"""
import glob
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv")
FIELDS = ["bet_area_m2g", "pore_size_nm", "particle_size_nm", "acid_sites_mmolg", "base_sites_mmolg",
          "calcination_temp_C", "metal_loading_wt_pct", "active_metals", "support"]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


d = pd.read_csv(CSV, encoding="utf-8-sig")
d[FIELDS] = d[FIELDS].astype(object)
before = d[FIELDS].notna().sum()
unmatched = []
for path in sorted(glob.glob(os.path.join(ROOT, "data", "extraction", "catalyst_properties", "P*.json"))):
    pid = os.path.splitext(os.path.basename(path))[0]
    try:
        props = json.load(open(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print("skip", pid, e)
        continue
    rows = d.paper_id == pid
    for p in props:
        keys = {norm(p.get("catalyst_formula")), norm(p.get("catalyst_name"))} - {"", "none", "nan"}
        m = rows & (d.catalyst_formula.map(norm).isin(keys) | d.catalyst_name.map(norm).isin(keys))
        if not m.any():
            unmatched.append((pid, p.get("catalyst_formula")))
            continue
        for f in FIELDS:
            v = p.get(f)
            if v is None or v == "":
                continue
            if f not in ("active_metals", "support"):
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
            d.loc[m & d[f].isna(), f] = v
d.to_csv(CSV, index=False, encoding="utf-8-sig")
after = d[FIELDS].notna().sum()
print(pd.DataFrame({"before": before, "after": after, "added": after - before}).to_string())
if unmatched:
    print("unmatched catalysts:", unmatched)
