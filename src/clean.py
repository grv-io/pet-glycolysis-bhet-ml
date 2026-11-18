"""Cleaning rules applied before modelling. Each rule is counted so the report can say what was dropped."""
import pandas as pd


def clean(df, verbose=True):
    d = df.copy()
    log = []

    def drop(mask, why):
        n = int(mask.sum())
        log.append((why, n))
        return d[~mask]

    name = d["catalyst_formula"].fillna(d["catalyst_name"]).astype(str).str.lower()
    d = drop(name.str.contains("unspecified|not specified|unknown"), "catalyst not specified")
    d = drop(d["time_min"].isna(), "reaction time missing")
    d = drop(pd.to_numeric(d["cycle_number"], errors="coerce").fillna(1) > 1, "recycle runs (cycle > 1)")
    key = ["paper_id", "catalyst_formula", "temperature_C", "time_min", "eg_to_pet_mass_ratio",
           "catalyst_loading_raw", "pressure_or_atmosphere", "bhet_yield_pct"]
    d = drop(d.duplicated(subset=key, keep="first"), "exact duplicates")
    if verbose:
        for why, n in log:
            print(f"  dropped {n:4d}  {why}")
        print(f"  kept {len(d)} of {len(df)} rows")
    return d
