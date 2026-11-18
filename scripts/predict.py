"""Predict BHET yield for a (possibly new) catalyst with an uncertainty band.

The band comes from 20 bootstrap XGBoost models trained on the cleaned
metal-heterogeneous subset (resampling whole papers), so it widens where the
literature disagrees or is thin.

Edit CATALYST / GRID below, then: python model/predict.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from clean import clean  # noqa: E402
from features import build  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CATALYST = {  # your catalyst, described the same way as the dataset rows
    "catalyst_formula": "ZnO-MgO", "catalyst_name": "ZnO-MgO (1:1, co-precipitated)",
    "catalyst_class": "mixed_oxide", "homogeneous": "False", "active_metals": "Zn,Mg", "support": None,
    "calcination_temp_C": 500, "bet_area_m2g": 30, "particle_size_nm": 25,
    "acid_sites_mmolg": None, "base_sites_mmolg": None, "pet_source": "bottle", "heating_mode": "conventional",
    "source_type": "original", "cycle_number": 1, "pet_particle_size_mm": None, "catalyst_loading_raw": "4 wt%",
}
GRID = {"temperature_C": [160, 170, 180, 190, 197], "time_min": [30, 60, 120, 240, 600],
        "eg_to_pet_mass_ratio": [6.0], "catalyst_wt_pct_of_pet": [4.0]}

df = clean(pd.read_csv(os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv")), verbose=False)
X, y, meta = build(df)
keep = (X.homogeneous != 1) & (X.n_metals > 0) & ~meta.catalyst_class.isin(
    ["ionic_liquid", "DES", "organocatalyst", "metal_salt_homogeneous", "none_blank"])
X, y, meta = X[keep], y[keep], meta[keep]
w = 1.0 / np.sqrt(meta.groupby("paper_id")["paper_id"].transform("count").to_numpy())

grid = pd.MultiIndex.from_product(GRID.values(), names=GRID.keys()).to_frame(index=False)
q = pd.DataFrame([{**CATALYST, **r, "bhet_yield_pct": 0.0} for r in grid.to_dict("records")])
for c in df.columns:
    if c not in q:
        q[c] = np.nan
Xq, _, _ = build(q)
Xq = Xq[X.columns]

papers = meta.paper_id.unique()
preds = []
for b in range(20):
    rng = np.random.default_rng(b)
    pick = rng.choice(papers, len(papers), replace=True)  # bootstrap whole papers
    idx = np.concatenate([np.where(meta.paper_id.to_numpy() == p)[0] for p in pick])
    m = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, random_state=b)
    m.fit(X.iloc[idx], y.iloc[idx], sample_weight=w[idx])
    preds.append(np.clip(m.predict(Xq), 0, 100))
P = np.array(preds)
grid["pred_yield"] = P.mean(0).round(1)
grid["low_10pct"] = np.percentile(P, 10, axis=0).round(1)
grid["high_90pct"] = np.percentile(P, 90, axis=0).round(1)
print(f"Catalyst: {CATALYST['catalyst_name']}  (EG:PET {GRID['eg_to_pet_mass_ratio']}, loading {GRID['catalyst_wt_pct_of_pet']} wt%)")
print(grid.pivot(index="temperature_C", columns="time_min", values="pred_yield").to_string())
print("\n80% band (low-high) at 180 C:")
print(grid[grid.temperature_C == 180][["time_min", "pred_yield", "low_10pct", "high_90pct"]].to_string(index=False))
grid.to_csv(os.path.join(ROOT, "experiments_log", "prediction_ZnO-MgO.csv"), index=False)
