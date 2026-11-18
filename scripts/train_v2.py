"""v2: physics-aware models, compared against the v1 XGBoost on the same splits.

  xgb_v1        - plain XGBoost (as in train_baseline.py)
  xgb_monotone  - XGBoost + Arrhenius "equivalent time" feature + monotone
                  constraints (yield never falls when T, time, loading or EG rise)
  kinetic_hybrid- Y = Ymax * (1 - exp(-k t)),  k = A exp(-Ea/R (1/T - 1/Tref)) * loading^a
                  A small neural net maps catalyst features -> (ln A, Ea, Ymax).

Usage: python model/train_v2.py [all|no_birmingham|metal_heterogeneous]
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from clean import clean  # noqa: E402
from features import build  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(8)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_GAS, T_REF, EA0 = 8.314e-3, 453.15, 100.0  # kJ/mol/K, K (180 C), kJ/mol prior

SUBSET = sys.argv[1] if len(sys.argv) > 1 else "metal_heterogeneous"
print("cleaning:")
df = clean(pd.read_csv(os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv")))
X, y, meta = build(df)
if SUBSET == "no_birmingham":
    keep = meta.paper_id != "P023"
elif SUBSET == "metal_heterogeneous":
    keep = (X.homogeneous != 1) & (X.n_metals > 0) & ~meta.catalyst_class.isin(
        ["ionic_liquid", "DES", "organocatalyst", "metal_salt_homogeneous", "none_blank"])
else:
    keep = pd.Series(True, index=X.index)
X, y, meta = X[keep], y[keep], meta[keep]
TK = X.temperature_C.to_numpy() + 273.15
X["log10_teq"] = X.log10_time_min - EA0 / (R_GAS * np.log(10)) * (1 / TK - 1 / T_REF)
w = 1.0 / np.sqrt(meta.groupby("paper_id")["paper_id"].transform("count").to_numpy())
print(f"subset={SUBSET} rows={len(X)} papers={meta.paper_id.nunique()} catalysts={meta.catalyst_key.nunique()}")

MONO = {"temperature_C": 1, "log10_time_min": 1, "log10_teq": 1, "catalyst_wt_pct_of_pet": 1,
        "catalyst_mol_pct": 1, "eg_to_pet_mass_ratio": 1}
COND = ["temperature_C", "log10_time_min", "log10_teq", "catalyst_wt_pct_of_pet", "catalyst_mol_pct",
        "eg_to_pet_mass_ratio", "cycle_number", "microwave"]


def xgb_fit(Xtr, ytr, wtr, mono):
    cols = [c for c in Xtr.columns if c != "log10_teq"] if not mono else list(Xtr.columns)
    kw = dict(monotone_constraints={c: MONO[c] for c in cols if c in MONO}) if mono else {}
    m = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, random_state=0, **kw)
    m.fit(Xtr[cols], ytr, sample_weight=wtr)
    return lambda Xte: m.predict(Xte[cols])


class Hybrid(torch.nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, 32), torch.nn.SiLU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 3))
        self.a_load = torch.nn.Parameter(torch.tensor(0.5))  # loading order
        self.ln_k0 = torch.nn.Parameter(torch.tensor(np.log(1 / 60.0), dtype=torch.float32))

    def forward(self, z, T, t, load):
        o = self.net(z)
        ln_k = self.ln_k0 + o[:, 0]
        Ea = EA0 * torch.exp(0.3 * torch.tanh(o[:, 1]))          # 74-135 kJ/mol
        ymax = 100 * torch.sigmoid(1.5 + o[:, 2])
        k = torch.exp(ln_k - Ea / R_GAS * (1 / T - 1 / T_REF)) * torch.pow(load, torch.relu(self.a_load))
        return ymax * (1 - torch.exp(-k * t))


def hybrid_fit(Xtr, ytr, wtr, seeds=(0, 1, 2)):
    cat_cols = [c for c in Xtr.columns if c not in ("temperature_C", "log10_time_min", "log10_teq")]
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr[cat_cols])
    sc = StandardScaler().fit(imp.transform(Xtr[cat_cols]))
    load_med = np.nanmedian(Xtr.catalyst_wt_pct_of_pet) if Xtr.catalyst_wt_pct_of_pet.notna().any() else 1.0

    def tensors(Xd):
        z = torch.tensor(np.nan_to_num(sc.transform(imp.transform(Xd[cat_cols]))), dtype=torch.float32)
        T = torch.tensor(Xd.temperature_C.to_numpy() + 273.15, dtype=torch.float32)
        t = torch.tensor(10 ** Xd.log10_time_min.to_numpy(), dtype=torch.float32)
        L = Xd.catalyst_wt_pct_of_pet.fillna(load_med).clip(lower=0.05).to_numpy() / load_med
        return z, T, t, torch.tensor(L, dtype=torch.float32)

    z, T, t, L = tensors(Xtr)
    yt = torch.tensor(ytr.to_numpy(), dtype=torch.float32)
    wt = torch.tensor(wtr / wtr.mean(), dtype=torch.float32)
    models = []
    for s in seeds:
        torch.manual_seed(s)
        m = Hybrid(z.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(1500):
            opt.zero_grad()
            loss = (wt * (m(z, T, t, L) - yt) ** 2).mean()
            loss.backward()
            opt.step()
        m.eval()
        models.append(m)

    def predict(Xte):
        with torch.no_grad():
            args = tensors(Xte)
            return np.mean([m(*args).numpy() for m in models], axis=0)
    return predict


SPLITS = {"random": (KFold(5, shuffle=True, random_state=0), None),
          "new_paper": (GroupKFold(5), meta.paper_id.to_numpy()),
          "new_catalyst": (GroupKFold(5), meta.catalyst_key.to_numpy())}
FITTERS = {
    "xgb_v1": lambda a, b, c: xgb_fit(a, b, c, mono=False),
    "xgb_monotone": lambda a, b, c: xgb_fit(a, b, c, mono=True),
    "kinetic_hybrid": hybrid_fit,
}

rows, oof = [], {}
for sname, (cv, groups) in SPLITS.items():
    for mname, fitter in FITTERS.items():
        pred = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            f = fitter(X.iloc[tr], y.iloc[tr], w[tr])
            pred[te] = np.clip(f(X.iloc[te]), 0, 100)
        oof[(sname, mname)] = pred
        rows.append({"subset": SUBSET, "split": sname, "model": mname,
                     "R2": round(r2_score(y, pred), 3), "MAE": round(mean_absolute_error(y, pred), 1)})
        print(f"{sname:13s} {mname:15s} R2={rows[-1]['R2']:6.3f} MAE={rows[-1]['MAE']:5.1f}", flush=True)
    # simple ensemble of the two physics-aware models
    pe = (oof[(sname, "xgb_monotone")] + oof[(sname, "kinetic_hybrid")]) / 2
    rows.append({"subset": SUBSET, "split": sname, "model": "ensemble_mono+hybrid",
                 "R2": round(r2_score(y, pe), 3), "MAE": round(mean_absolute_error(y, pe), 1)})
    print(f"{sname:13s} {'ensemble':15s} R2={rows[-1]['R2']:6.3f} MAE={rows[-1]['MAE']:5.1f}", flush=True)

out = os.path.join(ROOT, "experiments_log", f"v2_metrics_{SUBSET}.csv")
pd.DataFrame(rows).to_csv(out, index=False)
pd.DataFrame({"catalyst": meta.catalyst_name, "paper": meta.paper_id, "T": X.temperature_C,
              "time_min": (10 ** X.log10_time_min).round(1), "true": y,
              **{m: oof[("new_catalyst", m)].round(1) for m in FITTERS}}).to_csv(
    os.path.join(ROOT, "experiments_log", f"v2_new_catalyst_preds_{SUBSET}.csv"), index=False)
print("wrote", out)
