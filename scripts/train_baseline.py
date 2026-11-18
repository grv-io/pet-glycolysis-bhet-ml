"""Baseline BHET-yield models with honest validation.

Validation schemes:
  random      - shuffled 5-fold (optimistic; shown only for contrast)
  new_paper   - GroupKFold by paper (unseen lab / conditions)
  new_catalyst- GroupKFold by catalyst identity (the real "new catalyst" test)

Writes reports/metrics.csv, reports/parity_new_catalyst.png, reports/shap_*.png
and models/xgb_bhet.json.
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from features import build  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP, MOD = os.path.join(ROOT, "experiments_log"), os.path.join(ROOT, "models")
os.makedirs(REP, exist_ok=True)
os.makedirs(MOD, exist_ok=True)

df = pd.read_csv(os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv"))
X, y, meta = build(df)
SUBSET = os.environ.get("SUBSET", "all")
if SUBSET != "all":
    keep = {
        "no_birmingham": meta.paper_id != "P023",
        "metal_heterogeneous": (X.homogeneous != 1) & (X.n_metals > 0) & ~meta.catalyst_class.isin(["ionic_liquid", "DES", "organocatalyst", "metal_salt_homogeneous", "none_blank"]),
    }[SUBSET]
    X, y, meta = X[keep], y[keep], meta[keep]
    REP = os.path.join(REP, SUBSET)
    os.makedirs(REP, exist_ok=True)
# Down-weight papers that contribute many rows so one big dataset doesn't dominate.
w = 1.0 / np.sqrt(meta.groupby("paper_id")["paper_id"].transform("count").to_numpy())
print(f"rows={len(X)} papers={meta.paper_id.nunique()} catalysts={meta.catalyst_key.nunique()} features={X.shape[1]}")

COND = ["temperature_C", "log10_time_min", "eg_to_pet_mass_ratio", "catalyst_wt_pct_of_pet", "catalyst_mol_pct", "microwave", "cycle_number"]


def xgb_model():
    return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, random_state=0)


def rf_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0, n_jobs=-1))


def gp_model():
    k = ConstantKernel(1.0) * Matern(length_scale=3.0, nu=2.5) + WhiteKernel(0.1)
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=0))


MODELS = {
    "xgb_all_features": (xgb_model, None),
    "xgb_conditions_only": (xgb_model, COND),
    "random_forest": (rf_model, None),
    "gaussian_process": (gp_model, None),
}
SPLITS = {
    "random": (KFold(5, shuffle=True, random_state=0), None),
    "new_paper": (GroupKFold(5), meta.paper_id.to_numpy()),
    "new_catalyst": (GroupKFold(5), meta.catalyst_key.to_numpy()),
}


def fit(model, Xtr, ytr, wtr):
    last = model.steps[-1][0] if hasattr(model, "steps") else None
    if last == "gaussianprocessregressor":
        model.fit(Xtr, ytr)  # GP has no sample weights
    elif last:
        model.fit(Xtr, ytr, **{f"{last}__sample_weight": wtr})
    else:
        model.fit(Xtr, ytr, sample_weight=wtr)
    return model


rows, oof_store = [], {}
for sname, (cv, groups) in SPLITS.items():
    for mname, (factory, cols) in MODELS.items():
        Xm = X[cols] if cols else X
        pred = np.zeros(len(y))
        for tr, te in cv.split(Xm, y, groups):
            m = fit(factory(), Xm.iloc[tr], y.iloc[tr], w[tr])
            pred[te] = np.clip(m.predict(Xm.iloc[te]), 0, 100)
        r2, mae = r2_score(y, pred), mean_absolute_error(y, pred)
        rows.append({"split": sname, "model": mname, "R2": round(r2, 3), "MAE_pct_points": round(mae, 1)})
        oof_store[(sname, mname)] = pred
        print(f"{sname:13s} {mname:20s} R2={r2:6.3f}  MAE={mae:5.1f}")

# Naive baseline: predict the training-fold mean of the catalyst class.
for sname, (cv, groups) in SPLITS.items():
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        means = y.iloc[tr].groupby(meta.catalyst_class.iloc[tr]).mean()
        pred[te] = meta.catalyst_class.iloc[te].map(means).fillna(y.iloc[tr].mean()).to_numpy()
    rows.append({"split": sname, "model": "baseline_class_mean", "R2": round(r2_score(y, pred), 3),
                 "MAE_pct_points": round(mean_absolute_error(y, pred), 1)})

met = pd.DataFrame(rows)
met.to_csv(os.path.join(REP, "metrics.csv"), index=False)
print(met.pivot(index="model", columns="split", values="R2").to_string())

# Parity plot for the honest new-catalyst test (best of xgb / rf by R2).
best = max(["xgb_all_features", "random_forest", "gaussian_process"],
           key=lambda m: r2_score(y, oof_store[("new_catalyst", m)]))
p = oof_store[("new_catalyst", best)]
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y, p, s=14, alpha=0.55)
ax.plot([0, 100], [0, 100], "k--", lw=1)
ax.set_xlabel("Reported BHET yield (%)")
ax.set_ylabel("Predicted BHET yield (%)")
ax.set_title(f"Unseen-catalyst test ({best})\nR2={r2_score(y, p):.2f}, MAE={mean_absolute_error(y, p):.1f} pts")
fig.tight_layout()
fig.savefig(os.path.join(REP, "parity_new_catalyst.png"), dpi=150)

# Final model on all data + SHAP.
final = fit(xgb_model(), X, y, w)
final.save_model(os.path.join(MOD, "xgb_bhet.json"))
json.dump(list(X.columns), open(os.path.join(MOD, "feature_columns.json"), "w"))
ex = shap.TreeExplainer(final)
sv = ex.shap_values(X)
plt.figure()
shap.summary_plot(sv, X, max_display=18, show=False)
plt.tight_layout()
plt.savefig(os.path.join(REP, "shap_beeswarm.png"), dpi=150)
plt.close("all")
imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
imp.round(2).to_csv(os.path.join(REP, "shap_importance.csv"), header=["mean_abs_shap"])
print("top features:", imp.head(12).round(2).to_dict())

# Per-catalyst errors on the new-catalyst test, to see where the model fails.
err = pd.DataFrame({"catalyst": meta.catalyst_name, "class": meta.catalyst_class, "paper": meta.paper_id,
                    "true": y, "pred": oof_store[("new_catalyst", "xgb_all_features")].round(1)})
err["abs_err"] = (err.true - err.pred).abs()
err.sort_values("abs_err", ascending=False).to_csv(os.path.join(REP, "new_catalyst_errors.csv"), index=False)
print(err.groupby("class").abs_err.mean().round(1).sort_values().to_string())
