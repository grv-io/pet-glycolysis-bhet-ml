"""Lab-calibrated model: yield = f(catalyst, conditions) + lab_offset[paper].

Each paper (lab) gets a shrunken additive offset learned by backfitting with
XGBoost. Test = new catalyst inside a lab whose offset is known from OTHER
catalysts it reported (what you get after running one reference catalyst in
your own lab). Compared against the same model without offsets.

Usage: python model/lab_offset_eval.py [all|no_birmingham|metal_heterogeneous]
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from clean import clean  # noqa: E402
from features import build  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBSET = sys.argv[1] if len(sys.argv) > 1 else "metal_heterogeneous"
df = clean(pd.read_csv(os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv")), verbose=False)
X, y, meta = build(df)
if SUBSET == "no_birmingham":
    keep = meta.paper_id != "P023"
elif SUBSET == "metal_heterogeneous":
    keep = (X.homogeneous != 1) & (X.n_metals > 0) & ~meta.catalyst_class.isin(
        ["ionic_liquid", "DES", "organocatalyst", "metal_salt_homogeneous", "none_blank"])
else:
    keep = pd.Series(True, index=X.index)
X, y, meta = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), meta[keep].reset_index(drop=True)
# drop source-type flags: with lab offsets they are redundant
X = X.drop(columns=["src_dataset", "src_review"])
w = 1.0 / np.sqrt(meta.groupby("paper_id")["paper_id"].transform("count").to_numpy())
SHRINK = 3.0  # offset shrinkage: acts like 3 pseudo-rows at offset 0


def xgbm():
    return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, random_state=0)


def fit_with_offsets(Xtr, ytr, ptr, wtr, iters=4):
    off = pd.Series(0.0, index=pd.unique(ptr))
    for _ in range(iters):
        m = xgbm().fit(Xtr, ytr - off.reindex(ptr).to_numpy(), sample_weight=wtr)
        r = pd.Series(ytr - m.predict(Xtr)).groupby(ptr)
        off = r.sum() / (r.count() + SHRINK)
    return m, off


# test groups = catalyst within paper; only papers with >= 2 catalysts can be calibrated
g = (meta.paper_id + "|" + meta.catalyst_key).to_numpy()
ncat = meta.groupby("paper_id").catalyst_key.transform("nunique").to_numpy()
pred_plain, pred_off, scored = np.full(len(y), np.nan), np.full(len(y), np.nan), np.zeros(len(y), bool)
for tr, te in GroupKFold(5).split(X, y, g):
    p_tr = meta.paper_id.to_numpy()[tr]
    plain = xgbm().fit(X.iloc[tr], y.iloc[tr], sample_weight=w[tr])
    m, off = fit_with_offsets(X.iloc[tr], y.to_numpy()[tr], p_tr, w[tr])
    p_te = meta.paper_id.to_numpy()[te]
    known = np.isin(p_te, off.index) & (ncat[te] >= 2)
    pred_plain[te] = plain.predict(X.iloc[te])
    pred_off[te] = m.predict(X.iloc[te]) + off.reindex(p_te).fillna(0).to_numpy()
    scored[te] = known

yt = y.to_numpy()[scored]
res = []
for name, p in [("no_offset", pred_plain), ("lab_offset", pred_off)]:
    pp = np.clip(p[scored], 0, 100)
    res.append({"subset": SUBSET, "model": name, "rows_scored": int(scored.sum()),
                "R2": round(r2_score(yt, pp), 3), "MAE": round(mean_absolute_error(yt, pp), 1)})
    print(res[-1])
pd.DataFrame(res).to_csv(os.path.join(ROOT, "experiments_log", f"lab_offset_{SUBSET}.csv"), index=False)
