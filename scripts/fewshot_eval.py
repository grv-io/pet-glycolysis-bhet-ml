"""Few-shot test: for an unseen catalyst, reveal k of its runs, shift the model by
their mean residual, then predict that catalyst's remaining runs.

This mirrors real use: run 1-2 experiments with your new catalyst, then let the
model predict yields at other temperatures / times / loadings.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from features import build  # noqa: E402
import xgboost as xgb  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv"))
X, y, meta = build(df)
subsets = {
    "all": np.ones(len(X), bool),
    "no_birmingham": (meta.paper_id != "P023").to_numpy(),
    "metal_heterogeneous": ((X.homogeneous != 1) & (X.n_metals > 0) & ~meta.catalyst_class.isin(
        ["ionic_liquid", "DES", "organocatalyst", "metal_salt_homogeneous", "none_blank"])).to_numpy(),
}


def model():
    return xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, random_state=0)


rows = []
for name, keep in subsets.items():
    Xs, ys, ms = X[keep], y[keep], meta[keep]
    w = 1.0 / np.sqrt(ms.groupby("paper_id")["paper_id"].transform("count").to_numpy())
    # group = catalyst within a paper, so the revealed runs come from the same lab
    g = (ms.paper_id + "|" + ms.catalyst_key).to_numpy()
    pred0 = np.zeros(len(ys))
    for tr, te in GroupKFold(5).split(Xs, ys, g):
        m = model().fit(Xs.iloc[tr], ys.iloc[tr], sample_weight=w[tr])
        pred0[te] = m.predict(Xs.iloc[te])
    res = ys.to_numpy() - pred0
    for k in (0, 1, 2, 3):
        t_all, p_all = [], []
        for grp in np.unique(g):
            idx = np.where(g == grp)[0]
            if len(idx) < k + 2:  # need at least 2 runs left to score
                continue
            for rep in range(5):  # different choices of revealed runs
                rng = np.random.default_rng(rep)
                shown = rng.choice(idx, k, replace=False) if k else np.array([], int)
                hidden = np.setdiff1d(idx, shown)
                shift = res[shown].mean() if k else 0.0
                t_all.extend(ys.to_numpy()[hidden])
                p_all.extend(np.clip(pred0[hidden] + shift, 0, 100))
        rows.append({"subset": name, "runs_revealed": k, "n_scored": len(t_all) // 5,
                     "R2": round(r2_score(t_all, p_all), 3), "MAE": round(mean_absolute_error(t_all, p_all), 1)})
        print(rows[-1])

pd.DataFrame(rows).to_csv(os.path.join(ROOT, "experiments_log", "fewshot_metrics.csv"), index=False)
