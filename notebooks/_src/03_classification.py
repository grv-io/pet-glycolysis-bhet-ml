# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 03 - Classification: will this run give a high BHET yield?
#
# Instead of predicting the exact yield, here we ask a yes/no question:
# **is the BHET yield at least 80 %?** In lab terms: *is this catalyst + condition
# combination worth testing?* A screening classifier like this is useful before
# spending a day on synthesis and a glycolysis run.
#
# - Data: metal-based heterogeneous catalysts from the literature table (same subset as the regression notebook).
# - Label: `high = 1` if BHET yield >= 80 %, else 0.
# - Models: majority-class baseline, logistic regression, KNN, Gaussian Naive Bayes, SVM (RBF), decision tree, random forest.
# - Validation: out-of-fold (OOF) predictions. **Headline split = unseen catalyst** (whole catalysts held out,
#   GroupKFold on `catalyst_key`); a plain shuffled 5-fold split is shown only for comparison.
# - Hyperparameters are chosen *inside* each training fold (GridSearchCV, GroupKFold(4) on catalyst groups),
#   so the test fold never influences the choice.

# %%
import sys, os
sys.path.insert(0, os.path.abspath('../src'))
from common import *
style()

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.precision", 3)

# %% [markdown]
# ## 1. Data and label

# %%
X, y, meta = load_model_data()
label = (y >= HIGH_YIELD).astype(int).to_numpy()
w_paper = paper_weights(meta)
groups = meta.catalyst_key.to_numpy()

print(f"rows: {len(X)}, features: {X.shape[1]}, papers: {meta.paper_id.nunique()}, "
      f"distinct catalysts: {meta.catalyst_key.nunique()}")
print(f"high-yield runs (>= {HIGH_YIELD:.0f} %): {label.sum()} ({label.mean():.1%})")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.4, 0.7, 1.4]})
ax = axes[0]
bins = np.arange(0, 105, 5)
ax.hist(y[label == 0], bins=bins, color=SLATE, alpha=0.85, label="low (< 80 %)")
ax.hist(y[label == 1], bins=bins, color=GREEN, alpha=0.85, label="high (>= 80 %)")
ax.axvline(HIGH_YIELD, color=RUST, ls="--", lw=1.2)
ax.set_xlabel("BHET yield (%)"); ax.set_ylabel("runs"); ax.set_title("Yield distribution and threshold")
ax.legend(loc="upper left")

ax = axes[1]
counts = np.bincount(label)
ax.bar(["low", "high"], counts, color=[SLATE, GREEN])
for i, c in enumerate(counts):
    ax.text(i, c, f"{c}\n({c / len(label):.0%})", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, counts.max() * 1.25); ax.set_title("Class balance"); ax.grid(axis="x")

ax = axes[2]
cls = (pd.DataFrame({"cls": meta.catalyst_class, "high": label})
       .groupby("cls")["high"].agg(["mean", "size"]).sort_values("mean"))
ax.barh(cls.index, cls["mean"] * 100, color=AMBER)
for i, (m, n) in enumerate(zip(cls["mean"], cls["size"])):
    ax.text(m * 100 + 1, i, f"n={n}", va="center", fontsize=8)
ax.axvline(label.mean() * 100, color=RUST, ls="--", lw=1)
ax.set_xlabel("share of high-yield runs (%)"); ax.set_title("High-yield share by catalyst class")
ax.set_xlim(0, 110)
fig.tight_layout()
savefig(fig, "fig19_class_balance.png")
plt.show()

# %% [markdown]
# About one run in three is "high". That is imbalanced enough that plain accuracy is misleading
# (always saying "low" already scores ~66 %), so we report precision, recall, F1, balanced accuracy
# and ROC-AUC, and use `class_weight='balanced'` where the model supports it.

# %% [markdown]
# ## 2. The methods (key idea of each)
#
# **Majority-class baseline.** Always predicts the most common class ("low"). Any real model must beat it.
#
# **Logistic regression.** Linear score $z = w^\top x + b$ squashed by the sigmoid
# $p(\text{high}\mid x) = 1/(1+e^{-z})$. Weights minimise the log-loss
# $-\sum_i [y_i \log p_i + (1-y_i)\log(1-p_i)] + \tfrac{1}{2C}\lVert w\rVert^2$ (L2 penalty, tune $C$).
# $e^{w_j}$ is the odds ratio for a one-unit (here one standard deviation) increase of feature $j$.
#
# **K-nearest neighbours.** Find the $k$ closest training runs by Euclidean distance
# $d(x,x') = \sqrt{\sum_j (x_j - x'_j)^2}$ on standardised features and take a (possibly distance-weighted) vote.
# No training step; tune $k$.
#
# **Gaussian Naive Bayes.** Bayes rule $P(c\mid x) \propto P(c)\prod_j P(x_j\mid c)$ with each feature
# assumed independent and normal within a class. Very fast, but the independence assumption is strong
# (temperature and time, or the metal descriptors, are clearly correlated). Equal class priors are used as
# the "balanced" version.
#
# **SVM with RBF kernel.** Finds the boundary with the largest margin, minimising
# $\tfrac12\lVert w\rVert^2 + C\sum_i \xi_i$; the kernel $K(x,x') = \exp(-\gamma\lVert x-x'\rVert^2)$
# lets the boundary curve. $C$ trades margin width against training errors, $\gamma$ sets how local the kernel is.
# The signed distance to the boundary (`decision_function`) is used as the score for ROC.
#
# **Decision tree.** Repeatedly splits on the feature/threshold that most reduces Gini impurity
# $G = 1 - \sum_c p_c^2$ in the child nodes. Easy to read; tune depth to stop it memorising the data.
#
# **Random forest.** Bagging: many deep trees, each grown on a bootstrap sample with a random subset of
# features per split; the forest averages their votes. This lowers the variance of a single tree.

# %% [markdown]
# ## 3. Cross-validated training
#
# Non-tree models get median imputation (+ missing-value indicators) and standard scaling via `scaled(...)`.
# Trees and the forest handle missing values natively in scikit-learn, so they see the raw features.
# Paper weights $1/\sqrt{n_\text{rows in paper}}$ are passed as sample weights wherever the estimator accepts them
# (all except KNN), so one paper with many rows does not dominate.

# %%
inner_cv = GroupKFold(4)

MODELS = {
    "Majority baseline": dict(
        est=DummyClassifier(strategy="most_frequent"), grid=None, sw="sample_weight"),
    "Logistic regression": dict(
        est=scaled(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)),
        grid={"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
        sw="logisticregression__sample_weight"),
    "KNN": dict(
        est=scaled(KNeighborsClassifier()),
        grid={"kneighborsclassifier__n_neighbors": [3, 5, 7, 11, 15, 21],
              "kneighborsclassifier__weights": ["uniform", "distance"]},
        sw=None),
    "Naive Bayes": dict(
        est=scaled(GaussianNB(priors=[0.5, 0.5])), grid=None, sw="gaussiannb__sample_weight"),
    "SVM (RBF)": dict(
        est=scaled(SVC(kernel="rbf", class_weight="balanced", random_state=SEED)),
        grid={"svc__C": [0.3, 1, 3, 10], "svc__gamma": ["scale", 0.01, 0.03, 0.1]},
        sw="svc__sample_weight"),
    "Decision tree": dict(
        est=DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        grid={"max_depth": [2, 3, 4, 6, None], "min_samples_leaf": [2, 5]},
        sw="sample_weight"),
    "Random forest": dict(
        est=RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
        grid={"max_depth": [4, 8, None], "min_samples_leaf": [1, 3]},
        sw="sample_weight"),
}


def score_of(model, Xt):
    """Continuous score for ROC: P(high) if available, else SVM decision function."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(Xt)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(Xt)


def fit_one(spec, Xtr, ytr, wtr, gtr):
    fit_kw = {spec["sw"]: wtr} if spec["sw"] else {}
    if spec["grid"] is None:
        return clone(spec["est"]).fit(Xtr, ytr, **fit_kw), {}
    gs = GridSearchCV(clone(spec["est"]), spec["grid"], scoring="roc_auc", cv=inner_cv, n_jobs=1)
    gs.fit(Xtr, ytr, groups=gtr, **fit_kw)
    return gs.best_estimator_, gs.best_params_


def oof_predict(spec, split_kind):
    score = np.zeros(len(X)); pred = np.zeros(len(X), dtype=int); fold_id = np.zeros(len(X), dtype=int)
    params = []
    for k, (tr, te) in enumerate(splits(meta, split_kind)):
        m, bp = fit_one(spec, X.iloc[tr], label[tr], w_paper[tr], groups[tr])
        score[te] = score_of(m, X.iloc[te]); pred[te] = m.predict(X.iloc[te]); fold_id[te] = k
        params.append(bp)
    return score, pred, fold_id, params


OOF, PARAMS = {}, {}
t0 = time.time()
for split_kind in ["unseen_catalyst", "random"]:
    for name, spec in MODELS.items():
        score, pred, fold_id, params = oof_predict(spec, split_kind)
        OOF[(name, split_kind)] = (score, pred, fold_id)
        PARAMS[(name, split_kind)] = params
print(f"done in {time.time() - t0:.0f} s")

# %% [markdown]
# Collect metrics from the pooled out-of-fold predictions (every run is predicted exactly once, by a
# model that never saw it, or never saw its catalyst for the unseen-catalyst split).
# `auc_fold_std` is the spread of ROC-AUC across the 5 test folds.

# %%
def metrics(yt, pred, score, fold_id):
    fold_auc = [roc_auc_score(yt[fold_id == k], score[fold_id == k])
                for k in np.unique(fold_id) if len(np.unique(yt[fold_id == k])) == 2]
    return dict(
        accuracy=accuracy_score(yt, pred), balanced_accuracy=balanced_accuracy_score(yt, pred),
        precision=precision_score(yt, pred, zero_division=0), recall=recall_score(yt, pred),
        f1=f1_score(yt, pred, zero_division=0), roc_auc=roc_auc_score(yt, score),
        auc_fold_std=np.std(fold_auc))


rows = []
for (name, split_kind), (score, pred, fold_id) in OOF.items():
    rows.append(dict(model=name, split=split_kind, **metrics(label, pred, score, fold_id)))
res = pd.DataFrame(rows)
res.round(4).to_csv(os.path.join(RES, "classification_results.csv"), index=False)
res.round(3)

# %% [markdown]
# Hyperparameters picked inside the training folds (unseen-catalyst split), one entry per outer fold.
# Stable choices across folds are a good sign; jumping around means the data cannot pin the setting down.

# %%
for name, spec in MODELS.items():
    if spec["grid"] is None:
        continue
    picks = [{k.split("__")[-1]: v for k, v in bp.items()} for bp in PARAMS[(name, "unseen_catalyst")]]
    print(f"{name:20s}", " | ".join(", ".join(f"{k}={v}" for k, v in p.items()) for p in picks))

# %% [markdown]
# ## 4. Confusion matrices (unseen-catalyst split)

# %%
real = [m for m in MODELS if m != "Majority baseline"]
fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))
for ax, name in zip(axes.ravel(), real):
    score, pred, _ = OOF[(name, "unseen_catalyst")]
    cm = confusion_matrix(label, pred)
    ax.imshow(cm, cmap="Greens", vmin=0, vmax=len(label) * 0.7)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                    fontsize=10, color="white" if cm[i, j] > len(label) * 0.4 else "black")
    ax.set_xticks([0, 1], ["pred low", "pred high"]); ax.set_yticks([0, 1], ["true low", "true high"])
    ax.grid(False)
    f1 = f1_score(label, pred)
    ax.set_title(f"{name}  (F1 = {f1:.2f})")
fig.suptitle("Confusion matrices, out-of-fold, unseen-catalyst split (row % in brackets)", fontweight="bold")
fig.tight_layout()
savefig(fig, "fig20_confusion_unseen.png")
plt.show()

# %% [markdown]
# ## 5. ROC curves

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
for ax, split_kind, title in zip(axes, ["unseen_catalyst", "random"],
                                 ["Unseen catalyst (headline)", "Random 5-fold (optimistic)"]):
    for i, name in enumerate(real):
        score, _, _ = OOF[(name, split_kind)]
        fpr, tpr, _ = roc_curve(label, score)
        ax.plot(fpr, tpr, lw=1.6, color=PALETTE[i], label=f"{name} ({roc_auc_score(label, score):.2f})")
    ax.plot([0, 1], [0, 1], color="#9a9a9a", ls=":", lw=1, label="chance / baseline (0.50)")
    ax.set_xlabel("false positive rate"); ax.set_title(title); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
axes[0].set_ylabel("true positive rate (recall)")
fig.tight_layout()
savefig(fig, "fig21_roc_curves.png")
plt.show()

# %% [markdown]
# ## 6. Metric comparison across models and splits

# %%
order = list(MODELS)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
for ax, metric, ttl in zip(axes, ["f1", "roc_auc"], ["F1 score (high-yield class)", "ROC-AUC"]):
    xs = np.arange(len(order)); wd = 0.38
    for k, (split_kind, col) in enumerate([("unseen_catalyst", GREEN), ("random", AMBER)]):
        vals = res.set_index(["model", "split"]).loc[[(m, split_kind) for m in order], metric].to_numpy()
        ax.bar(xs + (k - 0.5) * wd, vals, wd, color=col,
               label="unseen catalyst" if k == 0 else "random 5-fold")
        for xx, v in zip(xs + (k - 0.5) * wd, vals):
            ax.text(xx, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    if metric == "roc_auc":
        ax.axhline(0.5, color="#9a9a9a", ls=":", lw=1)
    ax.set_xticks(xs, [m.replace(" ", "\n", 1) for m in order], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_title(ttl); ax.grid(axis="x")
axes[0].legend(loc="upper left")
fig.tight_layout()
savefig(fig, "fig22_metric_comparison.png")
plt.show()

# %% [markdown]
# ## 7. Logistic regression: which features push a run towards "high"?
#
# Refit the logistic model on all rows (C chosen by the same grouped inner CV). Because features are
# standardised, $e^{w_j}$ is the change in the **odds** of a high yield for a one-standard-deviation
# increase of that feature, holding the others fixed. OR > 1 helps, OR < 1 hurts.
# Missing-value indicators (`missingindicator_...`) say whether a property was *reported* in the paper.
# The grouped CV prefers strong shrinkage, so odds ratios are close to 1; the same fit with C = 1 is used
# only to check that the *direction* of each effect does not depend on the amount of shrinkage.

# %%
lr_spec = MODELS["Logistic regression"]
lr_full, lr_bp = fit_one(lr_spec, X, label, w_paper, groups)
print("chosen on all data:", lr_bp)
names = lr_full[:-1].get_feature_names_out()
coef = pd.Series(lr_full[-1].coef_[0], index=names)
# same model with 100x weaker shrinkage (C = 1): is the sign of each effect stable?
lr_weak = clone(lr_spec["est"]).set_params(logisticregression__C=1.0)
lr_weak.fit(X, label, logisticregression__sample_weight=w_paper)
coef_weak = pd.Series(lr_weak[-1].coef_[0], index=lr_weak[:-1].get_feature_names_out())
odds = pd.DataFrame({"coef": coef, "odds_ratio": np.exp(coef), "coef_C1": coef_weak.reindex(coef.index)})
odds["sign_stable"] = np.sign(odds.coef) == np.sign(odds.coef_C1)
odds = odds.sort_values("coef")
top = pd.concat([odds.head(8), odds.tail(8)])
odds.sort_values("coef", ascending=False).round(4).to_csv(os.path.join(RES, "logistic_odds_ratios.csv"))

fig, ax = plt.subplots(figsize=(7.5, 5.6))
cols = [GREEN if c > 0 else RUST for c in top.coef]
ax.barh(range(len(top)), top.odds_ratio - 1, left=1, color=cols)
ax.axvline(1, color="black", lw=0.8)
span = (top.odds_ratio - 1).abs().max()
ax.set_xlim(1 - 1.35 * span, 1 + 1.35 * span)
ax.set_yticks(range(len(top)), [n if st else n + " *" for n, st in zip(top.index, top.sign_stable)], fontsize=8)
for i, v in enumerate(top.odds_ratio):
    ax.text(v + (0.004 if v > 1 else -0.004), i, f"{v:.3f}", va="center", ha="left" if v > 1 else "right", fontsize=7)
ax.set_xlabel("odds ratio per +1 SD   (* = sign flips when C = 1)")
ax.set_title(f"Logistic regression (C = {lr_bp['logisticregression__C']}): top 8 positive and negative features")
ax.grid(axis="y")
fig.tight_layout()
savefig(fig, "fig23_logistic_odds_ratios.png")
plt.show()
odds.sort_values("coef", ascending=False).round(3).head(10)

# %%
odds.sort_values("coef").round(3).head(10)

# %% [markdown]
# ## 8. Choosing the decision threshold (logistic model)
#
# The default cut is p = 0.5. For lab screening we can move it: a **low** threshold catches more of the
# truly good combinations (high recall) but sends more duds to the lab (lower precision); a **high**
# threshold is pickier. Curves use the out-of-fold probabilities from the unseen-catalyst split, so they
# describe what would happen for a new catalyst.

# %%
p_lr = OOF[("Logistic regression", "unseen_catalyst")][0]
th_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
curve = pd.DataFrame([dict(threshold=t,
                           precision=precision_score(label, p_lr >= t, zero_division=0),
                           recall=recall_score(label, p_lr >= t),
                           f1=f1_score(label, p_lr >= t, zero_division=0),
                           flagged_share=np.mean(p_lr >= t)) for t in th_grid])

table = curve[curve.threshold.isin(np.round(np.arange(0.1, 0.91, 0.1), 2))].copy()
table["n_flagged"] = [int((p_lr >= t).sum()) for t in table.threshold]
table["true_high_in_flagged"] = [int(label[p_lr >= t].sum()) for t in table.threshold]
table.round(3).to_csv(os.path.join(RES, "logistic_threshold.csv"), index=False)

best_t = curve.loc[curve.f1.idxmax(), "threshold"]
print(f"max F1 = {curve.f1.max():.3f} at threshold {best_t:.2f} "
      f"(precision {curve.loc[curve.f1.idxmax(), 'precision']:.3f}, recall {curve.loc[curve.f1.idxmax(), 'recall']:.3f})")
fig, ax = plt.subplots(figsize=(9, 4.3))
ax.plot(curve.threshold, curve.precision, color=GREEN, lw=2, label="precision")
ax.plot(curve.threshold, curve.recall, color=AMBER, lw=2, label="recall")
ax.plot(curve.threshold, curve.f1, color=SLATE, lw=1.6, ls="--", label="F1")
ax.plot(curve.threshold, curve.flagged_share, color="#9a9a9a", lw=1.2, ls=":", label="share of runs flagged")
ax.axhline(label.mean(), color=RUST, lw=0.8, ls="-.", label=f"precision of random pick ({label.mean():.2f})")
ax.axvline(best_t, color="black", lw=0.8)
ax.text(best_t + 0.01, 0.03, f"max F1 at {best_t:.2f}", fontsize=8)
ax.set_xlabel("decision threshold on P(high)"); ax.set_ylabel("value"); ax.set_ylim(0, 1.02)
ax.set_title("Logistic regression, unseen-catalyst OOF: precision / recall vs threshold")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
savefig(fig, "fig24_logistic_threshold.png")
plt.show()
table.round(3)

# %% [markdown]
# ## 9. A readable rule set: shallow decision tree
#
# A depth-3 tree on all rows, only for interpretation (its out-of-fold performance is in the table above,
# where depth was tuned). Each box shows the split, the Gini impurity and the weighted class mix.

# %%
tree3 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=SEED)
tree3.fit(X, label, sample_weight=w_paper)
fig, ax = plt.subplots(figsize=(15, 6.5))
plot_tree(tree3, feature_names=list(X.columns), class_names=["low", "high"], filled=True, rounded=True,
          impurity=True, proportion=True, fontsize=8, ax=ax)
ax.set_title("Depth-3 decision tree (all data, class-balanced, paper-weighted)")
savefig(fig, "fig25_decision_tree.png")
plt.show()

# %% [markdown]
# ## 10. Interpretation and limits
#
# **How good is the screening (unseen-catalyst split, the honest number)?**
# - Every model beats the majority baseline (AUC 0.50, F1 0), but not by a huge margin: ROC-AUC 0.66-0.76 and
#   F1 0.54-0.62. The SVM (RBF) is best on F1 (0.617), AUC (0.764) and balanced accuracy (0.704); the random
#   forest is close (F1 0.609, AUC 0.734).
# - The fold-to-fold spread of AUC (0.08-0.12) is larger than the gap between SVM, random forest, KNN and
#   Naive Bayes, so with 86 distinct catalysts we cannot really rank these four. Logistic regression and the
#   single tree are the weakest for unseen catalysts.
# - Accuracy alone would mislead: always saying "low" already gives 0.664, and KNN gets the highest accuracy
#   (0.716) mainly by calling more runs "low" (recall 0.58).
# - The random split looks better (random forest AUC 0.810, logistic 0.783) and far more stable (fold spread
#   0.02-0.05). Rows from the same catalyst share a yield level, so random folds partly test memory of a
#   catalyst already seen. Logistic regression loses the most (0.783 to 0.681) when the catalyst is new.
#
# **What the models say chemically.**
# - The first split of the shallow tree is the EG:PET mass ratio (about 6.7): with more glycol the
#   transesterification equilibrium is pushed towards BHET, and the logistic model also gives the EG ratio a
#   positive effect whose sign does not change with regularisation.
# - Transition metals and higher metal electronegativity push towards "high" (stable signs). This fits the
#   usual mechanism where a Lewis-acidic metal centre (Zn, Co, Mn, Fe ...) activates the ester carbonyl for
#   attack by EG. Alkali metals and LDH / biomass-derived catalysts lean towards "low".
# - Temperature has only a small positive effect, because half of the runs sit between 180 and 195 C, near the
#   boiling point of EG, so there is little spread to learn from. Longer time comes out slightly *negative*:
#   long runs are typically reported for weak catalysts (the paper extends time to reach a usable yield), and
#   BHET can also re-condense to dimer at long times. The data cannot separate these two reasons.
# - The strongest positive feature is a *reporting* artefact: runs whose EG:PET ratio is not reported are
#   72 % high-yield (36 of 50) against 25 % (54 of 218) when it is reported. This is about which papers leave
#   details out, not about chemistry. The base-site coefficient comes from only 20 rows and should not be read.
#
# **Using it in the lab (threshold).** With the logistic model at the default 0.5, 133 of 268 runs are flagged
# with precision 0.451 and recall 0.667. Lowering the cut to about 0.4 keeps 80 % of the truly good runs
# (recall 0.800, precision 0.456, best F1 0.582 at 0.38), which suits screening where missing a good catalyst
# is worse than one extra test. Raising it to 0.6 gives precision 0.575 but finds only half of the good runs.
# Against the 34 % base rate, a flag roughly raises the chance of a high yield from 1 in 3 to about 1 in 2.
#
# **Limits.**
# - *Unseen catalysts*: only 86 catalysts from 32 papers, so the score depends on which catalysts fall in each
#   fold (see the fold spread). A truly new chemistry (outside the metals in the table) is extrapolation.
# - *Lab-to-lab noise*: yields are measured differently (HPLC vs isolated/recrystallised BHET), and a run at
#   78 % and one at 82 % are practically the same but get opposite labels. Part of the error is in the label.
# - *Missing characterisation*: BET area is missing for 62 % of rows and acid/base site densities for 93 %, so
#   the models mostly see composition and conditions, and missing-value indicators can pick up reporting habits.
# - *Publication bias*: papers report their best runs, so "low" runs are under-represented compared with what a
#   real lab campaign would produce. The classifier is a first filter, not a replacement for a test run.
