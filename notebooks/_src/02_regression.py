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
# # 02 - Regression models for BHET yield
#
# **Goal.** Predict the BHET yield (%) of a PET glycolysis run from the reaction conditions
# (temperature, time, EG:PET ratio, catalyst loading, microwave heating, ...) and from
# descriptors of the catalyst (class, support, BET area, metal electronegativity, ionic radius,
# oxidation state, ...).
#
# **Data.** The metal-based heterogeneous subset of our literature dataset: 268 runs, 32 papers,
# 86 distinct catalysts, 49 features (many of them partly missing, because papers do not all report
# BET area, acid/base sites, particle size, etc.).
#
# **Validation.** Every model is scored with out-of-fold (OOF) predictions under two splits:
#
# * `random` - shuffled 5-fold. Runs of the same catalyst (often the same paper, only the time or
#   temperature changed) land in both train and test, so this split is optimistic.
# * `unseen_catalyst` - GroupKFold(5) on catalyst identity. The test catalyst is never seen in
#   training. This is the question we actually care about ("how will a new catalyst perform?"),
#   so it is our headline number.
#
# Hyperparameters are tuned **inside** each training fold only (nested CV: `GridSearchCV` with
# `GroupKFold(4)` on catalyst groups). Rows are weighted by `1/sqrt(rows in the paper)` so that a
# paper with many runs does not dominate. Predictions are clipped to 0-100 %.
# Metrics: $R^2 = 1 - \sum (y-\hat y)^2 / \sum (y-\bar y)^2$, RMSE and MAE (in yield % points).

# %%
import sys, os
sys.path.insert(0, os.path.abspath('../src'))
from common import *
style()

import warnings
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
np.random.seed(SEED)
T0 = time.time()

X, y, meta = load_model_data()
w = paper_weights(meta)
groups = meta.catalyst_key.to_numpy()
yv = y.to_numpy()
SPLITS = {k: splits(meta, k) for k in ['random', 'unseen_catalyst']}
print(f"rows={len(X)}  papers={meta.paper_id.nunique()}  catalysts={meta.catalyst_key.nunique()}  features={X.shape[1]}")
print(f"BHET yield: mean={y.mean():.1f} %, std={y.std():.1f} %")


# %% [markdown]
# ### Helper: nested out-of-fold evaluation
#
# For each outer fold the model (or a `GridSearchCV` around it) is fitted on the training part only,
# with sample weights passed to the last pipeline step when that estimator accepts them, and the
# held-out rows are predicted. Concatenating the held-out predictions gives one OOF prediction per row.

# %%
def metrics(y_true, y_pred):
    return dict(R2=r2_score(y_true, y_pred),
                RMSE=np.sqrt(mean_squared_error(y_true, y_pred)),
                MAE=mean_absolute_error(y_true, y_pred))


def fit_kw(model, wtr):
    """Sample-weight keyword for a bare estimator, a pipeline or a GridSearchCV around either."""
    est = model.estimator if isinstance(model, GridSearchCV) else model
    if isinstance(est, KNeighborsRegressor) or (hasattr(est, 'steps') and isinstance(est.steps[-1][1], KNeighborsRegressor)):
        return {}  # KNN has no sample_weight
    if hasattr(est, 'steps'):
        return {f'{est.steps[-1][0]}__sample_weight': wtr}
    return {'sample_weight': wtr}


def oof(model, kind, Xd=X):
    """Out-of-fold predictions (clipped to 0-100) and the hyperparameters picked in each outer fold."""
    pred, picked = np.zeros(len(yv)), []
    for tr, te in SPLITS[kind]:
        m = clone(model)
        kw = fit_kw(m, w[tr])
        if isinstance(m, GridSearchCV):
            m.fit(Xd.iloc[tr], yv[tr], groups=groups[tr], **kw)
            picked.append(m.best_params_)
        else:
            m.fit(Xd.iloc[tr], yv[tr], **kw)
        pred[te] = np.clip(m.predict(Xd.iloc[te]), 0, 100)
    return pred, picked


def tuned(est, grid):
    return GridSearchCV(est, grid, cv=GroupKFold(4), scoring='neg_root_mean_squared_error', n_jobs=-1)


RESULTS, PRED = [], {}


def evaluate(name, model, Xd=X):
    for kind in SPLITS:
        p, picked = oof(model, kind, Xd)
        PRED[(name, kind)] = p
        RESULTS.append(dict(model=name, split=kind, **metrics(yv, p)))
        m = RESULTS[-1]
        extra = f"  picked={picked}" if picked else ""
        print(f"{name:22s} {kind:16s} R2={m['R2']:6.3f}  RMSE={m['RMSE']:5.1f}  MAE={m['MAE']:5.1f}{extra}")


def curve(make, values, Xd=X):
    """OOF RMSE for each hyperparameter value under both outer splits (diagnostic curves)."""
    out = {}
    for kind in SPLITS:
        out[kind] = []
        for v in values:
            m = make(v)
            pred = np.zeros(len(yv))
            for tr, te in SPLITS[kind]:
                mm = clone(m)
                mm.fit(Xd.iloc[tr], yv[tr], **fit_kw(mm, w[tr]))
                pred[te] = np.clip(mm.predict(Xd.iloc[te]), 0, 100)
            out[kind].append(np.sqrt(mean_squared_error(yv, pred)))
    return out


SPLIT_COL = {'random': AMBER, 'unseen_catalyst': GREEN}

# %% [markdown]
# ## 1. Baseline: training-fold mean
#
# The simplest possible model predicts $\hat y = \bar y_{train}$ for every run. Any useful model has
# to beat it; its $R^2$ is close to 0 (slightly negative, because the fold mean differs from the
# overall mean).

# %%
class MeanRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X, y, sample_weight=None):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


evaluate('Baseline (mean)', MeanRegressor())

# %% [markdown]
# ## 2. Multiple linear regression by the normal equation
#
# $\hat y = \beta_0 + \sum_j \beta_j x_j$. Minimising the (weighted) squared error
# $J(\beta) = \sum_i w_i (y_i - x_i^T\beta)^2$ gives the normal equation
# $\beta = (X^T W X)^{-1} X^T W y$ (with $W = I$ this is the textbook $(X^TX)^{-1}X^Ty$).
# We centre $X$ and $y$ first so the intercept drops out, and use the pseudo-inverse `pinv` because
# some descriptor columns are collinear (e.g. mean/max/min of a property for single-metal catalysts),
# which makes $X^TX$ singular.

# %%
class NormalEquation(BaseEstimator, RegressorMixin):
    """Multiple linear regression solved with numpy: beta = pinv(Xc^T W Xc) Xc^T W yc."""

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        xm = np.average(X, axis=0, weights=sw)
        ym = np.average(y, weights=sw)
        Xc, yc = X - xm, y - ym
        XtW = Xc.T * sw
        self.coef_ = np.linalg.pinv(XtW @ Xc) @ (XtW @ yc)
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


# check against sklearn on the full (imputed + scaled) data
prep = scaled(LinearRegression())[:-1].fit(X)
Z = prep.transform(X)
feat_names = prep.get_feature_names_out()
ne = NormalEquation().fit(Z, yv, sample_weight=w)
sk = LinearRegression().fit(Z, yv, sample_weight=w)
print('design matrix:', Z.shape, ' rank =', np.linalg.matrix_rank(Z))
print('max |coef difference| numpy vs sklearn :', np.abs(ne.coef_ - sk.coef_).max())
print('max |prediction difference|            :', np.abs(ne.predict(Z) - sk.predict(Z)).max())
print('training R2 (in-sample, not a test score):', round(r2_score(yv, ne.predict(Z)), 3))

# %% [markdown]
# The numpy normal-equation solution agrees with `LinearRegression` to about $10^{-7}$ in every
# coefficient. The design matrix (49 features + 9 missing-value indicators = 58 columns) has rank 57,
# which is why the plain inverse would fail and `pinv` is needed.

# %%
evaluate('Linear (normal eq.)', scaled(NormalEquation()))

# %% [markdown]
# Plain least squares fits the training data reasonably (in-sample $R^2 \approx 0.51$) but generalises
# badly: OOF $R^2$ = 0.15 on the random split and **-1.25** on unseen catalysts, i.e. much worse than
# predicting the mean. With 58 columns, only 268 runs and strongly correlated descriptors, the
# unpenalised coefficients become large, and a new catalyst with unusual descriptor values gets an
# extrapolated (often clipped to 0 or 100 %) prediction. This motivates regularisation (section 4).

# %% [markdown]
# ## 3. Gradient descent from scratch
#
# Instead of solving the normal equation we can minimise the weighted MSE cost
# $J(\beta) = \frac{1}{2\sum w_i}\sum_i w_i (x_i^T\beta - y_i)^2$ iteratively:
# $\beta \leftarrow \beta - \alpha \nabla J$, with $\nabla J = \frac{1}{\sum w_i} X^T W (X\beta - y)$.
# On standardised features the cost surface is a bowl whose curvature is set by the largest
# eigenvalue $\lambda_{max}$ of $X^TWX/\sum w_i$; batch GD converges only if $\alpha < 2/\lambda_{max}$.
#
# For a clean, interpretable demonstration we use the 8 **reaction-condition** columns that vary in this subset (median-imputed
# and standardised, full data), so the converged coefficients can be read directly as
# "% yield change per one standard deviation of the condition".

# %%
COND = [c for c in CONDITIONS if c in X.columns]   # cycle_number is constant in this subset and was dropped
print(len(COND), "condition columns:", COND)
gd_prep = scaled(LinearRegression())[:-1].fit(X[COND])
Zc = gd_prep.transform(X[COND])
gd_names = gd_prep.get_feature_names_out()
A = np.column_stack([np.ones(len(Zc)), Zc])           # intercept column + features
sw = w / w.sum()


def cost(beta):
    r = A @ beta - yv
    return 0.5 * np.sum(sw * r ** 2)


def gradient_descent(lr, n_iter):
    beta, hist = np.zeros(A.shape[1]), []
    for _ in range(n_iter):
        hist.append(cost(beta))
        beta = beta - lr * (A.T @ (sw * (A @ beta - yv)))
        if not np.isfinite(hist[-1]) or hist[-1] > 1e8:
            break
    return beta, np.array(hist)


H = (A.T * sw) @ A                                    # Hessian of J
lam = np.linalg.eigvalsh(H)
print(f"lambda_max = {lam.max():.3f}, lambda_min = {lam.min():.4f}  ->  GD stable for lr < {2 / lam.max():.3f}")

lr_good = 1.0 / lam.max()
lrs = {'too small': lr_good / 200, 'good': lr_good, 'too large': 2.05 / lam.max()}
N_IT = 3000
runs = {k: gradient_descent(v, N_IT) for k, v in lrs.items()}

beta_ne = np.linalg.pinv((A.T * sw) @ A) @ ((A.T * sw) @ yv)   # normal equation on the same data
for k, (b, h) in runs.items():
    print(f"lr={lrs[k]:.4f} ({k:9s}): iterations run={len(h)}, final cost={h[-1]:.4g}")
print(f"normal-equation cost = {cost(beta_ne):.4g}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
cols = {'too small': SLATE, 'good': GREEN, 'too large': RUST}
for k, (b, h) in runs.items():
    ax[0].plot(np.arange(1, len(h) + 1), h, color=cols[k], lw=1.8, label=f"{k}: lr = {lrs[k]:.3f}")
ax[0].axhline(cost(beta_ne), color='k', ls='--', lw=1, label='normal-equation minimum')
ax[0].set_xscale('log'); ax[0].set_yscale('log')
ax[0].set_ylim(cost(beta_ne) * 0.8, max(h.max() for _, h in runs.values() if np.isfinite(h.max())) * 1.5)
ax[0].set_xlabel('iteration'); ax[0].set_ylabel('cost J (weighted MSE / 2)')
ax[0].set_title('Batch gradient descent: cost vs iteration')
ax[0].legend(fontsize=8)
h_big = runs['too large'][1][:40]
ax[1].plot(np.arange(1, len(h_big) + 1), h_big, 'o-', color=RUST, ms=3, lw=1)
ax[1].set_yscale('log')
ax[1].set_xlabel('iteration'); ax[1].set_ylabel('cost J')
ax[1].set_title(f'lr = {lrs["too large"]:.3f} > 2/lambda_max: cost grows')
fig.tight_layout()
savefig(fig, 'fig09_gradient_descent_cost.png')
plt.show()

coef_tab = pd.DataFrame({'feature': ['intercept'] + list(gd_names),
                         'GD (good lr)': runs['good'][0], 'normal equation': beta_ne}).round(3)
coef_tab['abs diff'] = (coef_tab['GD (good lr)'] - coef_tab['normal equation']).abs().round(4)
coef_tab

# %% [markdown]
# **What gradient descent shows.** Here $\lambda_{max} = 3.72$, so GD is stable only for
# $\alpha < 2/\lambda_{max} = 0.54$.
# * $\alpha = 0.27$ ($= 1/\lambda_{max}$) reaches the normal-equation minimum ($J = 261.5$) within a few
#   tens of iterations, and after 3000 iterations its coefficients equal the normal-equation ones to 3
#   decimals (table above).
# * $\alpha = 0.0013$ (200 times smaller) is still at $J = 276$ after 3000 iterations.
# * $\alpha = 0.55$ (just above $2/\lambda_{max}$) first drops, then the component along the steepest
#   eigen-direction overshoots more on every step and the cost explodes ($10^8$ after 163 iterations).
#
# Reading the coefficients (yield % per standard deviation): temperature (+4.0), log time (+4.6) and
# EG:PET ratio (+5.1) all raise the yield, as glycolysis kinetics and equilibrium suggest. The largest
# coefficients, however, belong to missing-value flags (EG:PET ratio not reported: +15.5) and to the
# mol% loading, which is reported in only 7 % of runs. Those reflect *which papers report what*, not
# chemistry - a first sign of the lab-to-lab effect discussed at the end.

# %% [markdown]
# ## 4. Ridge and Lasso regularisation
#
# Ridge adds an L2 penalty, $J = \sum w_i(y_i-\hat y_i)^2 + \alpha\sum_j\beta_j^2$, which shrinks
# collinear coefficients towards each other. Lasso uses an L1 penalty $\alpha\sum_j|\beta_j|$, which
# drives weak coefficients exactly to zero and so selects features. $\alpha$ is chosen inside the
# training folds. The curves below show OOF RMSE against $\alpha$ for both outer splits (a diagnostic
# view; the reported scores use the nested search).

# %%
ridge_grid = np.logspace(-1, 5, 13)
lasso_grid = np.logspace(-2, 1.3, 12)
evaluate('Ridge', tuned(scaled(Ridge()), {'ridge__alpha': ridge_grid}))
evaluate('Lasso', tuned(scaled(Lasso(max_iter=20000)), {'lasso__alpha': lasso_grid}))

# %%
rc = curve(lambda a: scaled(Ridge(alpha=a)), ridge_grid)
lc = curve(lambda a: scaled(Lasso(alpha=a, max_iter=20000)), lasso_grid)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
for a_, grid, c, title in [(ax[0], ridge_grid, rc, 'Ridge (L2)'), (ax[1], lasso_grid, lc, 'Lasso (L1)')]:
    for kind in SPLITS:
        a_.plot(grid, c[kind], 'o-', ms=4, color=SPLIT_COL[kind], label=kind)
        i = int(np.argmin(c[kind]))
        a_.plot(grid[i], c[kind][i], 'k*', ms=11)
    a_.axhline(y.std(ddof=0), color='grey', ls=':', lw=1, label='std of yield (mean-only model)')
    a_.set_xscale('log'); a_.set_xlabel('alpha (log scale)'); a_.set_title(title)
ax[0].set_ylabel('OOF RMSE (% yield)')
ax[0].legend(fontsize=8)
fig.suptitle('Cross-validated error vs regularisation strength (star = minimum)', y=1.02)
fig.tight_layout()
savefig(fig, 'fig10_ridge_lasso_cv.png')
plt.show()

# %% [markdown]
# ### Lasso coefficient path and the features Lasso keeps
#
# Fitting Lasso on the full scaled data for decreasing $\alpha$ shows the order in which features enter
# the model. The $\alpha$ used for the "kept" list is chosen by `GroupKFold(4)` on catalyst groups over
# the full dataset.

# %%
path_alphas = np.logspace(1.3, -1.5, 50)
coefs = np.array([Lasso(alpha=a, max_iter=50000).fit(Z, yv, sample_weight=w).coef_ for a in path_alphas])

lasso_full = tuned(scaled(Lasso(max_iter=50000)), {'lasso__alpha': lasso_grid})
lasso_full.fit(X, yv, groups=groups, lasso__sample_weight=w)
a_best = lasso_full.best_params_['lasso__alpha']
kept = pd.Series(lasso_full.best_estimator_[-1].coef_, index=feat_names)
kept = kept[kept.abs() > 1e-8].sort_values(key=np.abs, ascending=False)
print(f"alpha chosen (GroupKFold on catalysts, full data) = {a_best:.3f}")
print(f"Lasso keeps {len(kept)} of {len(feat_names)} columns:")
print(kept.round(2).to_string())

# %% [markdown]
# **Ridge vs Lasso.** On unseen catalysts both curves only reach the level of the mean-only model at
# large $\alpha$, i.e. the best a *linear* model can do here is to shrink almost everything away. Lasso
# does this more gracefully (OOF $R^2$ = 0.06) than Ridge, whose fold-wise choice of $\alpha$ is
# unstable and gives $R^2 = -0.40$. On the random split the Ridge curve has its minimum at small
# $\alpha$ (about 3), but our inner search is grouped by catalyst, so it picks a strong penalty there
# too; this is deliberate, because we tune for the new-catalyst use case.
#
# Lasso keeps only four columns. The largest is the **missing-value flag for the EG:PET ratio** (runs
# whose paper did not report the ratio have higher yields), then catalyst **particle size** (negative:
# smaller particles, more exposed surface, higher yield), and two weak flags (review-table source,
# calcination temperature not reported). A missingness flag being the top "feature" marks a group of
# papers rather than a chemical effect.

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.6))
top = pd.Series(np.abs(coefs).max(0), index=feat_names).sort_values(ascending=False).index[:8]
for j, n in enumerate(feat_names):
    if n in top:
        ax.plot(path_alphas, coefs[:, j], lw=1.8, label=n)
    else:
        ax.plot(path_alphas, coefs[:, j], color='#c8cdc8', lw=0.8)
ax.axvline(a_best, color='k', ls='--', lw=1, label=f'alpha chosen by CV = {a_best:.2f}')
ax.set_xscale('log'); ax.invert_xaxis()
ax.set_xlabel('alpha (log scale, decreasing ->)'); ax.set_ylabel('coefficient (% yield per std)')
ax.set_title('Lasso coefficient paths (8 largest coloured)')
ax.legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1.0, 0.5))
fig.tight_layout()
savefig(fig, 'fig11_lasso_path.png')
plt.show()

# %% [markdown]
# ## 5. K-nearest-neighbours regression
#
# KNN predicts the average yield of the $k$ closest training runs in the standardised feature space,
# $\hat y(x) = \frac{1}{k}\sum_{i\in N_k(x)} y_i$ (or distance-weighted). Small $k$ = low bias, high
# variance; large $k$ = smoother. KNN does not accept sample weights, so it is fitted unweighted.

# %%
evaluate('KNN', tuned(scaled(KNeighborsRegressor()),
                      {'kneighborsregressor__n_neighbors': [3, 5, 7, 10, 15, 20],
                       'kneighborsregressor__weights': ['uniform', 'distance']}))

ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60]
kc = curve(lambda k: scaled(KNeighborsRegressor(n_neighbors=k)), ks)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for kind in SPLITS:
    ax.plot(ks, kc[kind], 'o-', ms=4, color=SPLIT_COL[kind], label=kind)
ax.axhline(y.std(ddof=0), color='grey', ls=':', lw=1, label='std of yield')
ax.set_xscale('log'); ax.set_xticks(ks); ax.set_xticklabels(ks)
ax.set_xlabel('k (number of neighbours)'); ax.set_ylabel('OOF RMSE (% yield)')
ax.set_title('KNN: error vs k (uniform weights)')
ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, 'fig12_knn_k_curve.png')
plt.show()
print({kind: ks[int(np.argmin(v))] for kind, v in kc.items()}, '<- k with lowest OOF RMSE')

# %% [markdown]
# On the random split the best $k$ is small (3): the nearest neighbours of a run are usually other runs
# of the *same catalyst in the same paper*, so copying them works. For unseen catalysts that shortcut
# is gone and the best $k$ is large (20): the model can only average over many loosely similar
# catalysts. Nested KNN reaches OOF $R^2$ = 0.32 (random) and 0.18 (unseen catalyst).

# %% [markdown]
# ## 6. Decision tree regression
#
# A regression tree splits the data on one feature threshold at a time, choosing the split that most
# reduces the (weighted) squared error, $\Delta = SSE_{parent} - (SSE_{left} + SSE_{right})$; each
# leaf predicts the mean yield of its runs. Trees need no scaling, so the tree models get the raw
# features with only median imputation + missing-value indicators in front (thresholds stay in real
# units such as degrees C, and "was BET area reported?" becomes a feature the tree can split on).

# %%
def imputed(model):
    """Median imputation + missing indicators, no scaling (for tree models)."""
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), model)


evaluate('Decision tree', tuned(imputed(DecisionTreeRegressor(random_state=SEED)),
                                {'decisiontreeregressor__max_depth': [2, 3, 4, 6, 8, None],
                                 'decisiontreeregressor__min_samples_leaf': [1, 3, 6]}))

depths = [1, 2, 3, 4, 5, 6, 8, 10, 14]
dc = curve(lambda d: imputed(DecisionTreeRegressor(max_depth=d, random_state=SEED)), depths)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for kind in SPLITS:
    ax.plot(depths, dc[kind], 'o-', ms=4, color=SPLIT_COL[kind], label=kind)
ax.axhline(y.std(ddof=0), color='grey', ls=':', lw=1, label='std of yield')
ax.set_xlabel('max_depth'); ax.set_ylabel('OOF RMSE (% yield)')
ax.set_title('Decision tree: error vs depth')
ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, 'fig13_tree_depth_curve.png')
plt.show()

# %% [markdown]
# The depth curve is the clearest picture of the two validation schemes: on the random split the error
# keeps falling as the tree gets deeper (it memorises catalyst-specific behaviour), while on unseen
# catalysts anything deeper than 3 levels is worse than predicting the mean. The nested search
# accordingly picks depth 2 in every unseen-catalyst fold.

# %% [markdown]
# A depth-3 tree fitted on all 268 runs, to see which splits the algorithm finds first:

# %%
dt3 = imputed(DecisionTreeRegressor(max_depth=3, random_state=SEED)).fit(X, yv, decisiontreeregressor__sample_weight=w)
fig, ax = plt.subplots(figsize=(15, 6.2))
plot_tree(dt3[-1], feature_names=list(dt3[:-1].get_feature_names_out()), filled=True, rounded=True, precision=2,
          impurity=False, fontsize=8, ax=ax)
ax.set_title('Depth-3 regression tree on all runs (value = weighted mean BHET yield, %)')
savefig(fig, 'fig14_decision_tree_depth3.png')
plt.show()

# %% [markdown]
# The first split is on whether the EG:PET ratio was reported at all, again a paper-level effect. Below
# it the tree uses the expected process variables: very short runs (log10 time <= 1.57, i.e. under about
# 37 min) below 187.5 C give low yields (8 %), and among the other runs a heavier lightest metal
# (`m_row_min` > 4.5, i.e. period 5 or 6) goes with lower yields (31 % vs 65 %).

# %% [markdown]
# ## 7. Random forest regression
#
# A random forest averages $B$ trees, each grown on a bootstrap sample with a random subset of features
# tried at every split: $\hat y = \frac1B\sum_b T_b(x)$. Averaging many de-correlated deep trees keeps
# their low bias but cuts the variance of a single tree.

# %%
rf_grid = {'randomforestregressor__max_features': [0.33, 0.6, 1.0], 'randomforestregressor__min_samples_leaf': [1, 3]}
evaluate('Random forest', tuned(imputed(RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)), rf_grid))

rf_full = tuned(imputed(RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1)), rf_grid)
rf_full.fit(X, yv, groups=groups, randomforestregressor__sample_weight=w)
rf_imp = pd.Series(rf_full.best_estimator_[-1].feature_importances_,
                   index=rf_full.best_estimator_[:-1].get_feature_names_out()).sort_values(ascending=False)
print('RF params chosen on full data:', rf_full.best_params_)
print(rf_imp.head(15).round(3).to_string())

# %%
top15 = rf_imp.head(15)[::-1]
def kind_of(c):
    if c in CONDITIONS:
        return 'condition'
    if c.startswith('missingindicator_') or c.startswith('src_'):
        return 'flag'
    return 'catalyst'


KIND_COL = {'condition': AMBER, 'catalyst': GREEN, 'flag': SLATE}
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top15.index, top15.values, color=[KIND_COL[kind_of(c)] for c in top15.index])
ax.set_xlabel('impurity-based importance (mean decrease in squared error)')
ax.set_title('Random forest: top 15 features')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=AMBER, label='reaction condition'), Patch(color=GREEN, label='catalyst descriptor'),
                   Patch(color=SLATE, label='missing-value / source flag')],
          fontsize=8, loc='lower right')
fig.tight_layout()
savefig(fig, 'fig15_rf_importance.png')
plt.show()
share = rf_imp.groupby(rf_imp.index.map(kind_of)).sum().round(2)
print('share of total importance by feature type:', share.to_dict())

# %% [markdown]
# Temperature, reaction time and catalyst loading are the three most important inputs, followed by the
# EG:PET ratio missing flag, the EG:PET ratio itself and catalyst particle size. Element descriptors
# (atomic mass, ionic radius, period, group) each carry a little importance; summed by type, catalyst
# descriptors get 0.44, conditions 0.38 and missing/source flags 0.18 of the total. Impurity importance
# is biased towards continuous features with many split points, so read it as a ranking, not as an
# effect size.

# %% [markdown]
# ## 8. Support vector regression (RBF kernel)
#
# SVR fits $f(x)=\sum_i(\alpha_i-\alpha_i^*)K(x_i,x)+b$ with the RBF kernel
# $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$. Errors smaller than $\varepsilon$ cost nothing (the
# $\varepsilon$-tube); larger errors are penalised linearly with weight $C$.

# %%
evaluate('SVR (RBF)', tuned(scaled(SVR(kernel='rbf')),
                            {'svr__C': [10, 30, 100], 'svr__gamma': ['scale', 0.01, 0.03],
                             'svr__epsilon': [1.0, 5.0]}))

# %% [markdown]
# ## 9. XGBoost - gradient-boosted trees (beyond syllabus)
#
# Boosting adds shallow trees one after another, each fitted to the gradient of the loss left by the
# previous ones: $F_m(x) = F_{m-1}(x) + \eta\,h_m(x)$, with learning rate $\eta$ and an L2 penalty on
# leaf values. Like the other tree models it handles missing values natively.

# %%
xgb_base = XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                        reg_lambda=2.0, random_state=SEED, n_jobs=1, verbosity=0)
evaluate('XGBoost', tuned(xgb_base, {'max_depth': [2, 4], 'learning_rate': [0.03, 0.1]}))

# %% [markdown]
# ## 10. Comparison

# %%
res = pd.DataFrame(RESULTS)
res[['R2', 'RMSE', 'MAE']] = res[['R2', 'RMSE', 'MAE']].round(3)
res.to_csv(os.path.join(RES, 'regression_results.csv'), index=False)
table = res.pivot(index='model', columns='split', values=['R2', 'RMSE', 'MAE'])
table = table.reindex(res.model.unique())
table

# %%
order = list(res.model.unique())
piv = res.pivot(index='model', columns='split', values='R2').reindex(order)
xx = np.arange(len(order))
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, kind in enumerate(['random', 'unseen_catalyst']):
    bars = ax.bar(xx + (i - 0.5) * 0.38, piv[kind], 0.38, color=SPLIT_COL[kind], label=kind)
    for b, v in zip(bars, piv[kind]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01 if v >= 0 else v - 0.015, f"{v:.2f}",
                ha='center', va='bottom' if v >= 0 else 'top', fontsize=7.5)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels(order, rotation=25, ha='right')
ax.set_ylabel('out-of-fold R2')
ax.set_ylim(min(-0.25, piv.values.min() - 0.08), max(0.75, piv.values.max() + 0.08))
ax.set_title('R2 by model: random split vs unseen-catalyst split')
ax.legend()
fig.tight_layout()
savefig(fig, 'fig16_r2_comparison.png')
plt.show()

best = {kind: res[res.split == kind].sort_values('R2', ascending=False).iloc[0] for kind in SPLITS}
for kind, r in best.items():
    print(f"best on {kind:16s}: {r.model}  R2={r.R2:.3f}  RMSE={r.RMSE:.1f}  MAE={r.MAE:.1f}")

# %% [markdown]
# ### Parity plot and residuals of the best unseen-catalyst model

# %%
bname = best['unseen_catalyst'].model
p_u = PRED[(bname, 'unseen_catalyst')]
p_r = PRED[(bname, 'random')]
m_u, m_r = metrics(yv, p_u), metrics(yv, p_r)
fig, ax = plt.subplots(figsize=(5.6, 5.4))
ax.scatter(yv, p_r, s=14, color=AMBER, alpha=0.45, label=f"random split (R2 = {m_r['R2']:.2f})")
ax.scatter(yv, p_u, s=16, color=GREEN, alpha=0.75, label=f"unseen catalyst (R2 = {m_u['R2']:.2f})")
ax.plot([0, 100], [0, 100], 'k--', lw=1)
ax.fill_between([0, 100], [-15, 85], [15, 115], color='grey', alpha=0.08, label='+/- 15 % points')
ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
ax.set_xlabel('reported BHET yield (%)'); ax.set_ylabel('predicted BHET yield (%, out-of-fold)')
ax.set_title(f'Parity plot - {bname}\nunseen catalyst: RMSE = {m_u["RMSE"]:.1f}, MAE = {m_u["MAE"]:.1f} % points')
ax.legend(fontsize=8, loc='upper left')
fig.tight_layout()
savefig(fig, 'fig17_parity_best_unseen.png')
plt.show()

# %%
resid = yv - p_u
T = X.temperature_C.to_numpy()
mw = X.microwave.to_numpy() == 1
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(T[~mw], resid[~mw], s=16, color=GREEN, alpha=0.6, label='conventional heating')
ax.scatter(T[mw], resid[mw], s=22, color=RUST, marker='^', alpha=0.8, label='microwave')
cat = pd.cut(T, [0, 175, 185, 195, 205, 400], labels=['<175', '175-185', '185-195', '195-205', '>205'])
bm = pd.DataFrame({'T': T, 'resid': resid}).groupby(cat, observed=True).agg(
    mean_T=('T', 'mean'), mean_resid=('resid', 'mean'), n=('resid', 'size'))
ax.plot(bm.mean_T, bm.mean_resid, 'k-o', ms=4, lw=1.5, label='mean residual per temperature band')
ax.axhline(0, color='k', lw=0.8, ls='--')
ax.set_xlabel('reaction temperature (C)'); ax.set_ylabel('residual = reported - predicted (% points)')
ax.set_title(f'Residuals vs temperature - {bname}, unseen-catalyst split')
ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, 'fig18_residuals_vs_temperature.png')
plt.show()
print(bm.round(1).to_string())
print(f"corr(residual, temperature) = {np.corrcoef(T, resid)[0, 1]:.3f}")

# %%
# where does the best unseen-catalyst model fail? mean absolute error by catalyst class
err = pd.DataFrame({'class': meta.catalyst_class, 'paper': meta.paper_id, 'abs_err': np.abs(resid)})
print(err.groupby('class').abs_err.agg(['mean', 'count']).round(1).sort_values('mean').to_string())
print(f"\nnotebook run time: {time.time() - T0:.0f} s")

# %% [markdown]
# ## Discussion
#
# 1. **Random split vs unseen catalyst.** Every model loses a lot when the test catalyst has never been
#    seen: the best random-split $R^2$ is 0.45 and the best unseen-catalyst $R^2$ is 0.19, both from the
#    random forest (unseen catalyst: RMSE 25.3 and MAE 19.1 % points, against RMSE 28.4 for the mean).
#    Runs of one catalyst come from one paper: same lab, PET grade, work-up and yield definition
#    (isolated vs HPLC), differing only in time or temperature. A random split lets the model look these
#    up, so its score mostly measures interpolation inside a paper, not prediction for a new material.
# 2. **Why the unseen-catalyst score is low.** Lab-to-lab scatter is large (similar nominal conditions
#    give very different reported yields), catalyst characterisation is sparse (BET area missing in
#    62 % of runs, acid/base site density in 93 %), and with only 86 catalysts a new one is often
#    chemically unlike anything in training. The parity plot shows this: predictions are pulled towards
#    60-80 % and the zero-yield runs are badly over-predicted.
# 3. **Averaging non-linear models beat linear ones.** Yield is bounded (0-100 %), saturates once
#    depolymerisation is complete, and catalyst effects are not additive. Linear models (normal
#    equation, Ridge, Lasso) cannot represent this and either overfit or shrink to the mean. Averaging
#    methods (random forest, KNN with large $k$) are the most robust; a single tree and the boosted
#    trees fit paper-specific patterns and drop more on unseen catalysts.
# 4. **What matters chemically.** Reaction conditions (temperature, time, catalyst loading, EG:PET
#    ratio) carry much of the signal, consistent with glycolysis kinetics. Among catalyst descriptors,
#    particle size and calcination temperature (both linked to surface area and active-site exposure)
#    and the metal's mass and ionic radius rank highest. Residuals show no trend with temperature in the
#    dense 175-205 C range; the 24 runs below 175 C are over-predicted by 11 % points on average.
