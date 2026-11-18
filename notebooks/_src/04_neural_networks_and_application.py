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
# # 04 - Neural networks, model interpretation and application to our ZnO-MgO catalyst
#
# This notebook covers the last part of the course syllabus (neural networks, TensorFlow with Keras)
# and then uses the models to say something about the catalyst we made in the lab.
#
# Sections
# 1. Keras ANN: a plain network (A) and a regularised network (B)
# 2. Physics-informed kinetic-hybrid network (Arrhenius + first-order kinetics)
# 3. XGBoost + SHAP: which inputs drive the predicted yield
# 4. Lab-calibrated model (per-paper offsets)
# 5. Application: predicted BHET yield for the 1:1 ZnO-MgO mixed oxide
# 6. Model comparison summary
#
# Data: the metal-based heterogeneous subset (same as notebooks 02-03). Validation is out-of-fold under
# two splits: `unseen_catalyst` (GroupKFold by catalyst, the headline because our catalyst is new) and
# `random` (shuffled 5-fold, optimistic because the same catalyst appears in train and test).

# %%
import sys, os
sys.path.insert(0, os.path.abspath('../src'))
from common import *
style()

# %%
import time
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
import torch
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import keras
from keras import layers, regularizers

tf.get_logger().setLevel("ERROR")
tf.config.experimental.enable_op_determinism()
torch.set_num_threads(8)
np.random.seed(SEED)
torch.manual_seed(SEED)
T0 = time.time()
print("tensorflow", tf.__version__, "| keras", keras.__version__, "| xgboost", xgb.__version__,
      "| shap", shap.__version__, "| torch", torch.__version__)

# %%
X, y, meta = load_model_data()
w = paper_weights(meta)
SPLITS = {k: splits(meta, k) for k in ["unseen_catalyst", "random"]}
print(f"rows={len(X)}  features={X.shape[1]}  papers={meta.paper_id.nunique()}  catalysts={meta.catalyst_key.nunique()}")
print(f"yield: mean={y.mean():.1f} %, SD={y.std():.1f} %")


def score(yt, p):
    p = np.clip(p, 0, 100)
    return r2_score(yt, p), mean_absolute_error(yt, p)


XGB_KW = dict(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=3, reg_lambda=2.0)


def xgbm(seed=SEED):
    return xgb.XGBRegressor(**XGB_KW, random_state=seed)


RESULTS = []  # rows for results/nn_results.csv

# %% [markdown]
# ### Reference: XGBoost on the same splits
# The tree model from notebook 03 is re-run here on exactly the same folds so the neural networks have a
# fair reference point.

# %%
OOF = {}
for sname, folds in SPLITS.items():
    p = np.zeros(len(y))
    for tr, te in folds:
        m = xgbm().fit(X.iloc[tr], y.iloc[tr], sample_weight=w[tr])
        p[te] = m.predict(X.iloc[te])
    OOF[("XGBoost", sname)] = np.clip(p, 0, 100)
    r2, mae = score(y, p)
    RESULTS.append(dict(model="XGBoost (reference)", split=sname, R2=r2, R2_sd=np.nan, MAE=mae, MAE_sd=np.nan,
                        n_seeds=1, rows_scored=len(y)))
    print(f"XGBoost  {sname:16s} R2={r2:6.3f}  MAE={mae:5.1f}")

# %% [markdown]
# ## 1. Keras ANN
#
# Inputs: the 49 features go through the same median imputer (with missing-value indicator columns) and
# standard scaler as in notebook 03, fitted on the training fold only. The target is scaled to 0-1
# (yield/100). Rows are weighted by 1/sqrt(rows of the paper) so that one paper with many rows does not
# dominate the loss.
#
# * **Network A** - 64-32 ReLU, linear output, Adam (lr = 1e-3), MSE loss, 200 epochs, no regularisation.
# * **Network B** - same layout + L2 penalty (1e-3) on every weight matrix + dropout 0.2 after each hidden
#   layer + EarlyStopping (patience 30 epochs on the validation MSE, at most 300 epochs, best weights restored).
#
# Both networks train on 80 % of the training fold; the other 20 % is an inner validation set used
# for the learning curves and, for B, for early stopping. In the `unseen_catalyst` split the inner
# validation set is also split by catalyst so that early stopping sees the same kind of problem as the
# test fold. The test fold is never touched during training.

# %%
EPOCHS_A, EPOCHS_B_MAX, PATIENCE, BATCH = 200, 300, 30, 32


def make_net(n_in, kind, seed):
    keras.utils.set_random_seed(seed)
    reg = regularizers.l2(1e-3) if kind == "B" else None
    net = keras.Sequential([keras.Input((n_in,))])
    for units in (64, 32):
        net.add(layers.Dense(units, activation="relu", kernel_regularizer=reg))
        if kind == "B":
            net.add(layers.Dropout(0.2))
    net.add(layers.Dense(1))
    net.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mse"])
    return net


def inner_split(tr, sname, seed):
    if sname == "unseen_catalyst":
        cv = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        a, b = next(cv.split(tr, groups=meta.catalyst_key.to_numpy()[tr]))
    else:
        a, b = next(ShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(tr))
    return tr[a], tr[b]


def keras_fold(tr, te, sname, kind, seed, record=False):
    fit_idx, val_idx = inner_split(tr, sname, seed)
    prep = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    prep.fit(X.iloc[tr])  # imputer + scaler fitted on the training fold
    Z = lambda idx: prep.transform(X.iloc[idx]).astype("float32")
    yy = lambda idx: (y.to_numpy()[idx] / 100).astype("float32")
    sw = (w[fit_idx] / w[fit_idx].mean()).astype("float32")
    net = make_net(Z(fit_idx).shape[1], kind, seed)
    # tf.data pipelines (cached, reshuffled every epoch) are much faster than passing arrays to fit()
    train_ds = tf.data.Dataset.from_tensor_slices((Z(fit_idx), yy(fit_idx), sw)).cache() \
        .shuffle(len(fit_idx), seed=seed).batch(BATCH)
    val_ds = tf.data.Dataset.from_tensor_slices((Z(val_idx), yy(val_idx))).batch(256).cache()
    cb = [keras.callbacks.EarlyStopping(monitor="val_mse", patience=PATIENCE, restore_best_weights=True)] \
        if kind == "B" else []
    # network A only needs the validation set when its learning curve is recorded
    hist = net.fit(train_ds, validation_data=val_ds if (kind == "B" or record) else None,
                   epochs=EPOCHS_A if kind == "A" else EPOCHS_B_MAX, verbose=0, callbacks=cb)
    pred = net(Z(te), training=False).numpy().ravel() * 100
    return np.clip(pred, 0, 100), hist.history


SEEDS_A, SEEDS_B = [SEED], [SEED, SEED + 1, SEED + 2]
keras_pred, histories, stop_epochs = {}, {}, []
t = time.time()
for sname, folds in SPLITS.items():
    for kind, seeds in (("A", SEEDS_A), ("B", SEEDS_B)):
        for s in seeds:
            p = np.zeros(len(y))
            for k, (tr, te) in enumerate(folds):
                rec = k == 0 and s == SEED and sname == "unseen_catalyst"
                p[te], h = keras_fold(tr, te, sname, kind, s, record=rec)
                if kind == "B":
                    stop_epochs.append(len(h["loss"]))
                if rec:
                    histories[kind] = h
            keras_pred[(kind, sname, s)] = p
print(f"Keras CV done in {time.time() - t:.0f} s")
n_in = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()).fit_transform(X).shape[1]
print(f"network inputs after imputation (incl. missing-value indicators): {n_in}; "
      f"trainable weights: {make_net(n_in, 'A', SEED).count_params()}")
print(f"Network B: early stopping ended training after {np.min(stop_epochs)}-{np.max(stop_epochs)} epochs "
      f"(median {np.median(stop_epochs):.0f})")

# %%
for sname in SPLITS:
    for kind, seeds, label in (("A", SEEDS_A, "Keras ANN A (64-32, no reg.)"),
                               ("B", SEEDS_B, "Keras ANN B (L2 + dropout + early stop)")):
        sc = np.array([score(y, keras_pred[(kind, sname, s)]) for s in seeds])
        OOF[(f"Keras {kind}", sname)] = np.mean([keras_pred[(kind, sname, s)] for s in seeds], axis=0)
        RESULTS.append(dict(model=label, split=sname, R2=sc[:, 0].mean(),
                            R2_sd=sc[:, 0].std(ddof=1) if len(seeds) > 1 else np.nan,
                            MAE=sc[:, 1].mean(), MAE_sd=sc[:, 1].std(ddof=1) if len(seeds) > 1 else np.nan,
                            n_seeds=len(seeds), rows_scored=len(y)))
keras_table = pd.DataFrame(RESULTS).round(3)
keras_table

# %% [markdown]
# Learning curves for one fold (fold 1 of the `unseen_catalyst` split, seed 42). The curves show the
# unregularised MSE converted to RMSE in yield percentage points, so A and B are on the same scale
# (B's training loss also contains the L2 term, which is not plotted).

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, kind, title in zip(axes, ("A", "B"), ("Network A: no regularisation", "Network B: L2 + dropout + early stopping")):
    h = histories[kind]
    ep = np.arange(1, len(h["mse"]) + 1)
    ax.plot(ep, np.sqrt(h["mse"]) * 100, color=GREEN, lw=1.8, label="training (inner 80 %)")
    ax.plot(ep, np.sqrt(h["val_mse"]) * 100, color=RUST, lw=1.8, label="validation (inner 20 %)")
    best = int(np.argmin(h["val_mse"]))
    ax.axvline(best + 1, color=SLATE, ls=":", lw=1)
    ax.annotate(f"lowest val. error\nepoch {best + 1}", (best + 1, np.sqrt(h["val_mse"][best]) * 100),
                xytext=(8, 25), textcoords="offset points", fontsize=8, color=SLATE)
    ax.set_title(title)
    ax.set_xlabel("epoch")
axes[0].set_ylabel("RMSE (yield % points)")
axes[0].legend(loc="upper right")
axes[0].set_ylim(0, None)
fig.suptitle("Keras learning curves, unseen-catalyst fold 1", y=1.02, fontweight="bold")
savefig(fig, "fig26_keras_learning_curves.png")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
tab = pd.DataFrame(RESULTS)
names = ["XGBoost (reference)", "Keras ANN A (64-32, no reg.)", "Keras ANN B (L2 + dropout + early stop)"]
short = ["XGBoost", "Keras A", "Keras B"]
xpos = np.arange(len(names))
for ax, metric in zip(axes, ("R2", "MAE")):
    span = 0.06 if metric == "R2" else 1.2  # gap between bar end (incl. error bar) and its label
    for j, (sname, col) in enumerate((("unseen_catalyst", GREEN), ("random", AMBER))):
        sub = tab[tab.split == sname].set_index("model").loc[names]
        err = sub[f"{metric}_sd"].to_numpy()
        xs = xpos + (j - 0.5) * 0.38
        ax.bar(xs, sub[metric], width=0.36, color=col, edgecolor="white", linewidth=2,
               label=sname.replace("_", " "))
        has = ~np.isnan(err)
        ax.errorbar(xs[has], sub[metric].to_numpy()[has], yerr=err[has], fmt="none", ecolor="#222", capsize=3, lw=1)
        for xi, v, e in zip(xs, sub[metric], np.nan_to_num(err)):
            off = (e + span * 0.4) if v >= 0 else -(e + span)
            ax.text(xi, v + off, f"{v:.2f}" if metric == "R2" else f"{v:.1f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_xticks(xpos, short)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
ax0, ax1 = axes
ax0.set_ylabel("out-of-fold R$^2$")
ax1.set_ylabel("out-of-fold MAE (% points)")
ax0.set_title("R$^2$ (higher is better)")
ax1.set_title("MAE (lower is better)")
ax0.set_ylim(min(tab.R2.min() - 0.25, -0.2), 0.75)
ax1.set_ylim(0, tab.MAE.max() + 5)
h, l = ax0.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Keras networks vs XGBoost (Keras B: mean +/- SD of 3 seeds)", y=1.09, fontweight="bold")
savefig(fig, "fig27_keras_cv_scores.png")
plt.show()

# %% [markdown]
# **What the Keras results say.**
# * Network A is a textbook case of overfitting. In the plotted fold its training RMSE keeps falling while
#   the validation RMSE is lowest after a few dozen epochs and then climbs steadily: with about 170 rows in
#   each inner training set and several thousand weights (printed above), it memorises the training
#   catalysts. Its unseen-catalyst R2 is strongly negative, i.e. worse than always predicting the mean.
# * Network B (L2 + dropout + early stopping) keeps the training and validation curves together and stops
#   when validation error stops improving. It is clearly better than A for unseen catalysts; in the random
#   split it has a slightly higher R2 but a slightly higher MAE, i.e. no real gain. Its R2 for unseen
#   catalysts is still negative. The seed-to-seed SD
#   is small compared with the gap to XGBoost, so the ranking is not a seed effect.
# * Neither network beats the XGBoost reference. Tree ensembles cope better with the many missing
#   descriptors (BET, calcination T and particle size are missing in 60-75 % of rows) and with step-like
#   effects of 0/1 flags than a small dense network trained on a few hundred rows.

# %% [markdown]
# ## 2. Physics-informed kinetic-hybrid network
#
# Instead of letting the network output the yield directly, the yield is forced into a kinetic form:
#
# $$Y = Y_{max}\,[1 - \exp(-k\,t)], \qquad k = A\,\exp\!\left[-\frac{E_a}{R}\left(\frac{1}{T} - \frac{1}{T_{ref}}\right)\right]\,(\text{loading})^{a}$$
#
# * first-order approach to a plateau in time t (glycolysis is usually modelled as pseudo-first order in ester bonds),
# * Arrhenius temperature dependence with a reference temperature T_ref = 180 C (453.15 K),
# * a power-law effect of catalyst loading (relative to the median loading), with a learnable order a >= 0.
#
# A small torch network (32-32 SiLU, dropout 0.1) maps the catalyst and condition descriptors (everything
# except T and t) to three numbers per row: ln A, Ea and Ymax. Ea is bounded to 74-135 kJ/mol around a
# 100 kJ/mol prior and Ymax to 0-100 %. T and t then enter only through the kinetic equation, so the
# predicted yield always rises with time and temperature. The model is an average of 3 seeds, trained
# for 1500 full-batch AdamW steps on the paper-weighted MSE (ported from the earlier `train_v2.py`).

# %%
R_GAS, T_REF, EA0 = 8.314e-3, 453.15, 100.0  # kJ/mol/K, K, kJ/mol


class Hybrid(torch.nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, 32), torch.nn.SiLU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 3))
        self.a_load = torch.nn.Parameter(torch.tensor(0.5))
        self.ln_k0 = torch.nn.Parameter(torch.tensor(np.log(1 / 60.0), dtype=torch.float32))

    def parts(self, z, T, load):
        o = self.net(z)
        Ea = EA0 * torch.exp(0.3 * torch.tanh(o[:, 1]))  # 74-135 kJ/mol
        ymax = 100 * torch.sigmoid(1.5 + o[:, 2])
        k = torch.exp(self.ln_k0 + o[:, 0] - Ea / R_GAS * (1 / T - 1 / T_REF)) * torch.pow(load, torch.relu(self.a_load))
        return Ea, ymax, k

    def forward(self, z, T, t, load):
        Ea, ymax, k = self.parts(z, T, load)
        return ymax * (1 - torch.exp(-k * t))


def hybrid_fit(Xtr, ytr, wtr, seeds=(0, 1, 2), steps=1500):
    cat_cols = [c for c in Xtr.columns if c not in ("temperature_C", "log10_time_min")]
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr[cat_cols])
    sc = StandardScaler().fit(imp.transform(Xtr[cat_cols]))
    load_med = np.nanmedian(Xtr.catalyst_wt_pct_of_pet)

    def tensors(Xd):
        z = torch.tensor(np.nan_to_num(sc.transform(imp.transform(Xd[cat_cols]))), dtype=torch.float32)
        T = torch.tensor(Xd.temperature_C.to_numpy() + 273.15, dtype=torch.float32)
        t = torch.tensor(10 ** Xd.log10_time_min.to_numpy(), dtype=torch.float32)
        L = Xd.catalyst_wt_pct_of_pet.fillna(load_med).clip(lower=0.05).to_numpy() / load_med
        return z, T, t, torch.tensor(L, dtype=torch.float32)

    z, T, t, L = tensors(Xtr)
    yt = torch.tensor(np.asarray(ytr), dtype=torch.float32)
    wt = torch.tensor(wtr / wtr.mean(), dtype=torch.float32)
    models = []
    for s in seeds:
        torch.manual_seed(SEED + s)
        m = Hybrid(z.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(steps):
            opt.zero_grad()
            loss = (wt * (m(z, T, t, L) - yt) ** 2).mean()
            loss.backward()
            opt.step()
        m.eval()
        models.append(m)

    def predict(Xd):
        with torch.no_grad():
            return np.mean([m(*tensors(Xd)).numpy() for m in models], axis=0)

    def parts(Xd):
        with torch.no_grad():
            z, T, t, L = tensors(Xd)
            out = [m.parts(z, T, L) for m in models]
            return [np.mean([o[i].numpy() for o in out], axis=0) for i in range(3)]

    predict.parts = parts
    predict.models = models
    return predict


t = time.time()
for sname, folds in SPLITS.items():
    p = np.zeros(len(y))
    for tr, te in folds:
        f = hybrid_fit(X.iloc[tr], y.iloc[tr], w[tr])
        p[te] = f(X.iloc[te])
    OOF[("Hybrid", sname)] = np.clip(p, 0, 100)
    r2, mae = score(y, p)
    RESULTS.append(dict(model="Kinetic-hybrid NN (torch)", split=sname, R2=r2, R2_sd=np.nan, MAE=mae, MAE_sd=np.nan,
                        n_seeds=3, rows_scored=len(y)))
    print(f"Hybrid  {sname:16s} R2={r2:6.3f}  MAE={mae:5.1f}")
print(f"hybrid CV done in {time.time() - t:.0f} s")

# %% [markdown]
# The hybrid is fitted once more on all 268 rows to look at what it learned. Section 5 defines our
# ZnO-MgO catalyst; the helper that turns it into a feature row is defined here so the hybrid can also be
# asked about it.

# %%
DF_CLEAN = load_clean()
CATALYST = {  # our catalyst, described the same way as the dataset rows (from scripts/predict.py)
    "catalyst_formula": "ZnO-MgO", "catalyst_name": "ZnO-MgO (1:1, co-precipitated)",
    "catalyst_class": "mixed_oxide", "homogeneous": "False", "active_metals": "Zn,Mg", "support": None,
    "calcination_temp_C": 500, "bet_area_m2g": 30, "particle_size_nm": 25,
    "acid_sites_mmolg": None, "base_sites_mmolg": None, "pet_source": "bottle", "heating_mode": "conventional",
    "source_type": "original", "cycle_number": 1, "pet_particle_size_mm": None,
}


def catalyst_rows(conditions):
    """conditions: DataFrame with temperature_C, time_min, eg_to_pet_mass_ratio, catalyst_wt_pct_of_pet."""
    recs = [{**CATALYST, **r, "catalyst_loading_raw": f"{r['catalyst_wt_pct_of_pet']} wt%", "bhet_yield_pct": 0.0}
            for r in conditions.to_dict("records")]
    q = pd.DataFrame(recs)
    for c in DF_CLEAN.columns:
        if c not in q:
            q[c] = np.nan
    Xq, _, _ = build(q)
    return Xq.reindex(columns=X.columns)


hyb_all = hybrid_fit(X, y, w)
Ea_rows, ymax_rows, k_rows = hyb_all.parts(X)
print(f"learned loading order a = {np.mean([torch.relu(m.a_load).item() for m in hyb_all.models]):.2f}")
cat_Ea = pd.Series(Ea_rows).groupby(meta.catalyst_key).mean()
print(f"learned Ea over {len(cat_Ea)} catalysts: median {cat_Ea.median():.0f} kJ/mol, "
      f"5-95 % range {cat_Ea.quantile(.05):.0f}-{cat_Ea.quantile(.95):.0f} kJ/mol")
at_bound = ((cat_Ea < EA0 * np.exp(-0.3) + 2) | (cat_Ea > EA0 * np.exp(0.3) - 2)).mean()
print(f"catalysts within 2 kJ/mol of the allowed bounds (74 or 135 kJ/mol): {100 * at_bound:.0f} %")

t_curve = np.geomspace(1, 720, 80)
hyb_curves = {}
for Tc in (160, 180, 197):
    cond = pd.DataFrame({"temperature_C": Tc, "time_min": t_curve, "eg_to_pet_mass_ratio": 6.0,
                         "catalyst_wt_pct_of_pet": 4.0})
    hyb_curves[Tc] = hyb_all(catalyst_rows(cond))
zm = catalyst_rows(pd.DataFrame({"temperature_C": [160, 180, 197], "time_min": 120, "eg_to_pet_mass_ratio": 6.0,
                                 "catalyst_wt_pct_of_pet": 4.0}))
Ea_zm, ymax_zm, _ = hyb_all.parts(zm)
print(f"ZnO-MgO according to the hybrid (mean of 3 seeds): Ea = {Ea_zm[1]:.0f} kJ/mol, Ymax = {ymax_zm[1]:.0f} %")
for Tc in (160, 180, 197):
    c = hyb_curves[Tc]
    t90 = t_curve[np.argmax(c >= 0.9 * c[-1])]
    print(f"  {Tc} C: yield after 1 min = {c[0]:.0f} %, 90 % of the plateau ({c[-1]:.0f} %) reached after {t90:.1f} min")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axes[0]
ax.hist(cat_Ea, bins=np.arange(72, 138, 3), color=GREEN, edgecolor="white")
ax.axvline(EA0, color=SLATE, ls="--", lw=1)
ax.text(EA0 + 1, ax.get_ylim()[1] * 0.92, "prior 100 kJ/mol", fontsize=8, color=SLATE)
ax.axvline(Ea_zm[1], color=RUST, lw=1.6)
ax.text(Ea_zm[1] + 1, ax.get_ylim()[1] * 0.78, "ZnO-MgO", fontsize=8, color=RUST)
ax.set_xlabel("learned activation energy Ea (kJ/mol)")
ax.set_ylabel("number of catalysts")
ax.set_title("(a) Ea per catalyst (fit on all rows)")
ax = axes[1]
for Tc, col in zip((160, 180, 197), (SLATE, GREEN, RUST)):
    ax.plot(t_curve, hyb_curves[Tc], color=col, lw=2, label=f"{Tc} C")
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 120, 600], ["1", "3", "10", "30", "120", "600"])
ax.set_xlim(1, 720)
ax.set_xlabel("time (min, log scale)")
ax.set_ylabel("predicted BHET yield (%)")
ax.set_ylim(0, 100)
ax.set_title("(b) ZnO-MgO curve implied by the hybrid")
ax.legend(title="EG:PET 6, 4 wt%", loc="lower right")
savefig(fig, "fig28_kinetic_hybrid.png")
plt.show()

# %% [markdown]
# **Hybrid result.** The kinetic form gives curves with the right shape by construction (yield rises with
# time and temperature and levels off at Ymax), which is its main attraction. But:
# * Its out-of-fold R2 for unseen catalysts is negative (table above; an earlier run gave about -0.5), worse
#   than plain XGBoost. With 268 rows from 32 papers, the network that maps descriptors to (ln A, Ea, Ymax)
#   fits the training catalysts and extrapolates badly to new ones. The kinetic structure constrains the
#   shape of the curve, not the plateau level, and the plateau is exactly what differs most between papers.
# * The learned Ea values pile up at the two bounds of the allowed range (panel a), so they are not
#   physically meaningful activation energies; they only show that the data cannot pin down Ea.
# * For ZnO-MgO the hybrid predicts more than half of the plateau yield after 1 minute and the plateau within
#   minutes even at 160 C (panel b and the printout), so after about half an hour the three temperatures
#   give the same yield. This is not realistic for a heterogeneous catalyst. In the data, 95 % of rows have a
#   reaction time of 30 min or more (median 2 h), and almost all are end-point yields, so there is very
#   little information about the early, rising part of the curve and the network is free to make k large.

# %% [markdown]
# ## 3. XGBoost + SHAP
#
# Final XGBoost model on all 268 rows (paper weights), explained with SHAP (TreeExplainer). A SHAP value is
# how many yield percentage points one input moves one prediction away from the average prediction.

# %%
xgb_final = xgbm().fit(X, y, sample_weight=w)
explainer = shap.TreeExplainer(xgb_final)
sv = explainer(X)
imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv.values).mean(0)})
imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
imp["mean_abs_shap"] = imp.mean_abs_shap.round(3)
imp["missing_pct"] = [round(100 * X[c].isna().mean(), 1) for c in imp.feature]
imp.to_csv(os.path.join(RES, "shap_importance.csv"), index=False)
print(f"base value (average prediction) = {float(np.atleast_1d(sv.base_values)[0]):.1f} %")
imp.head(15)

# %%
plt.figure()
shap.plots.beeswarm(sv, max_display=15, show=False, plot_size=(8, 6))
fig = plt.gcf()
fig.axes[0].set_title("SHAP values, final XGBoost model (268 rows)")
fig.axes[0].set_xlabel("SHAP value (change in predicted yield, % points)")
savefig(fig, "fig29_shap_beeswarm.png")
plt.show()

# %%
GROUP = {**{c: "reaction condition" for c in CONDITIONS}}
top = imp.head(15).iloc[::-1]
cols = [AMBER if GROUP.get(f) == "reaction condition" else GREEN for f in top.feature]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top.feature, top.mean_abs_shap, color=cols, edgecolor="white")
for yi, v in enumerate(top.mean_abs_shap):
    ax.text(v + 0.05, yi, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel("mean |SHAP| (yield % points)")
ax.set_title("Top 15 inputs by mean |SHAP|")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=AMBER), plt.Rectangle((0, 0), 1, 1, color=GREEN)],
          labels=["reaction condition", "catalyst descriptor"], loc="lower right")
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
savefig(fig, "fig30_shap_importance_bar.png")
plt.show()

# %% [markdown]
# **Reading the SHAP plots.**
# * The four reaction conditions are the top four inputs: EG:PET ratio, time, catalyst loading and
#   temperature. High values push the predicted yield up, as expected: more glycol shifts the
#   transesterification equilibrium towards BHET, and longer time / higher temperature bring the reaction
#   closer to completion. Low temperatures give the largest single negative contributions (down to about
#   -25 points).
# * Catalyst descriptors come next: calcination temperature, `has_Zn`, the largest metal ionic radius, BET
#   area and particle size. Zn-containing catalysts get a positive push of a few points (in the raw data
#   their mean yield is also higher than the rest), which matters for our ZnO-MgO catalyst. Higher
#   calcination temperatures and larger BET values are associated with slightly lower predictions.
# * Calcination temperature, BET and particle size are missing in 60-75 % of rows (grey points), so part of
#   their importance is "was it reported" rather than "what was the value".
# * SHAP shows what the model uses, not cause and effect. With 32 papers, a descriptor can rank high just
#   because it separates one high-yield paper from the rest.

# %% [markdown]
# ## 4. Lab-calibrated model (per-paper offsets)
#
# Part of the error for a new catalyst is not about the catalyst at all: each lab has its own way of
# isolating and weighing BHET (washing, recrystallisation, drying), which shifts all its yields up or down.
# Model: yield = f(catalyst, conditions) + offset[lab]. The offsets and f are fitted by backfitting
# (4 rounds: fit XGBoost on yield - offset, then offset = sum of residuals / (n + 3) for each paper; the
# "+3" shrinks offsets of papers with few rows towards 0).
#
# Test: a new catalyst inside a lab whose offset is known from the OTHER catalysts it reported. Groups are
# (paper, catalyst) pairs in GroupKFold(5); only papers with at least 2 catalysts can be scored. The
# source-type flag is dropped here because the offset already absorbs it.

# %%
SHRINK = 3.0
XL = X.drop(columns=[c for c in ("src_dataset", "src_review") if c in X.columns])


def fit_with_offsets(Xtr, ytr, ptr, wtr, iters=4):
    off = pd.Series(0.0, index=pd.unique(ptr))
    for _ in range(iters):
        m = xgbm().fit(Xtr, ytr - off.reindex(ptr).to_numpy(), sample_weight=wtr)
        r = pd.Series(ytr - m.predict(Xtr)).groupby(ptr)
        off = r.sum() / (r.count() + SHRINK)
    return m, off


groups = (meta.paper_id + "|" + meta.catalyst_key).to_numpy()
ncat = meta.groupby("paper_id").catalyst_key.transform("nunique").to_numpy()
papers = meta.paper_id.to_numpy()
pred_plain, pred_off, scored = np.full(len(y), np.nan), np.full(len(y), np.nan), np.zeros(len(y), bool)
for tr, te in GroupKFold(5).split(XL, y, groups):
    plain = xgbm().fit(XL.iloc[tr], y.iloc[tr], sample_weight=w[tr])
    m, off = fit_with_offsets(XL.iloc[tr], y.to_numpy()[tr], papers[tr], w[tr])
    pred_plain[te] = plain.predict(XL.iloc[te])
    pred_off[te] = m.predict(XL.iloc[te]) + off.reindex(papers[te]).fillna(0).to_numpy()
    scored[te] = np.isin(papers[te], off.index) & (ncat[te] >= 2)

yt_lab = y.to_numpy()[scored]
lab_rows = []
for name, p in (("XGBoost, no offset", pred_plain), ("XGBoost + lab offset", pred_off)):
    r2, mae = score(yt_lab, p[scored])
    lab_rows.append(dict(model=name, split="new catalyst, known lab", R2=r2, R2_sd=np.nan, MAE=mae, MAE_sd=np.nan,
                         n_seeds=1, rows_scored=int(scored.sum())))
RESULTS += lab_rows
_, off_all = fit_with_offsets(XL, y.to_numpy(), papers, w)
print(f"scored rows: {scored.sum()} from {meta.paper_id[scored].nunique()} papers")
print(f"offsets fitted on all rows: SD = {off_all.std():.1f} % points, range {off_all.min():.1f} to {off_all.max():.1f}")
pd.DataFrame(lab_rows)[["model", "rows_scored", "R2", "MAE"]].round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
o = off_all.sort_values()
ax.bar(np.arange(len(o)), o.to_numpy(), color=[RUST if v < 0 else GREEN for v in o], edgecolor="white")
ax.axhline(0, color="#888", lw=0.8)
ax.set_xticks([])
ax.set_xlabel(f"papers / labs (n = {len(o)}), sorted")
ax.set_ylabel("lab offset (yield % points)")
ax.set_title("(a) Learned lab offsets (all rows)")
ax = axes[1]
for p, col, lab in ((pred_plain, SLATE, "no offset"), (pred_off, GREEN, "with lab offset")):
    ax.scatter(yt_lab, np.clip(p[scored], 0, 100), s=16, alpha=0.6, color=col, label=lab, edgecolor="none")
ax.plot([0, 100], [0, 100], color="#888", lw=0.8)
ax.set_xlim(0, 102)
ax.set_ylim(0, 102)
ax.set_xlabel("reported BHET yield (%)")
ax.set_ylabel("predicted BHET yield (%)")
ax.set_title(f"(b) New catalyst in a known lab ({scored.sum()} rows)")
ax.legend(loc="upper left")
savefig(fig, "fig31_lab_offset.png")
plt.show()

# %% [markdown]
# **Result.** On the 168 rows (10 papers) that can be scored this way, adding the lab offset improves R2
# and MAE only slightly (table above). The fitted offsets are small (a few points, panel a) because of the
# shrinkage and because the tree model already picks up part of each paper's level through descriptors that
# are specific to that paper. So most of the remaining error comes from the catalyst and conditions, not
# from a constant lab bias.
#
# **Practical recipe for our own lab.** The offset only helps if it is known, so before trusting a
# prediction for the ZnO-MgO catalyst:
# 1. Run 1-2 reference experiments in our autoclave with a simple catalyst that the literature covers well
#    (for example commercial ZnO) at conditions inside the data range (e.g. 180-197 C, 2-4 h, EG:PET 4-6).
# 2. Compare the measured yields with the model predictions for those runs:
#    offset = sum(measured - predicted) / (n + 3). With n = 1 only a quarter of the gap is applied, which is
#    deliberate because one run is noisy.
# 3. Add this offset to the ZnO-MgO predictions in section 5.

# %% [markdown]
# ## 5. Application: 1:1 ZnO-MgO mixed oxide
#
# Our catalyst (made in the lab under a separate project): 1:1 molar ZnO-MgO, co-precipitated from ZnCl2 and
# Mg(NO3)2, calcined at 500 C. Expected BET 25-40 m2/g and crystallite size 15-35 nm; until they are
# measured we use BET = 30 m2/g and particle size = 25 nm. It is tested at 180 C in a 50 mL autoclave with
# 2.5 g PET (clear bottle flakes).
#
# Model: 20 XGBoost models, each trained on a bootstrap resample of whole papers (ported from
# `scripts/predict.py`). The mean of the 20 predictions is the estimate and the 10th-90th percentile is the
# band. Because papers, not rows, are resampled, the band widens where the literature disagrees or is thin.

# %%
paper_ids = meta.paper_id.unique()
boot_models = []
for b in range(20):
    rng = np.random.default_rng(SEED + b)
    pick = rng.choice(paper_ids, len(paper_ids), replace=True)
    idx = np.concatenate([np.where(meta.paper_id.to_numpy() == p)[0] for p in pick])
    boot_models.append(xgbm(SEED + b).fit(X.iloc[idx], y.iloc[idx], sample_weight=w[idx]))


def predict_band(cond):
    P = np.clip(np.array([m.predict(catalyst_rows(cond)) for m in boot_models]), 0, 100)
    out = cond.copy()
    out["pred_yield"] = P.mean(0).round(1)
    out["low_10pct"] = np.percentile(P, 10, axis=0).round(1)
    out["high_90pct"] = np.percentile(P, 90, axis=0).round(1)
    return out


GRID = {"temperature_C": [160, 170, 180, 190, 197], "time_min": [30, 60, 120, 240, 600],
        "eg_to_pet_mass_ratio": [6.0], "catalyst_wt_pct_of_pet": [4.0]}
grid = pd.MultiIndex.from_product(GRID.values(), names=GRID.keys()).to_frame(index=False)
grid = predict_band(grid)
grid.to_csv(os.path.join(RES, "zno_mgo_prediction.csv"), index=False)
print("Predicted BHET yield (%) for ZnO-MgO, EG:PET 6, 4 wt% (rows = T in C, columns = time in min)")
print(grid.pivot(index="temperature_C", columns="time_min", values="pred_yield").to_string())
grid[grid.temperature_C == 180]

# %% [markdown]
# Range check: how much of the data is near these conditions? A prediction is only as good as the
# number of similar experiments behind it.

# %%
Xt = 10 ** X.log10_time_min
near = (X.temperature_C.between(170, 197)) & Xt.between(60, 240)
print(f"rows at 170-197 C and 1-4 h: {near.sum()} of {len(X)}")
has_mg = meta.catalyst_name.astype(str).str.contains("Mg")
print(f"  of which mixed oxides: {(near & (X.cls_mixed_oxide == 1)).sum()}, containing Zn: {(near & (X.has_Zn == 1)).sum()}, "
      f"containing Mg: {(near & has_mg).sum()}")
print(f"whole subset: mixed-oxide rows {int(X.cls_mixed_oxide.sum())}, Zn rows {int(X.has_Zn.sum())} "
      f"({meta.catalyst_key[X.has_Zn == 1].nunique()} catalysts), Mg rows {int(has_mg.sum())}")
zm_like = meta.catalyst_name[(X.has_Zn == 1) & has_mg].unique()
print("catalysts containing both Zn and Mg:", list(zm_like) if len(zm_like) else "none")

# %%
cmap = LinearSegmentedColormap.from_list("grn", ["#f3f7f2", "#9cc5a8", GREEN, "#0d3b2a"])
piv = grid.pivot(index="temperature_C", columns="time_min", values="pred_yield")
lo = grid.pivot(index="temperature_C", columns="time_min", values="low_10pct")
hi = grid.pivot(index="temperature_C", columns="time_min", values="high_90pct")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
im = ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=100, origin="lower", aspect="auto")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.iat[i, j]
        ax.text(j, i, f"{v:.0f}\n({lo.iat[i, j]:.0f}-{hi.iat[i, j]:.0f})", ha="center", va="center",
                fontsize=8, color="white" if v > 55 else "#1b1b1b")
ax.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
ax.set_yticks(range(piv.shape[0]), [str(r) for r in piv.index])
ax.set_xlabel("reaction time (min)")
ax.set_ylabel("temperature (C)")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.9)
cb.set_label("predicted BHET yield (%)")
ax.set_title("ZnO-MgO (1:1): predicted yield, mean (10-90 % band)\nEG:PET 6, catalyst 4 wt% of PET")
savefig(fig, "fig32_zno_mgo_heatmap.png")
plt.show()

# %%
curves = predict_band(pd.DataFrame([{"temperature_C": Tc, "time_min": tm, "eg_to_pet_mass_ratio": 6.0,
                                     "catalyst_wt_pct_of_pet": 4.0} for Tc in (160, 180, 197) for tm in np.geomspace(10, 720, 60)]))
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.axhspan(88, 93, color=AMBER, alpha=0.18, lw=0)
ax.text(11, 90.5, "lab manual target, clear flakes (88-93 %)", fontsize=8, va="center", color="#6b4a12")
for Tc, col in zip((160, 180, 197), (SLATE, GREEN, RUST)):
    c = curves[curves.temperature_C == Tc]
    ax.fill_between(c.time_min, c.low_10pct, c.high_90pct, color=col, alpha=0.15, lw=0)
    ax.plot(c.time_min, c.pred_yield, color=col, lw=2, label=f"{Tc} C (XGBoost, 10-90 % band)")
ax.plot(t_curve[t_curve >= 10], hyb_curves[180][t_curve >= 10], color=GREEN, lw=1.2, ls="--",
        label="180 C (kinetic hybrid)")
ax.set_xscale("log")
ax.set_xticks([15, 30, 60, 120, 240, 600], ["15", "30", "60", "120", "240", "600"])
ax.set_xlim(10, 720)
ax.set_ylim(0, 100)
ax.set_xlabel("time (min, log scale)")
ax.set_ylabel("predicted BHET yield (%)")
ax.set_title("ZnO-MgO: predicted yield vs time (EG:PET 6, 4 wt%)")
ax.legend(loc="lower right", fontsize=8)
savefig(fig, "fig33_zno_mgo_time_curves.png")
plt.show()

# %% [markdown]
# The step-like shape of the XGBoost curves comes from the trees: yield can only change at time values where
# some paper has data. The dashed hybrid curve is smooth by construction but, as shown in section 2, it is
# the less reliable of the two for a new catalyst.

# %% [markdown]
# ### Sensitivity at 180 C and 2 h
# What could we change in our own experiment? The two cheapest knobs are the EG:PET mass ratio and the
# catalyst loading.

# %%
sens_eg = predict_band(pd.DataFrame({"temperature_C": 180, "time_min": 120,
                                     "eg_to_pet_mass_ratio": np.arange(2, 10.5, 1.0), "catalyst_wt_pct_of_pet": 4.0}))
sens_ld = predict_band(pd.DataFrame({"temperature_C": 180, "time_min": 120, "eg_to_pet_mass_ratio": 6.0,
                                     "catalyst_wt_pct_of_pet": np.arange(1, 10.5, 1.0)}))
sens = pd.concat([sens_eg.assign(varied="eg_to_pet_mass_ratio"), sens_ld.assign(varied="catalyst_wt_pct_of_pet")])
sens.to_csv(os.path.join(RES, "zno_mgo_sensitivity.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, d, xcol, xlabel, fixed in ((axes[0], sens_eg, "eg_to_pet_mass_ratio", "EG:PET mass ratio", "4 wt% catalyst"),
                                   (axes[1], sens_ld, "catalyst_wt_pct_of_pet", "catalyst loading (wt% of PET)", "EG:PET 6")):
    ax.axhspan(88, 93, color=AMBER, alpha=0.18, lw=0)
    ax.fill_between(d[xcol], d.low_10pct, d.high_90pct, color=GREEN, alpha=0.15, lw=0)
    ax.plot(d[xcol], d.pred_yield, color=GREEN, lw=2, marker="o", ms=5)
    ax.set_xlabel(xlabel)
    ax.set_title(f"180 C, 2 h, {fixed}")
axes[0].set_ylabel("predicted BHET yield (%)")
axes[0].set_ylim(0, 100)
axes[0].text(2.1, 90.5, "lab target (clear flakes)", fontsize=8, va="center", color="#6b4a12")
fig.suptitle("ZnO-MgO sensitivity (mean and 10-90 % band of 20 bootstrap models)", y=1.03, fontweight="bold")
savefig(fig, "fig34_zno_mgo_sensitivity.png")
plt.show()
sens[["varied", "eg_to_pet_mass_ratio", "catalyst_wt_pct_of_pet", "pred_yield", "low_10pct", "high_90pct"]]

# %%
g180 = grid[grid.temperature_C == 180].set_index("time_min")
best = grid.loc[grid.pred_yield.idxmax()]
print(f"180 C, 2 h: {g180.loc[120, 'pred_yield']:.0f} % (band {g180.loc[120, 'low_10pct']:.0f}-{g180.loc[120, 'high_90pct']:.0f} %)")
print(f"best grid point: {best.temperature_C:.0f} C, {best.time_min:.0f} min -> {best.pred_yield:.0f} % "
      f"(band {best.low_10pct:.0f}-{best.high_90pct:.0f} %)")
print(f"grid points whose 90th percentile reaches 88 %: {(grid.high_90pct >= 88).sum()} of {len(grid)}")
print(f"EG:PET 2 -> 10 at 180 C/2 h: {sens_eg.pred_yield.iloc[0]:.0f} -> {sens_eg.pred_yield.iloc[-1]:.0f} %")
print(f"loading 1 -> 10 wt% at 180 C/2 h: {sens_ld.pred_yield.iloc[0]:.0f} -> {sens_ld.pred_yield.iloc[-1]:.0f} %")

# %% [markdown]
# **Comparison with the lab target.** The lab manual expects 88-93 % BHET for clear flakes. The model's
# central estimate for our catalyst at 180 C and 2 h is clearly lower (printed above), and even at 197 C /
# 10 h the mean stays below 88 %; only a few grid points have a 90th percentile that reaches 88 %. Honest
# reasons for the gap:
# * The data contain no catalyst with both Zn and Mg and only a handful of mixed-oxide rows, mostly at other
#   conditions (range check above). The model therefore sees our catalyst as "a Zn-containing oxide"
#   and predicts something close to the literature average for such catalysts. The cooperative acid-base
#   (push-pull) effect described in the lab manual is not something it can learn from these features.
# * The unseen-catalyst MAE of XGBoost is about 21 percentage points, so a measured 88-93 % would not
#   contradict the model statistically; it would mean our catalyst is better than the average literature
#   catalyst with similar descriptors.
# * Literature yields mix isolated (recrystallised) BHET and HPLC yields with different work-ups; this is
#   what the lab offset in section 4 tries to absorb.
#
# The useful outputs are the trends: temperature close to the EG boiling point (197 C) and 2 h or more help
# most, a higher EG:PET ratio raises the predicted yield more than extra catalyst does, and the predicted
# yield hardly changes beyond about 4 h. Once BET/XRD values and 1-2 reference runs are available, the inputs
# and the offset can be updated and this section re-run.

# %% [markdown]
# ## 6. Model comparison summary

# %%
nn = pd.DataFrame(RESULTS)[["model", "split", "R2", "R2_sd", "MAE", "MAE_sd", "n_seeds", "rows_scored"]]
nn[["R2", "R2_sd"]] = nn[["R2", "R2_sd"]].round(3)
nn[["MAE", "MAE_sd"]] = nn[["MAE", "MAE_sd"]].round(2)
nn.to_csv(os.path.join(RES, "nn_results.csv"), index=False)
nn

# %%
print(f"total notebook runtime: {(time.time() - T0) / 60:.1f} min")

# %% [markdown]
# ### Conclusions
# * **Neural networks on 268 rows:** the plain Keras network overfits badly (validation error rises while
#   training error keeps falling). L2 + dropout + early stopping fix the learning curve and improve the
#   test score, but the network is still worse than XGBoost, and worse than predicting the mean for unseen
#   catalysts. With a few hundred rows and many missing descriptors, a tree ensemble is the better tool.
# * **Physics-informed hybrid:** forcing Arrhenius + first-order kinetics guarantees the right curve shape,
#   but it does not generalise to new catalysts here, and the learned Ea and rate constants are not
#   physically meaningful because the data are almost all end-point yields.
# * **What drives yield:** the reaction conditions (EG:PET ratio, time, loading, temperature) are the top
#   four SHAP inputs; catalyst descriptors (calcination T, presence of Zn, metal ionic radius, BET) come next.
# * **Lab effect:** a per-lab offset gives a small, consistent gain when the lab is known; 1-2 reference runs
#   in our own autoclave are the cheapest way to estimate it.
# * **ZnO-MgO:** the model predicts a yield below the lab manual's 88-93 % target at 180 C, with a wide band.
#   The prediction is a literature-average baseline that our own experiment will test.
