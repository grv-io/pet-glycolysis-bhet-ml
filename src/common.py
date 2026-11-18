"""Shared helpers for the notebooks: paths, data loading, model subset, CV splits, plot style."""
import os
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from clean import clean  # noqa: E402
from features import build  # noqa: E402

DATA = os.path.join(ROOT, "data", "processed", "pet_glycolysis_dataset.csv")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
MOD = os.path.join(ROOT, "models")
for _d in (FIG, RES, MOD):
    os.makedirs(_d, exist_ok=True)

# Catalyst families that are NOT solid metal-based catalysts (excluded from the main model).
NON_METAL_HET = ["ionic_liquid", "DES", "organocatalyst", "metal_salt_homogeneous", "none_blank"]
HIGH_YIELD = 80.0  # % BHET yield used as the classification threshold
SEED = 42

# condition columns (what the experimenter sets) vs catalyst descriptors
CONDITIONS = ["temperature_C", "log10_time_min", "eg_to_pet_mass_ratio", "catalyst_wt_pct_of_pet",
              "catalyst_mol_pct", "microwave", "cycle_number", "pet_particle_size_mm", "pet_colored_or_mixed"]


def load_raw():
    return pd.read_csv(DATA)


def load_clean(verbose=False):
    return clean(load_raw(), verbose=verbose)


def load_model_data(subset="metal_heterogeneous", verbose=False):
    """Return X, y, meta for the chosen subset (cleaned, yield + temperature present)."""
    X, y, meta = build(load_clean(verbose))
    if subset == "metal_heterogeneous":
        keep = (X.homogeneous != 1) & (X.n_metals > 0) & ~meta.catalyst_class.isin(NON_METAL_HET)
    elif subset == "all":
        keep = pd.Series(True, index=X.index)
    else:
        raise ValueError(subset)
    X, y, meta = X[keep], y[keep], meta[keep]
    # drop columns that are constant in this subset (e.g. classes that never occur)
    X = X.loc[:, X.nunique(dropna=True) > 1]
    return X.reset_index(drop=True), y.reset_index(drop=True), meta.reset_index(drop=True)


def paper_weights(meta):
    """1/sqrt(rows of the paper): stops one paper with many rows from dominating training."""
    return 1.0 / np.sqrt(meta.groupby("paper_id")["paper_id"].transform("count").to_numpy())


def splits(meta, kind):
    """kind = 'random' (shuffled 5-fold) or 'unseen_catalyst' (GroupKFold by catalyst identity)."""
    if kind == "random":
        return list(KFold(5, shuffle=True, random_state=SEED).split(meta))
    if kind == "unseen_catalyst":
        return list(GroupKFold(5).split(meta, groups=meta.catalyst_key))
    if kind == "unseen_paper":
        return list(GroupKFold(5).split(meta, groups=meta.paper_id))
    raise ValueError(kind)


def scaled(model):
    """Median imputation (+ missing-value indicators) and standard scaling in front of a model."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model)


# ------------------------------------------------------------------ plotting
GREEN, OLIVE, AMBER, SLATE, RUST = "#1f6b4f", "#7a8f3a", "#d08c2a", "#4a5868", "#b5543a"
PALETTE = [GREEN, AMBER, SLATE, RUST, OLIVE, "#6c4f8a", "#2f8fa3", "#9a9a9a"]


def style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e3e7e3", "grid.linewidth": 0.7,
        "axes.prop_cycle": mpl.cycler(color=PALETTE), "legend.frameon": False,
    })


def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    return path
