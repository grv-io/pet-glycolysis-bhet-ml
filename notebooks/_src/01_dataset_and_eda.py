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
# # 01 - Dataset construction and exploratory analysis
#
# **Project:** predicting the BHET yield of PET glycolysis (PET + ethylene glycol -> bis(2-hydroxyethyl) terephthalate)
# from reaction conditions and catalyst descriptors, using a dataset compiled from the published literature.
#
# This notebook covers
# 1. how the dataset was built and how much of it was checked against the source papers,
# 2. the cleaning rules and the feature set,
# 3. exploratory plots of the cleaned data,
# 4. the modelling subset (metal-based heterogeneous catalysts) and the two cross-validation schemes used later.
#
# Figures are saved as `figures/fig01 ... fig08`, tables as `results/dataset_summary.csv` and `results/cleaning_log.csv`.

# %%
import sys, os
sys.path.insert(0, os.path.abspath('../src'))
from common import *
style()

import io, re, contextlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

pd.set_option("display.width", 140)
papers = pd.read_csv(os.path.join(ROOT, "data", "papers.csv"))
raw = load_raw()
print(f"papers listed: {len(papers)}   rows in dataset: {len(raw)}   columns: {raw.shape[1]}")

# %% [markdown]
# ## 1. How the dataset was built
#
# * **Literature search.** Papers on catalysed PET glycolysis were collected so that every major catalyst family is
#   represented: metal oxides and mixed oxides, spinel ferrites, layered double hydroxides, supported metals/oxides,
#   polyoxometalates, MOFs, zeolites and clays, biomass/waste-derived solids, homogeneous metal salts,
#   organocatalysts, ionic liquids and deep eutectic solvents. Three kinds of source were used: original
#   experimental papers, review articles that tabulate results from many papers (`review_table`), and one
#   openly published high-throughput dataset (`dataset`).
# * **Extraction.** Each paper was processed once with a fixed schema (catalyst identity and properties, PET and EG
#   amounts, loading, temperature, time, heating mode, conversion, BHET yield, yield type). For every row the
#   table or figure it came from is recorded (`source_location`), together with a short verbatim quote as evidence.
# * **Independent check.** Every value was then re-checked against the paper in a second, independent pass. The
#   outcome is stored per row in `verify_status`: `confirmed` (value matches), `corrected` (value fixed during the
#   check), `added` (row missed in the first pass and added during the check), `unverifiable` (the source text
#   available was not enough to confirm the value, e.g. abstract-only access).
# * **Traceability.** The DOI and paper id are kept on every row, so any point in any plot can be traced back.
#
# Not every paper could be read in full: `access` in `papers.csv` records whether the full text was available, only
# the abstract, or the paper could not be reached at all.

# %%
ACCESS_GROUP = {"full_text": "full text", "full_text_pdf": "full text", "local_file": "full text",
                "abstract_only": "abstract only", "failed": "not reachable"}
papers["access_group"] = papers["access"].map(ACCESS_GROUP)

acc = papers["access_group"].value_counts().reindex(["full text", "abstract only", "not reachable"])
src_papers = papers["source_type"].value_counts()
rows_src = raw["source_type"].value_counts()
vstat = raw["verify_status"].value_counts()
n_with_rows = int((papers["rows_in_dataset"] > 0).sum())

print("Papers by access:\n", acc.to_string(), "\n")
print("Papers by access (detailed):\n", papers["access"].value_counts().to_string(), "\n")
print("Papers by source type:\n", src_papers.to_string(), "\n")
print(f"Papers that contributed at least one row: {n_with_rows} of {len(papers)}")
print("Rows by source type:\n", rows_src.to_string(), "\n")
print("Rows by verify_status:\n", vstat.to_string())
print(f"\nrows confirmed or corrected: {vstat.get('confirmed', 0) + vstat.get('corrected', 0)} "
      f"({(vstat.get('confirmed', 0) + vstat.get('corrected', 0)) / len(raw):.1%})")

# %%
summary = []
summary += [("totals", "papers listed", len(papers)), ("totals", "papers contributing rows", n_with_rows),
            ("totals", "rows", len(raw)), ("totals", "rows with DOI", int(raw["doi"].notna().sum()))]
summary += [("papers_by_access", k, int(v)) for k, v in acc.items()]
summary += [("papers_by_access_detailed", k, int(v)) for k, v in papers["access"].value_counts().items()]
summary += [("papers_by_source_type", k, int(v)) for k, v in src_papers.items()]
summary += [("rows_by_source_type", k, int(v)) for k, v in rows_src.items()]
summary += [("rows_by_verify_status", k, int(v)) for k, v in vstat.items()]
summary += [("rows_by_catalyst_class", k, int(v)) for k, v in raw["catalyst_class"].value_counts().items()]
dataset_summary = pd.DataFrame(summary, columns=["section", "item", "count"])
dataset_summary.to_csv(os.path.join(RES, "dataset_summary.csv"), index=False)
dataset_summary.head(12)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
panels = [(acc, "Papers by access to the source", "papers", [GREEN, AMBER, RUST]),
          (rows_src, "Rows by source type", "rows", [GREEN, SLATE, AMBER]),
          (vstat, "Rows by verification outcome", "rows", [GREEN, AMBER, SLATE, RUST])]
for ax, (s, title, unit, cols) in zip(axes, panels):
    bars = ax.bar(s.index.astype(str), s.values, color=cols[:len(s)], width=0.65)
    ax.bar_label(bars, padding=2, fontsize=9)
    ax.set_title(title)
    ax.set_ylabel(f"number of {unit}")
    ax.set_ylim(0, s.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", rotation=15)
fig.suptitle(f"Dataset provenance: {len(papers)} sources screened, {n_with_rows} contributed rows, {len(raw)} rows in total",
             y=1.03, fontsize=11)
fig.tight_layout()
savefig(fig, "fig01_sources_and_rows.png")
plt.show()

# %% [markdown]
# The single `dataset` source (an open high-throughput screening dataset) is large compared with any paper, and
# review tables add many rows taken second-hand from older work. Both are kept but flagged with source-type
# indicators (`src_review`, `src_dataset`) so a model can absorb a systematic offset between them. In the
# metal-catalyst modelling subset only `src_review` varies, because the high-throughput dataset screened
# almost only organocatalysts. About 92 % of rows were either confirmed or corrected in the second check.

# %% [markdown]
# ## 2. Cleaning
#
# The cleaning rules live in `src/clean.py` and are applied in this order:
# 1. drop rows where the catalyst is not specified,
# 2. drop rows with no reaction time (time is one of the two strongest kinetic variables),
# 3. drop recycle runs (`cycle_number > 1`): they describe catalyst deactivation, not intrinsic activity,
# 4. drop exact duplicates (same paper, catalyst, conditions and yield; these appear when a value is quoted in
#    two tables of the same paper or in a paper and a review).
#
# The feature builder then keeps only rows that report a BHET yield and a temperature, since these are the
# target and the most important input.

# %%
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    cleaned = clean(load_raw(), verbose=True)
printed = buf.getvalue()
print(printed)

log = []
for line in printed.splitlines():
    m = re.match(r"\s*dropped\s+(\d+)\s+(.+)", line)
    if m:
        log.append(("clean.py", m.group(2).strip(), int(m.group(1))))

# rows removed by the feature builder (src/features.py build): target / temperature missing, yield outside 0-100 %
step = cleaned[cleaned["bhet_yield_pct"].notna() & cleaned["temperature_C"].notna()]
log.append(("features.py", "BHET yield or temperature missing", len(cleaned) - len(step)))
step2 = step[(step["bhet_yield_pct"] >= 0) & (step["bhet_yield_pct"] <= 100.5)]
log.append(("features.py", "BHET yield outside 0-100.5 %", len(step) - len(step2)))

X_all, y_all, meta_all = build(cleaned)
assert len(X_all) == len(step2)

cleaning_log = pd.DataFrame(log, columns=["stage", "rule", "rows_dropped"])
remaining, n = [], len(raw)
for k in cleaning_log["rows_dropped"]:
    n -= k
    remaining.append(n)
cleaning_log["rows_remaining"] = remaining
cleaning_log.loc[len(cleaning_log)] = ["start", "raw dataset", 0, len(raw)]
cleaning_log = cleaning_log.iloc[[-1] + list(range(len(cleaning_log) - 1))].reset_index(drop=True)
cleaning_log.to_csv(os.path.join(RES, "cleaning_log.csv"), index=False)
print(f"usable rows (cleaned, yield + temperature present): {len(X_all)} from {meta_all.paper_id.nunique()} papers")
cleaning_log

# %% [markdown]
# ### Features
#
# Each row is turned into a numeric vector with two kinds of input.
#
# **Reaction conditions** (set by the experimenter): temperature, log10 of reaction time (yield-time curves are
# roughly logarithmic, and times range from minutes to hours), EG:PET mass ratio, catalyst loading as wt % of PET
# and, where reported, as mol % of PET repeat units, microwave heating flag, PET particle size, and a flag for
# coloured, mixed or fibre PET.
#
# **Catalyst descriptors** (what the catalyst is): the active metals are read from the record and each metal is
# described with tabulated element properties from `pymatgen` - Pauling electronegativity, average ionic radius,
# periodic row and group, highest common oxidation state and atomic mass. For mixed catalysts (e.g. ZnO-MgO,
# Zn-Co LDH) the mean, max and min over the metals are used, plus the number of metals and flags for alkali,
# alkaline-earth, transition metal and Zn. The idea is that Lewis acidity of the metal centre (which activates the
# ester carbonyl) and basicity of the surface (which activates the EG hydroxyl) are linked to electronegativity,
# ionic radius and charge, so a catalyst the model has never seen still gets a meaningful vector.
# On top of these: a one-hot catalyst class, support present / absent, and the measured textural and surface
# properties when the paper reports them - BET area, particle size, calcination temperature, acid and base site
# density.

# %%
print("number of model inputs (all usable rows):", X_all.shape[1])
print("conditions:", [c for c in CONDITIONS if c in X_all])
print("element descriptors:", [c for c in X_all if c.startswith("m_")][:6], "... (", sum(c.startswith("m_") for c in X_all), "columns )")
print("class one-hot:", sum(c.startswith("cls_") for c in X_all), "columns")

# %% [markdown]
# ## 3. Exploratory analysis of the cleaned data
#
# All plots below use the usable rows (cleaned, with yield and temperature). Rows that belong to the main
# modelling subset (metal-based heterogeneous catalysts, defined in Section 4) are marked separately.

# %%
# same rule as load_model_data(), applied here so the subset can be highlighted inside the full set
in_model = ((X_all.homogeneous != 1) & (X_all.n_metals > 0) & ~meta_all.catalyst_class.isin(NON_METAL_HET)).to_numpy()
eda = pd.DataFrame({
    "yield": y_all.to_numpy(),
    "T": X_all["temperature_C"].to_numpy(),
    "logt": X_all["log10_time_min"].to_numpy(),
    "eg": X_all["eg_to_pet_mass_ratio"].to_numpy(),
    "wt": X_all["catalyst_wt_pct_of_pet"].to_numpy(),
    "cls": meta_all["catalyst_class"].to_numpy(),
    "paper": meta_all["paper_id"].to_numpy(),
    "model": in_model,
})
print("usable rows:", len(eda), "  of which in modelling subset:", int(eda.model.sum()))

# %%
cls_all = eda["cls"].value_counts()
cls_mod = eda.loc[eda.model, "cls"].value_counts().reindex(cls_all.index).fillna(0).astype(int)

fig, ax = plt.subplots(figsize=(8.5, 5))
yy = np.arange(len(cls_all))[::-1]
ax.barh(yy, cls_all.values, color="#cfd6cf", label="all usable rows")
ax.barh(yy, cls_mod.values, color=GREEN, label="in modelling subset")
for yi, a, mm in zip(yy, cls_all.values, cls_mod.values):
    ax.text(a + 3, yi, f"{a}" + (f"  ({mm})" if mm else ""), va="center", fontsize=8.5)
ax.set_yticks(yy, cls_all.index)
ax.set_xlabel("rows")
ax.set_title("Catalyst classes in the usable rows (bracket: rows in modelling subset)")
ax.set_xlim(0, cls_all.max() * 1.18)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
fig.tight_layout()
savefig(fig, "fig02_catalyst_classes.png")
plt.show()

# %% [markdown]
# Organocatalysts dominate the row count because the high-throughput dataset (P023) screened almost only organic
# catalysts.
# The metal-based solid catalysts are spread over several classes (supported metals/oxides, simple oxides, LDHs,
# ferrites, biomass-derived solids that carry Ca/K/Mg, polyoxometalates); together they form the modelling subset.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.5, 1]})
bins = np.arange(0, 105, 5)
ax = axes[0]
ax.hist(eda["yield"], bins=bins, color="#cfd6cf", edgecolor="white", label=f"all usable rows (n={len(eda)})")
ax.hist(eda.loc[eda.model, "yield"], bins=bins, color=GREEN, edgecolor="white",
        label=f"modelling subset (n={int(eda.model.sum())})")
ax.axvline(HIGH_YIELD, color=RUST, ls="--", lw=1.2)
ax.text(HIGH_YIELD + 1, ax.get_ylim()[1] * 0.92, f"{HIGH_YIELD:.0f} % threshold", color=RUST, fontsize=9)
ax.set_xlabel("BHET yield (%)")
ax.set_ylabel("rows")
ax.set_title("Distribution of reported BHET yield")
ax.legend(loc="upper center")

ax = axes[1]
groups = [("all usable", eda["yield"]), ("modelling subset", eda.loc[eda.model, "yield"])]
shares = [(g >= HIGH_YIELD).mean() * 100 for _, g in groups]
zeros = [(g < 5).mean() * 100 for _, g in groups]
xx = np.arange(2)
b1 = ax.bar(xx - 0.18, shares, 0.36, color=GREEN, label=f"yield >= {HIGH_YIELD:.0f} %")
b2 = ax.bar(xx + 0.18, zeros, 0.36, color=AMBER, label="yield < 5 %")
ax.bar_label(b1, fmt="%.1f", fontsize=9, padding=2)
ax.bar_label(b2, fmt="%.1f", fontsize=9, padding=2)
ax.set_xticks(xx, [g for g, _ in groups])
ax.set_ylabel("share of rows (%)")
ax.set_ylim(0, max(shares + zeros) * 1.25)
ax.set_title("High-yield and near-zero shares")
ax.legend()
ax.grid(axis="x", visible=False)
fig.tight_layout()
savefig(fig, "fig03_yield_distribution.png")
plt.show()

for g, s in groups:
    print(f"{g:18s} n={len(s):4d}  mean={s.mean():5.1f}  median={s.median():5.1f}  "
          f">= {HIGH_YIELD:.0f} %: {(s >= HIGH_YIELD).mean():.1%}   < 5 %: {(s < 5).mean():.1%}")

# %% [markdown]
# The yield spans the whole 0-100 % range. In all usable rows there is a broad spread of low and intermediate
# yields (screening runs at short time, low temperature or with weak catalysts, including many organocatalyst
# screening points) and a clear peak at 75-85 %. That peak is consistent with glycolysis equilibrium: BHET is in
# equilibrium with its dimer and oligomers, so most well-run reactions level off in the 80s; values above 95 %
# are rare and usually come from optimised systems or yields that include oligomers. The metal-catalyst subset is
# shifted to higher yields (median 71.7 % against 57.2 %, and 33.6 % of rows at or above 80 %), because papers on
# solid catalysts tend to report optimised conditions. Because a third of the subset sits above 80 % and the rest
# is spread out, the project treats the problem both as regression and as classification (yield >= 80 % or not).

# %%
MAJOR = ["organocatalyst", "supported_metal_or_oxide", "ionic_liquid", "metal_salt_homogeneous", "LDH_hydrotalcite", "metal_oxide"]
cmap = dict(zip(MAJOR, [SLATE, GREEN, "#6c4f8a", AMBER, OLIVE, RUST]))
eda["colour"] = eda["cls"].map(cmap).fillna("#b9b9b9")

panels = [("T", "temperature (°C)"), ("logt", "log10 reaction time (min)"),
          ("eg", "EG : PET mass ratio"), ("wt", "catalyst loading (wt % of PET)")]
fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
for ax, (col, lab) in zip(axes.ravel(), panels):
    sub = eda[eda[col].notna()]
    ax.scatter(sub[col], sub["yield"], c=sub["colour"], s=16, alpha=0.55, lw=0)
    mm = sub[sub.model]
    ax.scatter(mm[col], mm["yield"], facecolors="none", edgecolors="black", s=26, lw=0.6)
    ax.set_xlabel(lab)
    ax.set_ylabel("BHET yield (%)")
    ax.set_title(f"Yield vs {lab.split(' (')[0]}  (n={len(sub)}, subset={len(mm)})")
    if col in ("eg", "wt"):
        ax.set_xscale("log")
handles = [Line2D([], [], marker="o", ls="", color=cmap[c], label=c) for c in MAJOR]
handles += [Line2D([], [], marker="o", ls="", color="#b9b9b9", label="other classes"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="black", label="modelling subset")]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=9)
fig.tight_layout()
savefig(fig, "fig04_yield_vs_conditions.png")
plt.show()

# %% [markdown]
# Chemistry reading of the four panels:
# * **Temperature.** About 85 % of usable rows were run between 180 and 200 °C, i.e. at or just below the
#   boiling point of EG (197 °C), where PET swells and dissolves in EG and the reaction becomes fast. Only
#   11 usable rows are below 160 °C, and most of them give low yield. The few high yields at 30-140 °C come from systems with a co-solvent
#   (e.g. a Zn-acetate/organic-base system and a choline-Zn eutectic in acetonitrile), which change the
#   mechanism; they are not metal-oxide catalysts. The 18 rows above 200 °C need a closed or pressurised reactor.
# * **Time.** There is no clean single trend: at any time the yield varies from 0 to 100 %, because time,
#   temperature and catalyst act together (a fast catalyst reaches equilibrium in 20 min, a weak one not in 8 h).
# * **EG:PET ratio.** About half of the rows with a reported ratio lie between 3 and 6 (mass basis). Excess EG pushes the equilibrium towards
#   BHET, but within this range the spread at a fixed ratio is set by the catalyst and temperature.
# * **Catalyst loading.** Many papers use 1 or 5 wt %, and at the same loading catalysts differ by tens of
#   percent in yield. This vertical spread is the information the catalyst descriptors have to capture.
#
# Conditions alone therefore do not explain yield; the catalyst identity matters, which supports the use of
# catalyst descriptors.

# %%
inputs = {
    "temperature_C": "temperature", "time_min": "reaction time", "eg_to_pet_mass_ratio": "EG:PET ratio",
    "catalyst_wt_pct_of_pet": "loading, wt %", "catalyst_loading_raw": "loading, any unit",
    "heating_mode": "heating mode", "pet_source": "PET source", "pet_particle_size_mm": "PET particle size",
    "homogeneous": "homogeneous flag", "active_metals": "active metals listed", "support": "support",
    "metal_loading_wt_pct": "metal loading on support", "calcination_temp_C": "calcination temperature",
    "bet_area_m2g": "BET area", "pore_size_nm": "pore size", "particle_size_nm": "catalyst particle size",
    "acid_sites_mmolg": "acid site density", "base_sites_mmolg": "base site density",
}
usable_raw = cleaned.loc[X_all.index]
model_raw = usable_raw[in_model]
miss = pd.DataFrame({"all usable rows": usable_raw[list(inputs)].isna().mean(),
                     "modelling subset": model_raw[list(inputs)].isna().mean()})
miss.index = [inputs[c] for c in miss.index]
miss = miss.sort_values("all usable rows")

fig, ax = plt.subplots(figsize=(8.5, 6))
yy = np.arange(len(miss))
ax.barh(yy + 0.2, miss["all usable rows"] * 100, 0.4, color="#b9c2b9", label=f"all usable rows (n={len(usable_raw)})")
ax.barh(yy - 0.2, miss["modelling subset"] * 100, 0.4, color=GREEN, label=f"modelling subset (n={len(model_raw)})")
ax.set_yticks(yy, miss.index)
ax.set_xlabel("missing (%)")
ax.set_xlim(0, 105)
ax.axvline(50, color="#999999", lw=0.8, ls=":")
ax.set_title("Fraction of rows with each input missing")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
fig.tight_layout()
savefig(fig, "fig05_missing_values.png")
plt.show()
(miss * 100).round(1)

# %% [markdown]
# Conditions (temperature, time, EG ratio) are almost always reported, but the measured catalyst properties are
# mostly missing: BET area, particle size and calcination temperature are reported for only part of the solid
# catalysts, and acid/base site densities (from NH3-/CO2-TPD) almost never. These are exactly the properties a
# catalysis chemist would expect to control activity, but with this coverage they cannot carry a model. This is
# why the catalyst is described mainly through element descriptors (always available once the metals are known),
# and why the models use median imputation plus missing-value indicators rather than dropping rows.

# %%
corr_cols = {"temperature_C": "temperature", "log10_time_min": "log10 time", "eg_to_pet_mass_ratio": "EG:PET",
             "catalyst_wt_pct_of_pet": "loading wt %", "catalyst_mol_pct": "loading mol %",
             "pet_particle_size_mm": "PET size", "bet_area_m2g": "BET area", "calcination_temp_C": "calcination T"}
cdf = X_all[list(corr_cols)].rename(columns=corr_cols)
cdf["BHET yield"] = y_all.to_numpy()
corr = cdf.corr(method="spearman", min_periods=20)
npair = cdf.notna().astype(int).T @ cdf.notna().astype(int)

fig, ax = plt.subplots(figsize=(8, 6.6))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.values[i, j]
        ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if (not np.isnan(v) and abs(v) > 0.6) else "black")
ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
ax.set_yticks(range(len(corr)), corr.index)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rank correlation")
ax.set_title("Rank correlation of conditions, catalyst properties and yield\n(pairwise complete rows, all usable data)")
fig.tight_layout()
savefig(fig, "fig06_correlation_heatmap.png")
plt.show()
print("Spearman correlation with BHET yield (pairs available):")
print(pd.DataFrame({"rho": corr["BHET yield"].drop("BHET yield").round(3),
                    "n_pairs": npair["BHET yield"].drop("BHET yield")}).to_string())

# %% [markdown]
# Temperature and time are the variables most clearly linked to yield, which matches the kinetics: glycolysis
# has a high activation energy and is slow below the EG boiling point (rho = 0.29 for temperature, n = 606);
# every other single variable has |rho| below 0.2 with yield. Among the four main conditions the correlations
# are weak to moderate (largest 0.32 between time and EG:PET), so collinearity is not a problem. The larger
# values involving PET size, BET area, calcination temperature and mol % loading are computed on only about
# 90-140 overlapping rows, often from a few papers, and mostly reflect how individual studies were designed.
# Rank correlation was used because yield is bounded and several inputs span orders of magnitude. The weak
# single-variable links already say that yield depends on combinations of conditions and catalyst, so a
# non-linear model is needed.

# %%
per_paper = raw.groupby("paper_id").size().sort_values(ascending=False)
per_paper_use = eda.groupby("paper").size().sort_values(ascending=False)
per_paper_mod = eda[eda.model].groupby("paper").size().sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
xx = np.arange(len(per_paper_use))
ax.bar(xx, per_paper_use.values, color=[GREEN if p in per_paper_mod.index else "#b9c2b9" for p in per_paper_use.index])
ax.set_xticks(xx, per_paper_use.index, rotation=90, fontsize=6.5)
ax.set_ylabel("usable rows")
ax.set_title("Usable rows contributed by each paper (green: paper has rows in modelling subset)")
ax.grid(axis="x", visible=False)
ax2 = ax.twinx()
ax2.plot(xx, per_paper_use.cumsum().values / per_paper_use.sum() * 100, color=RUST, lw=1.5)
ax2.set_ylabel("cumulative share (%)", color=RUST)
ax2.set_ylim(0, 105)
ax2.grid(False)
ax2.spines["right"].set_visible(True)

ax = axes[1]
xx = np.arange(len(per_paper_mod))
ax.bar(xx, per_paper_mod.values, color=GREEN)
ax.set_xticks(xx, per_paper_mod.index, rotation=90, fontsize=6.5)
ax.set_ylabel("rows")
ax.set_title("Modelling subset")
ax.grid(axis="x", visible=False)
fig.tight_layout()
savefig(fig, "fig07_rows_per_paper.png")
plt.show()

def top_share(s, k):
    return s.iloc[:k].sum() / s.sum()

for name, s in [("raw dataset", per_paper), ("usable rows", per_paper_use), ("modelling subset", per_paper_mod)]:
    print(f"{name:17s}: {s.sum():4d} rows from {len(s):2d} papers; largest paper {s.index[0]} = {s.iloc[0]} rows "
          f"({top_share(s, 1):.1%}); top 3 = {top_share(s, 3):.1%}; top 5 = {top_share(s, 5):.1%}; median rows/paper = {s.median():.0f}")

# %% [markdown]
# A handful of papers supply most of the rows (the high-throughput dataset alone is a large share of the full set),
# while many papers contribute one to five rows. Two consequences for modelling:
# * **Paper weights.** Without correction, the fit would mostly learn the protocol of the two or three largest
#   papers. `paper_weights()` gives each row a weight of 1/sqrt(rows from its paper), a compromise between
#   counting rows and counting papers.
# * **Grouped validation.** Rows from the same paper share a lab, a PET grade and an analysis method. If such rows
#   sit on both sides of a train/test split, the test score is optimistic. This leads to the grouped CV below.

# %% [markdown]
# ## 4. Modelling subset and validation schemes
#
# The main models are trained on **metal-based heterogeneous catalysts**: not homogeneous, at least one metal in
# the catalyst, and not an ionic liquid, deep eutectic solvent, organocatalyst, dissolved metal salt or blank.
# This is the family that the student's own catalyst (ZnO-MgO mixed oxide) belongs to, and it is the family where
# element descriptors make chemical sense. Organic and ionic-liquid catalysts work by a different mechanism and
# would need different descriptors.

# %%
X, y, meta = load_model_data()
n_rows, n_papers, n_cat = len(X), meta.paper_id.nunique(), meta.catalyst_key.nunique()
hi = (y >= HIGH_YIELD).mean()
print(f"modelling subset: {n_rows} rows, {n_papers} papers, {n_cat} distinct catalysts, {X.shape[1]} input columns")
print(f"share with yield >= {HIGH_YIELD:.0f} %: {hi:.1%} ({int((y >= HIGH_YIELD).sum())} rows)")
print(f"yield mean {y.mean():.1f} %, median {y.median():.1f} %")
print("\nrows per class in the subset:\n", meta.catalyst_class.value_counts().to_string())
assert n_rows == int(in_model.sum())

# %% [markdown]
# ### Two cross-validation schemes (`splits()`)
#
# * **Random 5-fold.** Rows are shuffled into five folds. The same catalyst (often the same paper, at a slightly
#   different time or temperature) appears in both training and test folds, so the model is tested on
#   interpolation along conditions it has largely seen. This is the number most papers in the ML-for-catalysis
#   literature report.
# * **Unseen catalyst (GroupKFold by catalyst).** All rows of one catalyst are kept in the same fold. The model must
#   predict a catalyst it has never seen from its descriptors alone. This is the honest test of the actual use
#   case - screening a new catalyst such as ZnO-MgO before making it - and it is the score used to compare models.
#
# The figure below shows how many rows each catalyst has, and how much of each test fold contains a catalyst that
# is also present in training.

# %%
rows_per_cat = meta.catalyst_key.value_counts()
leak = []
for kind in ["random", "unseen_catalyst"]:
    for f, (tr, te) in enumerate(splits(meta, kind), 1):
        seen_cat = meta.catalyst_key.iloc[te].isin(set(meta.catalyst_key.iloc[tr])).mean()
        seen_pap = meta.paper_id.iloc[te].isin(set(meta.paper_id.iloc[tr])).mean()
        leak.append((kind, f, len(tr), len(te), seen_cat, seen_pap))
leak = pd.DataFrame(leak, columns=["scheme", "fold", "n_train", "n_test", "test_rows_catalyst_in_train", "test_rows_paper_in_train"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
counts = rows_per_cat.value_counts().sort_index()
ax.bar(counts.index.astype(str), counts.values, color=GREEN)
ax.set_xlabel("rows per catalyst")
ax.set_ylabel("number of catalysts")
ax.set_title(f"{n_cat} catalysts in the subset: most have very few rows")
ax.grid(axis="x", visible=False)
if len(counts) > 20:
    ax.tick_params(axis="x", rotation=90, labelsize=7)

ax = axes[1]
w = 0.38
for i, (kind, col, lab) in enumerate([("random", AMBER, "random 5-fold"), ("unseen_catalyst", GREEN, "GroupKFold by catalyst")]):
    s = leak[leak.scheme == kind]
    bars = ax.bar(s.fold + (i - 0.5) * w, s.test_rows_catalyst_in_train * 100, w, color=col, label=lab)
    ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
ax.set_xlabel("fold")
ax.set_ylabel("test rows whose catalyst is in training (%)")
ax.set_ylim(0, 125)
ax.set_title("Catalyst overlap between training and test folds")
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="x", visible=False)
fig.tight_layout()
savefig(fig, "fig08_subset_and_cv_schemes.png")
plt.show()

print(f"catalysts with a single row: {(rows_per_cat == 1).sum()} of {n_cat}; largest catalyst group: "
      f"{rows_per_cat.index[0]} with {rows_per_cat.iloc[0]} rows")
leak.groupby("scheme")[["n_test", "test_rows_catalyst_in_train", "test_rows_paper_in_train"]].mean().round(3)

# %% [markdown]
# Under random 5-fold most test rows have their catalyst already in training, so a model can score well just by
# recognising the catalyst. Under GroupKFold by catalyst this overlap is zero by construction, while many test rows
# still share a paper with training rows (other catalysts from the same study), which is realistic: a new catalyst
# is usually tested under a known protocol. The gap between the two scores, reported in the modelling notebooks,
# measures how much of the apparent accuracy is memorisation of catalysts.
#
# ### Summary
# The numbers printed above (rows, papers, catalysts, high-yield share) are the ones carried into the report.
# The next notebooks fit baselines and tree models on this subset with paper weights and both CV schemes.
