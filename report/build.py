"""Build the project report PDF.

Reads team.json and the result tables of the project, fills report.html, prints it
to PDF with headless Chrome and adds page numbers, running header and bookmarks.

Run with:  <project venv python> build.py
"""
import os

import pandas as pd

import reportkit as rk
from reportkit import esc, table

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RESULTS = os.path.join(PROJECT, "results")
OUT_PDF = os.path.join(HERE, "PET Glycolysis - Project Report.pdf")
SHORT_TITLE = "Machine-Learning Prediction of BHET Yield in Catalytic Glycolysis of Waste PET"


def read(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def f3(x):
    return f"{x:.3f}".replace("-", "&minus;")


def f1(x):
    return f"{x:.1f}".replace("-", "&minus;")


# ------------------------------------------------------------------ result tables
def csv_cleaning():
    d = read("cleaning_log.csv")
    rows = [[esc(r.rule[:1].upper() + r.rule[1:]), int(r.rows_dropped) if r.stage != "start" else "-", int(r.rows_remaining)]
            for _, r in d.iterrows()]
    return table(["Step", "Rows removed", "Rows left"], rows)


def csv_regression():
    d = read("regression_results.csv")
    models = list(dict.fromkeys(d.model))
    rows = []
    for m in models:
        r = d[(d.model == m) & (d.split == "random")].iloc[0]
        u = d[(d.model == m) & (d.split == "unseen_catalyst")].iloc[0]
        rows.append([esc(m), f3(r.R2), f1(r.MAE), f3(u.R2), f1(u.MAE)])
    return table(["Model", "R&sup2; (random split)", "MAE (random split)", "R&sup2; (unseen catalyst)",
                  "MAE (unseen catalyst)"], rows, cls="full", best=models.index("Random forest"))


def csv_classification():
    d = read("classification_results.csv")
    d = d[d.split == "unseen_catalyst"]
    models = list(dict.fromkeys(d.model))
    rows = [[esc(r.model), f3(r.accuracy), f3(r.precision), f3(r.recall), f3(r.f1), f3(r.roc_auc)]
            for _, r in d.iterrows()]
    return table(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], rows, cls="full",
                 best=models.index("SVM (RBF)"))


def csv_threshold():
    d = read("logistic_threshold.csv")
    d = d[d.threshold.isin([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])]
    rows = [[f"{r.threshold:.1f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}",
             f"{r.flagged_share * 100:.0f}"] for _, r in d.iterrows()]
    return table(["Threshold", "Precision", "Recall", "F1", "Runs flagged (%)"], rows, left_cols=())


def csv_nn():
    d = read("nn_results.csv")
    names = {"random": "Random split", "unseen_catalyst": "Unseen catalyst", "new catalyst, known lab": "New catalyst, known lab"}
    rows = []
    for _, r in d.iterrows():
        r2 = f3(r.R2) + (f" &plusmn; {r.R2_sd:.3f}" if pd.notna(r.R2_sd) else "")
        rows.append([esc(r.model), names.get(r.split, esc(r.split)), r2, f1(r.MAE)])
    return table(["Model", "Validation", "R&sup2;", "MAE"], rows, cls="full", left_cols=(0, 1))


def csv_shap():
    d = read("shap_importance.csv").iloc[:10]
    label = {"eg_to_pet_mass_ratio": "EG:PET mass ratio", "log10_time_min": "log<sub>10</sub> reaction time",
             "catalyst_wt_pct_of_pet": "Catalyst loading (wt % of PET)", "temperature_C": "Temperature",
             "calcination_temp_C": "Calcination temperature", "has_Zn": "Catalyst contains Zn",
             "m_radius_max": "Largest ionic radius of the metals", "bet_area_m2g": "BET surface area",
             "particle_size_nm": "Particle size", "cls_metal_oxide": "Class: metal oxide",
             "n_metals": "Number of metals", "m_mass_mean": "Mean atomic mass of the metals"}
    rows = [[i + 1, label.get(r.feature, esc(r.feature)), f"{r.mean_abs_shap:.2f}"]
            for i, r in d.reset_index(drop=True).iterrows()]
    return table(["Rank", "Input", "Mean |SHAP| (% points)"], rows, left_cols=(1,))


def csv_zno():
    d = read("zno_mgo_prediction.csv")
    times = sorted(d.time_min.unique())
    rows = []
    for T in sorted(d.temperature_C.unique()):
        row = [f"{T:.0f}"]
        for t in times:
            r = d[(d.temperature_C == T) & (d.time_min == t)].iloc[0]
            row.append(f"{r.pred_yield:.0f}")
        rows.append(row)
    heads = ["Temperature (&deg;C)"] + [f"{t:.0f} min" for t in times]
    return table(heads, rows, cls="full", left_cols=())


CSV = {"cleaning": csv_cleaning, "regression": csv_regression, "classification": csv_classification,
       "threshold": csv_threshold, "nn": csv_nn, "shap": csv_shap, "zno": csv_zno}



def contrib(team):
    rows = [[i + 1, esc(m["name"]), esc(m["roll"]), esc(m["part"])] for i, m in enumerate(team["members"])]
    return table(["S. No.", "Name", "Roll No.", "Work done"], rows, cls="full contrib")


if __name__ == "__main__":
    rk.run(HERE, OUT_PDF, SHORT_TITLE, CSV, contrib)
