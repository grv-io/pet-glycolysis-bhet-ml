"""Build the project report PDF.

Reads team.json (names, roll numbers, parts of the work) and the result tables
of the project, fills report.html, prints it to PDF with headless Chrome and
then adds page numbers, bookmarks and metadata with PyMuPDF.

Run with:  <project venv python> build.py
"""
import html
import json
import os
import re
import subprocess

import pandas as pd
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RESULTS = os.path.join(PROJECT, "results")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT_PDF = os.path.join(HERE, "PET Glycolysis - Project Report.pdf")
BUILT_HTML = os.path.join(HERE, "_built.html")
RAW_PDF = os.path.join(HERE, "_raw.pdf")


def esc(s):
    return html.escape(str(s))


def read(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def table(headers, rows, cls="", best=None, left_cols=(0,)):
    out = [f'<table class="{cls}">', "<tr>"]
    for i, h in enumerate(headers):
        out.append(f'<th class="{"l" if i in left_cols else ""}">{h}</th>')
    out.append("</tr>")
    for r_i, r in enumerate(rows):
        rc = ' class="best"' if best is not None and r_i in (best if isinstance(best, (list, tuple, set)) else [best]) else ""
        out.append(f"<tr{rc}>")
        for i, c in enumerate(r):
            out.append(f'<td class="{"l" if i in left_cols else ""}">{c}</td>')
        out.append("</tr>")
    out.append("</table>")
    return "\n".join(out)


def f3(x):
    return f"{x:.3f}".replace("-", "&minus;")


def f1(x):
    return f"{x:.1f}".replace("-", "&minus;")


# ------------------------------------------------------------------ result tables
def csv_cleaning():
    d = read("cleaning_log.csv")
    rows = [[esc(r.rule), int(r.rows_dropped) if r.stage != "start" else "-", int(r.rows_remaining)] for _, r in d.iterrows()]
    return table(["Step", "Rows removed", "Rows left"], rows)


def csv_regression():
    d = read("regression_results.csv")
    models = list(dict.fromkeys(d.model))
    rows = []
    for m in models:
        r = d[(d.model == m) & (d.split == "random")].iloc[0]
        u = d[(d.model == m) & (d.split == "unseen_catalyst")].iloc[0]
        rows.append([esc(m), f3(r.R2), f1(r.RMSE), f1(r.MAE), f3(u.R2), f1(u.RMSE), f1(u.MAE)])
    best = models.index("Random forest")
    head = ('<tr><th class="l" rowspan="2">Model</th><th colspan="3">Random 5-fold split</th>'
            '<th colspan="3">Unseen-catalyst split (GroupKFold)</th></tr>'
            "<tr><th>R&sup2;</th><th>RMSE</th><th>MAE</th><th>R&sup2;</th><th>RMSE</th><th>MAE</th></tr>")
    body = "".join(("<tr class=\"best\">" if i == best else "<tr>") + "".join(
        f'<td class="{"l" if j == 0 else ""}">{c}</td>' for j, c in enumerate(r)) + "</tr>" for i, r in enumerate(rows))
    return f'<table class="full">{head}{body}</table>'


def csv_classification():
    d = read("classification_results.csv")
    models = list(dict.fromkeys(d.model))
    rows = []
    for m in models:
        u = d[(d.model == m) & (d.split == "unseen_catalyst")].iloc[0]
        r = d[(d.model == m) & (d.split == "random")].iloc[0]
        rows.append([esc(m), f3(u.accuracy), f3(u.balanced_accuracy), f3(u.precision), f3(u.recall), f3(u.f1),
                     f"{f3(u.roc_auc)} <span class='small'>(&plusmn;{u.auc_fold_std:.2f})</span>", f3(r.f1), f3(r.roc_auc)])
    best = models.index("SVM (RBF)")
    head = ('<tr><th class="l" rowspan="2">Model</th><th colspan="6">Unseen-catalyst split</th><th colspan="2">Random split</th></tr>'
            "<tr><th>Accuracy</th><th>Bal. acc.</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC (fold SD)</th>"
            "<th>F1</th><th>ROC-AUC</th></tr>")
    body = "".join(("<tr class=\"best\">" if i == best else "<tr>") + "".join(
        f'<td class="{"l" if j == 0 else ""}">{c}</td>' for j, c in enumerate(r)) + "</tr>" for i, r in enumerate(rows))
    return f'<table class="full">{head}{body}</table>'


def csv_threshold():
    d = read("logistic_threshold.csv")
    d = d[d.threshold.isin([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])]
    rows = [[f"{r.threshold:.1f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}",
             f"{int(r.n_flagged)} ({r.flagged_share * 100:.0f} %)", int(r.true_high_in_flagged)] for _, r in d.iterrows()]
    return table(["Threshold", "Precision", "Recall", "F1", "Runs flagged", "True high-yield among flagged"], rows, left_cols=())


def csv_nn():
    d = read("nn_results.csv")
    names = {"random": "random", "unseen_catalyst": "unseen catalyst", "new catalyst, known lab": "new catalyst, known lab"}
    rows = []
    for _, r in d.iterrows():
        r2 = f3(r.R2) + (f" &plusmn; {r.R2_sd:.3f}" if pd.notna(r.R2_sd) else "")
        mae = f1(r.MAE) + (f" &plusmn; {r.MAE_sd:.1f}" if pd.notna(r.MAE_sd) else "")
        rows.append([esc(r.model), names.get(r.split, esc(r.split)), r2, mae, int(r.rows_scored)])
    return table(["Model", "Validation", "R&sup2;", "MAE (% points)", "Runs scored"], rows, cls="full", left_cols=(0, 1))


def csv_shap():
    d = read("shap_importance.csv").iloc[:10]
    label = {"eg_to_pet_mass_ratio": "EG:PET mass ratio", "log10_time_min": "log<sub>10</sub> reaction time",
             "catalyst_wt_pct_of_pet": "catalyst loading (wt % of PET)", "temperature_C": "temperature",
             "calcination_temp_C": "calcination temperature", "has_Zn": "catalyst contains Zn",
             "m_radius_max": "largest ionic radius of the metals", "bet_area_m2g": "BET surface area",
             "particle_size_nm": "particle size", "cls_metal_oxide": "class: metal oxide",
             "n_metals": "number of metals", "m_mass_mean": "mean atomic mass of the metals"}
    rows = [[i + 1, label.get(r.feature, esc(r.feature)), f"{r.mean_abs_shap:.2f}", f"{r.missing_pct:.0f}"]
            for i, r in d.reset_index(drop=True).iterrows()]
    return table(["Rank", "Input", "Mean |SHAP| (% points)", "Missing (%)"], rows, left_cols=(1,))


def csv_zno():
    d = read("zno_mgo_prediction.csv")
    times = sorted(d.time_min.unique())
    rows = []
    for T in sorted(d.temperature_C.unique()):
        row = [f"{T:.0f}"]
        for t in times:
            r = d[(d.temperature_C == T) & (d.time_min == t)].iloc[0]
            row.append(f"<b>{r.pred_yield:.0f}</b> <span class='small'>({r.low_10pct:.0f}-{r.high_90pct:.0f})</span>")
        rows.append(row)
    heads = ["T (&deg;C)"] + [f"{t:.0f} min" for t in times]
    return table(heads, rows, cls="full", left_cols=())


CSV = {"cleaning": csv_cleaning, "regression": csv_regression, "classification": csv_classification,
       "threshold": csv_threshold, "nn": csv_nn, "shap": csv_shap, "zno": csv_zno}


# ------------------------------------------------------------------ html processing
def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\xa0", " ")


def number_items(src):
    figs, tabs = [], []
    for m in re.finditer(r'<figure id="f-([\w-]+)"[^>]*>(.*?)</figure>', src, flags=re.S):
        cap = re.search(r"<figcaption>(.*?)</figcaption>", m.group(2), flags=re.S).group(1)
        figs.append((m.group(1), cap))
    for m in re.finditer(r'<div class="tbl" id="t-([\w-]+)">\s*<div class="cap">(.*?)</div>', src, flags=re.S):
        tabs.append((m.group(1), m.group(2)))
    fnum = {k: i + 1 for i, (k, _) in enumerate(figs)}
    tnum = {k: i + 1 for i, (k, _) in enumerate(tabs)}

    def ref(m):
        kind, key = m.group(1), m.group(2)
        return f"Figure {fnum[key]}" if kind == "f" else f"Table {tnum[key]}"
    src = re.sub(r"\[\[([ft]):([\w-]+)\]\]", ref, src)
    for k, n in fnum.items():
        pat = re.compile(r'(<figure id="f-%s"[^>]*>.*?<figcaption>)' % re.escape(k), flags=re.S)
        src = pat.sub(lambda m: m.group(1) + f"<b>Figure {n}.</b> ", src, count=1)
    for k, n in tnum.items():
        pat = re.compile(r'(<div class="tbl" id="t-%s">\s*<div class="cap">)' % re.escape(k), flags=re.S)
        src = pat.sub(lambda m: m.group(1) + f"<b>Table {n}.</b> ", src, count=1)
    figlist = [(fnum[k], strip_tags(c)) for k, c in figs]
    tablist = [(tnum[k], strip_tags(c)) for k, c in tabs]
    return src, figlist, tablist


def headings(src):
    """(level, id, toc text, search key) for every h1/h2 with an id."""
    out = []
    for m in re.finditer(r'<h([12])([^>]*)>(.*?)</h\1>', src, flags=re.S):
        attrs = m.group(2)
        idm = re.search(r'id="([\w-]+)"', attrs)
        if not idm:
            continue
        toc = re.search(r'data-toc="([^"]+)"', attrs)
        key = re.search(r'data-key="([^"]+)"', attrs)
        inner = re.sub(r'<span class="chap">.*?</span>', "", m.group(3))
        text = toc.group(1) if toc else strip_tags(inner).strip()
        out.append((int(m.group(1)), idm.group(1), text, key.group(1) if key else strip_tags(inner).strip()))
    return out


def toc_html(heads, pages):
    rows = []
    for lvl, hid, text, _ in heads:
        if hid == "contents":
            continue
        p = pages.get(hid, "")
        rows.append(f'<div class="l{lvl}"><span class="t">{esc(text)}</span><span class="d"></span><span class="p">{p}</span></div>')
    return "\n".join(rows)


def list_html(items, label, pages):
    rows = []
    for n, text in items:
        text = re.sub(rf"^{label} {n}\.\s*", "", text)
        short = re.split(r"\. (?=[A-Z])", text)[0].rstrip(" .")
        short = short if len(short) < 100 else short[:96].rsplit(" ", 1)[0] + " ..."
        p = pages.get(f"{label}{n}", "")
        rows.append(f'<div><span class="t">{label} {n}: {esc(short)}</span><span class="d"></span><span class="p">{p}</span></div>')
    return "\n".join(rows)


def fill(src, team, pages):
    members = team["members"]
    cover = table(["Name", "Roll number"], [[esc(m["name"]), esc(m["roll"])] for m in members], cls="members", left_cols=(0,))
    contrib = table(["Member", "Roll number", "Part of the work"],
                    [[esc(m["name"]), esc(m["roll"]), esc(m["part"])] for m in members], cls="full", left_cols=(0, 2))
    rep = {"{{TITLE}}": esc(team["project_title"]), "{{COURSE}}": esc(team["course"]), "{{DEPT}}": esc(team["department"]),
           "{{INST}}": esc(team["institute"]), "{{SUBMITTED_TO}}": esc(team["submitted_to"]),
           "{{SESSION}}": esc(team["session"]), "{{DATE}}": esc(team["date"]),
           "{{MEMBERS_COVER}}": cover, "{{MEMBERS_CONTRIB}}": contrib}
    for k, v in rep.items():
        src = src.replace(k, v)
    src = re.sub(r"\{\{CSV:(\w+)\}\}", lambda m: CSV[m.group(1)](), src)
    src, figs, tabs = number_items(src)
    heads = headings(src)
    src = src.replace("{{TOC}}", toc_html(heads, pages))
    src = src.replace("{{LOF}}", list_html(figs, "Figure", pages))
    src = src.replace("{{LOT}}", list_html(tabs, "Table", pages))
    return src, heads, figs, tabs


# ------------------------------------------------------------------ pdf
def print_pdf():
    url = "file:///" + BUILT_HTML.replace("\\", "/")
    cmd = [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={RAW_PDF}", url]
    subprocess.run(cmd, check=True, capture_output=True, timeout=240)


def find_pages(heads, figs, tabs):
    doc = pymupdf.open(RAW_PDF)
    pages = {}
    front = {"ack": "Acknowledgement", "abstract": "Abstract"}
    for hid, word in front.items():
        for i in range(1, len(doc)):
            if doc[i].search_for(word):
                pages[hid] = i + 1
                break
    def squash(i):
        return re.sub(r"\s+", "", doc[i].get_text()).upper()
    intro = next(i for i in range(len(doc)) if "CHAPTER1" in squash(i))
    cur = intro
    for lvl, hid, text, key in heads:
        if hid in ("ack", "abstract", "contents"):
            continue
        for i in range(cur, len(doc)):
            if doc[i].search_for(key[:40]):
                pages[hid] = i + 1
                cur = i
                break
    for label, items in (("Figure", figs), ("Table", tabs)):
        cur = intro
        for n, _ in items:
            for i in range(cur, len(doc)):
                if doc[i].search_for(f"{label} {n}. "):
                    pages[f"{label}{n}"] = i + 1
                    cur = i
                    break
    n_pages = len(doc)
    doc.close()
    return pages, n_pages


def finish(team, heads, pages):
    doc = pymupdf.open(RAW_PDF)
    short = "BHET yield prediction  |  AI-ML in Chemical Engineering"
    for i in range(1, len(doc)):
        page = doc[i]
        r = page.rect
        num = str(i + 1)
        w = pymupdf.get_text_length(num, fontname="hebo", fontsize=9.5)
        x_right = r.width - 2.1 * 72 / 2.54
        page.insert_text((x_right - w, r.height - 30), num, fontname="hebo", fontsize=9.5, color=(0.12, 0.42, 0.31))
        page.draw_line((x_right - w - 8, r.height - 40), (x_right - w - 8, r.height - 27), color=(0.82, 0.55, 0.16), width=1.2)
        sw = pymupdf.get_text_length(short, fontname="helv", fontsize=7.5)
        page.insert_text((x_right - w - 14 - sw, r.height - 30.5), short, fontname="helv", fontsize=7.5, color=(0.45, 0.5, 0.47))
    toc = [[lvl, text, pages[hid]] for lvl, hid, text, _ in heads if hid in pages]
    doc.set_toc(toc)
    authors = ", ".join(m["name"] for m in team["members"])
    doc.set_metadata({"title": team["project_title"], "author": authors, "subject": team["course"],
                      "keywords": "PET glycolysis, BHET, catalyst, machine learning",
                      "creator": "", "producer": "", "creationDate": "", "modDate": ""})
    try:
        doc.del_xml_metadata()
    except Exception:
        pass
    doc.save(OUT_PDF, garbage=3, deflate=True)
    doc.close()


def main():
    team = json.load(open(os.path.join(HERE, "team.json"), encoding="utf8"))
    template = open(os.path.join(HERE, "report.html"), encoding="utf8").read()
    pages = {}
    for _ in range(4):
        built, heads, figs, tabs = fill(template, team, pages)
        open(BUILT_HTML, "w", encoding="utf8").write(built)
        print_pdf()
        new_pages, n = find_pages(heads, figs, tabs)
        if new_pages == pages:
            break
        pages = new_pages
    finish(team, heads, pages)
    print("pages:", n, "->", OUT_PDF)


if __name__ == "__main__":
    main()
