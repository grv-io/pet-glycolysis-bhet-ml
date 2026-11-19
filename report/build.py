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

FRONT_TOC = {"ack": "Acknowledgement", "abstract": "Abstract", "lof": "List of Figures", "lot": "List of Tables",
             "abbr": "List of Abbreviations", "refs": "References", "appA": "Appendix A: Python Code"}


def esc(s):
    return html.escape(str(s))


def read(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def table(headers, rows, cls="", best=None, left_cols=(0,)):
    out = [f'<table class="{cls}">', "<thead><tr>"]
    for i, h in enumerate(headers):
        out.append(f'<th class="{"l" if i in left_cols else ""}">{h}</th>')
    out.append("</tr></thead><tbody>")
    for r_i, r in enumerate(rows):
        rc = ' class="best"' if best is not None and r_i == best else ""
        out.append(f"<tr{rc}>")
        for i, c in enumerate(r):
            out.append(f'<td class="{"l" if i in left_cols else ""}">{c}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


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


# ------------------------------------------------------------------ html processing
def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\xa0", " ")


def number_items(src):
    """Chapter-wise numbering: Fig. 3.1, Table 6.2, ..."""
    marks = []
    for m in re.finditer(r'<h1[^>]*id="s(\d+)"', src):
        marks.append((m.start(), "chap", m.group(1), None))
    for m in re.finditer(r'<figure id="f-([\w-]+)"[^>]*>(.*?)</figure>', src, flags=re.S):
        cap = re.search(r"<figcaption>(.*?)</figcaption>", m.group(2), flags=re.S).group(1)
        marks.append((m.start(), "f", m.group(1), cap))
    for m in re.finditer(r'<div class="tbl[^"]*" id="t-([\w-]+)">\s*<div class="cap">(.*?)</div>', src, flags=re.S):
        marks.append((m.start(), "t", m.group(1), m.group(2)))
    marks.sort()
    chap, cnt, num, figs, tabs = "0", {"f": 0, "t": 0}, {}, [], []
    for _, kind, key, cap in marks:
        if kind == "chap":
            chap, cnt = key, {"f": 0, "t": 0}
            continue
        cnt[kind] += 1
        n = f"{chap}.{cnt[kind]}"
        num[(kind, key)] = n
        (figs if kind == "f" else tabs).append((n, cap))

    def ref(m):
        kind, key = m.group(1), m.group(2)
        return ("Fig. " if kind == "f" else "Table ") + num[(kind, key)]
    src = re.sub(r"\[\[([ft]):([\w-]+)\]\]", ref, src)
    for (kind, key), n in num.items():
        if kind == "f":
            pat = re.compile(r'(<figure id="f-%s"[^>]*>.*?<figcaption>)' % re.escape(key), flags=re.S)
            src = pat.sub(lambda m: m.group(1) + f"<b>Fig. {n}:</b> ", src, count=1)
        else:
            pat = re.compile(r'(<div class="tbl[^"]*" id="t-%s">\s*<div class="cap">)' % re.escape(key), flags=re.S)
            src = pat.sub(lambda m: m.group(1) + f"Table {n}: ", src, count=1)
    figlist = [(n, strip_tags(re.sub(r'<span class="src">.*?</span>', "", c))) for n, c in figs]
    tablist = [(n, strip_tags(c)) for n, c in tabs]
    return src, figlist, tablist


def color_comments(src):
    """Grey-green colour for '# ...' comments inside code blocks."""
    def one_block(m):
        out = []
        for line in m.group(2).split("\n"):
            pos = -1
            for i, ch in enumerate(line):
                if ch == "#" and line[:i].count('"') % 2 == 0:
                    pos = i
                    break
            out.append(line if pos < 0 else line[:pos] + '<span class="c">' + line[pos:] + "</span>")
        return m.group(1) + "\n".join(out) + "</pre>"
    return re.sub(r'(<pre class="code">)(.*?)</pre>', one_block, src, flags=re.S)


def headings(src):
    """(level, id, toc text, search key) for every h1/h2 with an id."""
    out = []
    for m in re.finditer(r'<h([12])([^>]*)>(.*?)</h\1>', src, flags=re.S):
        attrs = m.group(2)
        idm = re.search(r'id="([\w-]+)"', attrs)
        if not idm or idm.group(1) == "contents":
            continue
        hid = idm.group(1)
        toc = re.search(r'data-toc="([^"]+)"', attrs)
        inner = strip_tags(re.sub(r'<span class="chap">.*?</span>', "", m.group(3))).strip()
        text = toc.group(1) if toc else FRONT_TOC.get(hid, inner)
        out.append((int(m.group(1)), hid, text, inner))
    return out


def toc_html(heads, pages):
    rows = []
    for lvl, hid, text, _ in heads:
        lvl_cls = 1 if lvl == 1 else 2
        rows.append(f'<div class="l{lvl_cls}"><span class="t">{esc(text)}</span><span class="d"></span>'
                    f'<span class="p">{pages.get(hid, "")}</span></div>')
    return "\n".join(rows)


def list_html(items, label, pages):
    rows = []
    for n, text in items:
        short = text.strip().rstrip(" .")
        short = short if len(short) < 95 else short[:92].rsplit(" ", 1)[0] + " ..."
        rows.append(f'<div><span class="t">{label} {n}&nbsp;&nbsp;{esc(short)}</span><span class="d"></span>'
                    f'<span class="p">{pages.get(label + n, "")}</span></div>')
    return "\n".join(rows)


def fill(src, team, pages):
    members = team["members"]
    cover = table(["Name", "Roll No."], [[esc(m["name"]), esc(m["roll"])] for m in members], cls="members", left_cols=(0, 1))
    contrib = table(["S. No.", "Name", "Roll No.", "Work done"],
                    [[i + 1, esc(m["name"]), esc(m["roll"]), esc(m["part"])] for i, m in enumerate(members)],
                    cls="full contrib", left_cols=(1, 3))
    rep = {"{{TITLE}}": esc(team["project_title"]), "{{COURSE}}": esc(team["course"]), "{{DEPT}}": esc(team["department"]),
           "{{INST}}": esc(team["institute"]), "{{SUBMITTED_TO}}": esc(team["submitted_to"]),
           "{{SESSION}}": esc(team["session"]), "{{DATE}}": esc(team["date"]),
           "{{MEMBERS_COVER}}": cover, "{{MEMBERS_CONTRIB}}": contrib}
    for k, v in rep.items():
        src = src.replace(k, v)
    src = re.sub(r"\{\{CSV:(\w+)\}\}", lambda m: CSV[m.group(1)](), src)
    src, figs, tabs = number_items(src)
    src = color_comments(src)
    heads = headings(src)
    src = src.replace("{{TOC}}", toc_html(heads, pages))
    src = src.replace("{{LOF}}", list_html(figs, "Fig.", pages))
    src = src.replace("{{LOT}}", list_html(tabs, "Table", pages))
    return src, heads, figs, tabs


# ------------------------------------------------------------------ pdf
def print_pdf():
    url = "file:///" + BUILT_HTML.replace("\\", "/")
    cmd = [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={RAW_PDF}", url]
    subprocess.run(cmd, check=True, capture_output=True, timeout=240)


def roman(n):
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def squash(s):
    return re.sub(r"\s+", "", s)


def find_pages(heads, figs, tabs):
    """Absolute (0-based) page index of every heading, figure and table."""
    doc = pymupdf.open(RAW_PDF)
    text = [squash(doc[i].get_text()) for i in range(len(doc))]
    n_pages = len(doc)
    doc.close()
    intro = next(i for i in range(n_pages) if "CHAPTER1" in text[i] and "INTRODUCTION" in text[i])
    absp = {}
    cur = 1
    for lvl, hid, _, key in heads:
        k = squash(key)
        if hid == "s1":
            cur = intro
        for i in range(cur, n_pages):
            if k in text[i]:
                absp[hid] = i
                cur = i
                break
    for label, items in (("Fig.", figs), ("Table", tabs)):
        cur = intro
        for n, _ in items:
            k = squash(f"{label} {n}:")
            for i in range(cur, n_pages):
                if k in text[i]:
                    absp[label + n] = i
                    cur = i
                    break
    return absp, intro, n_pages


def display(i, intro):
    return roman(i) if i < intro else str(i - intro + 1)


def finish(team, heads, absp, intro):
    doc = pymupdf.open(RAW_PDF)
    for i in range(1, len(doc)):
        page = doc[i]
        r = page.rect
        num = display(i, intro)
        w = pymupdf.get_text_length(num, fontname="tiro", fontsize=11)
        page.insert_text(((r.width - w) / 2, r.height - 1.5 * 72 / 2.54), num, fontname="tiro", fontsize=11, color=(0, 0, 0))
    doc.set_page_labels([{"startpage": 0, "prefix": "Cover", "style": ""},
                         {"startpage": 1, "prefix": "", "style": "r", "firstpagenum": 1},
                         {"startpage": intro, "prefix": "", "style": "D", "firstpagenum": 1}])
    toc = [[lvl, text, absp[hid] + 1] for lvl, hid, text, _ in heads if hid in absp]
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
    pages, prev = {}, None
    for _ in range(5):
        built, heads, figs, tabs = fill(template, team, pages)
        open(BUILT_HTML, "w", encoding="utf8").write(built)
        print_pdf()
        absp, intro, n = find_pages(heads, figs, tabs)
        pages = {k: display(v, intro) for k, v in absp.items()}
        if pages == prev:
            break
        prev = pages
    missing = [hid for _, hid, _, _ in heads if hid not in absp]
    missing += [f"Fig.{n}" for n, _ in figs if "Fig." + n not in absp] + [f"Table{n}" for n, _ in tabs if "Table" + n not in absp]
    if missing:
        print("not located:", missing)
    finish(team, heads, absp, intro)
    print("pages:", n, "(front matter", intro, ") figures:", len(figs), "tables:", len(tabs), "->", OUT_PDF)


if __name__ == "__main__":
    main()
