"""Shared build steps for the project report: numbering, contents, PDF printing and page stamping.

build.py supplies the result tables (CSV functions) and calls run(...).
"""
import html
import json
import os
import re
import subprocess

import pymupdf

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
END_TOC = {"refs": "References", "appA": "Appendix A  Essential Python Code"}


def esc(s):
    return html.escape(str(s))


def table(headers, rows, cls="", best=None, left_cols=None):
    out = [f'<table class="{cls}">', "<thead><tr>"]
    out += [f"<th>{h}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for r_i, r in enumerate(rows):
        rc = ' class="best"' if best is not None and r_i == best else ""
        out.append(f"<tr{rc}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).replace("\xa0", " ")


def squash(s):
    return re.sub(r"\s+", "", s)


# ------------------------------------------------------------------ numbering
def number_items(src):
    """Chapter-wise numbering of figures and tables: Figure 3.1, Table 6.2."""
    marks = [(m.start(), "chap", m.group(1)) for m in re.finditer(r'<h1[^>]*id="s(\d+)"', src)]
    marks += [(m.start(), "f", m.group(1)) for m in re.finditer(r'<figure id="f-([\w-]+)"', src)]
    marks += [(m.start(), "t", m.group(1)) for m in re.finditer(r'<div class="tbl[^"]*" id="t-([\w-]+)"', src)]
    marks.sort()
    chap, cnt, num, figs, tabs = "0", {"f": 0, "t": 0}, {}, [], []
    for _, kind, key in marks:
        if kind == "chap":
            chap, cnt = key, {"f": 0, "t": 0}
            continue
        cnt[kind] += 1
        num[(kind, key)] = f"{chap}.{cnt[kind]}"
        (figs if kind == "f" else tabs).append(num[(kind, key)])

    src = re.sub(r"\[\[([ft]):([\w-]+)\]\]",
                 lambda m: ("Figure " if m.group(1) == "f" else "Table ") + num[(m.group(1), m.group(2))], src)
    for (kind, key), n in num.items():
        if kind == "f":
            pat = re.compile(r'(<figure id="f-%s"[^>]*>.*?<figcaption>)' % re.escape(key), flags=re.S)
            src = pat.sub(lambda m: m.group(1) + f"<b>Figure {n}:</b> ", src, count=1)
        else:
            pat = re.compile(r'(<div class="tbl[^"]*" id="t-%s"[^>]*>\s*<div class="cap">)' % re.escape(key), flags=re.S)
            src = pat.sub(lambda m: m.group(1) + f"<b>Table {n}:</b> ", src, count=1)
    return src, figs, tabs


def color_comments(src):
    def one_block(m):
        out = []
        for line in m.group(2).split("\n"):
            pos = -1
            for i, ch in enumerate(line):
                if ch == "#" and line[:i].count('"') % 2 == 0 and line[:i].count("'") % 2 == 0:
                    pos = i
                    break
            out.append(line if pos < 0 else line[:pos] + '<span class="c">' + line[pos:] + "</span>")
        return m.group(1) + "\n".join(out) + "</pre>"
    return re.sub(r'(<pre class="code">)(.*?)</pre>', one_block, src, flags=re.S)


def headings(src):
    """(level, id, toc text, search key) for chapters, sections, references and appendix."""
    out = []
    for m in re.finditer(r'<h([12])([^>]*)>(.*?)</h\1>', src, flags=re.S):
        attrs = m.group(2)
        idm = re.search(r'id="([\w-]+)"', attrs)
        if not idm or "fmh" in attrs or idm.group(1).startswith("appA-"):
            continue
        hid = idm.group(1)
        inner = strip_tags(m.group(3)).strip()
        toc = re.search(r'data-toc="([^"]+)"', attrs)
        text = toc.group(1) if toc else END_TOC.get(hid, inner)
        out.append((int(m.group(1)), hid, text, inner))
    return out


def toc_html(heads, pages):
    rows = []
    for lvl, hid, text, _ in heads:
        rows.append(f'<div class="l{lvl}"><span class="t">{esc(text)}</span><span class="d"></span>'
                    f'<span class="p">{pages.get(hid, "")}</span></div>')
    return "\n".join(rows)


def team_parts(members):
    cover = ('<table class="mem"><tr><th>Name</th><th>Roll No.</th></tr>'
             + "".join(f"<tr><td>{esc(m['name'])}</td><td>{esc(m['roll'])}</td></tr>" for m in members) + "</table>")
    cells = [f'<td><div class="line"></div>{esc(m["name"])} ({esc(m["roll"])})</td>' for m in members]
    decl = '<table class="sig">' + "".join(f"<tr>{''.join(cells[i:i + 2])}</tr>" for i in range(0, len(cells), 2)) + "</table>"
    ack = '<div class="signers">' + "<br>".join(esc(m["name"]) for m in members) + "</div>"
    return cover, decl, ack


def fill(src, team, pages, csv, contrib):
    cover, decl, ack = team_parts(team["members"])
    session = team.get("session", "2026-27").replace("-", "&ndash;")
    rep = {"{{TITLE}}": esc(team["project_title"]), "{{COURSE}}": esc(team["course"]), "{{DEPT}}": esc(team["department"]),
           "{{INST}}": esc(team["institute"]), "{{SUBMITTED_TO}}": esc(team["submitted_to"]),
           "{{SESSION}}": esc(team.get("session", "")), "{{SESSION_DASH}}": session, "{{DATE}}": esc(team["date"]),
           "{{MEMBERS_COVER}}": cover, "{{DECL_SIG}}": decl, "{{ACK_SIG}}": ack, "{{MEMBERS_CONTRIB}}": contrib}
    for k, v in rep.items():
        src = src.replace(k, v)
    src = re.sub(r"\{\{CSV:(\w+)\}\}", lambda m: csv[m.group(1)](), src)
    src, figs, tabs = number_items(src)
    src = color_comments(src)
    heads = headings(src)
    src = src.replace("{{TOC}}", toc_html(heads, pages))
    return src, heads, figs, tabs


# ------------------------------------------------------------------ pdf
def print_pdf(built_html, raw_pdf):
    url = "file:///" + built_html.replace("\\", "/")
    cmd = [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={raw_pdf}", url]
    subprocess.run(cmd, check=True, capture_output=True, timeout=240)


def roman(n):
    out = ""
    for v, t in [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]:
        while n >= v:
            out += t
            n -= v
    return out


def display(i, body):
    return roman(i) if i < body else str(i - body + 1)


def find_pages(raw_pdf, heads, figs, tabs):
    doc = pymupdf.open(raw_pdf)
    text = [squash(doc[i].get_text()) for i in range(len(doc))]
    n_pages = len(doc)
    doc.close()
    body = next(i for i in range(n_pages) if "Chapter1" in text[i] and "Chapter1Introduction" in text[i])
    front = {}
    for key, word in (("decl", "DECLARATION"), ("ack", "ACKNOWLEDGEMENT"), ("abstract", "ABSTRACT")):
        front[key] = next((i for i in range(1, n_pages) if word in text[i]), None)
    absp, cur = {}, body
    for _, hid, _, key in heads:
        k = squash(key)
        for i in range(cur, n_pages):
            if k in text[i]:
                absp[hid] = i
                cur = i
                break
    for label, items in (("Figure", figs), ("Table", tabs)):
        cur = body
        for n in items:
            k = squash(f"{label} {n}:")
            for i in range(cur, n_pages):
                if k in text[i]:
                    absp[label + n] = i
                    cur = i
                    break
    return absp, front, body, n_pages


def stamp(raw_pdf, out_pdf, team, short_title, heads, absp, front, body):
    doc = pymupdf.open(raw_pdf)
    left, right = 22 * 72 / 25.4, (210 - 18) * 72 / 25.4
    cx = (left + right) / 2
    for i in range(1, len(doc)):
        page = doc[i]
        lab = display(i, body)
        w = pymupdf.get_text_length(lab, fontname="tiro", fontsize=10.5)
        page.insert_text((cx - w / 2, page.rect.height - 30), lab, fontname="tiro", fontsize=10.5)
        if i >= body:
            w = pymupdf.get_text_length(short_title, fontname="tiit", fontsize=8.5)
            page.insert_text((cx - w / 2, 34), short_title, fontname="tiit", fontsize=8.5, color=(0.3, 0.3, 0.3))
            page.draw_line((left, 40), (right, 40), color=(0.5, 0.5, 0.5), width=0.4)
    toc = [[1, "Cover", 1]]
    for key, name in (("decl", "Declaration"), ("ack", "Acknowledgement"), ("abstract", "Abstract")):
        if front.get(key) is not None:
            toc.append([1, name, front[key] + 1])
    toc += [[lvl, text, absp[hid] + 1] for lvl, hid, text, _ in heads if hid in absp]
    doc.set_toc(toc)
    doc.set_page_labels([{"startpage": 0, "prefix": "Cover", "style": ""},
                         {"startpage": 1, "prefix": "", "style": "r", "firstpagenum": 1},
                         {"startpage": body, "prefix": "", "style": "D", "firstpagenum": 1}])
    doc.set_metadata({"title": team["project_title"], "author": ", ".join(m["name"] for m in team["members"]),
                      "subject": team["course"], "keywords": "", "creator": "", "producer": "",
                      "creationDate": "", "modDate": ""})
    try:
        doc.del_xml_metadata()
    except Exception:
        pass
    doc.save(out_pdf, garbage=3, deflate=True)
    doc.close()


def run(here, out_pdf, short_title, csv, contrib_fn):
    team = json.load(open(os.path.join(here, "team.json"), encoding="utf8"))
    template = open(os.path.join(here, "report.html"), encoding="utf8").read()
    built_html, raw_pdf = os.path.join(here, "_built.html"), os.path.join(here, "_raw.pdf")
    pages, prev = {}, None
    for _ in range(6):
        built, heads, figs, tabs = fill(template, team, pages, csv, contrib_fn(team))
        open(built_html, "w", encoding="utf8").write(built)
        print_pdf(built_html, raw_pdf)
        absp, front, body, n = find_pages(raw_pdf, heads, figs, tabs)
        pages = {k: display(v, body) for k, v in absp.items()}
        if pages == prev:
            break
        prev = pages
    missing = [hid for _, hid, _, _ in heads if hid not in absp]
    missing += [f"Figure {x}" for x in figs if "Figure" + x not in absp] + [f"Table {x}" for x in tabs if "Table" + x not in absp]
    if missing:
        print("not located:", missing)
    stamp(raw_pdf, out_pdf, team, short_title, heads, absp, front, body)
    print("pages:", n, "(front", body, ") figures:", len(figs), "tables:", len(tabs), "->", out_pdf)
