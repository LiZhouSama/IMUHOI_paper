#!/usr/bin/env python
"""Fetch bibliographic records for the works listed in works.tsv.

Sources (raw responses are stored unmodified under ../bib_raw/):
  * Crossref REST API (title search) + doi.org content negotiation (BibTeX from the DOI registrant)
  * arXiv API (title search, abstract) + arxiv.org/bibtex/<id>
  * CVF Open Access listing pages (official BibTeX block and abstract of CVPR / ICCV papers)

Usage: python fetch_records.py [key ...]      (no key = all works; existing raw files are reused)
"""
import difflib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = "bib-check/1.0"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "bib_raw")
os.makedirs(RAW, exist_ok=True)


def get(url, accept=None, timeout=45, retries=3, pause=2.0):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            if accept:
                req.add_header("Accept", accept)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            last = "HTTP %s" % e.code
            if e.code in (404, 406):
                break
        except Exception as e:  # network error, timeout
            last = repr(e)
        time.sleep(pause * (attempt + 1))
    return "__ERROR__ " + str(last)


def norm(s):
    s = html.unescape(s or "").lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def cached(path, fetch):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
        if not txt.startswith("__ERROR__"):
            return txt
    txt = fetch()
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def crossref(key, title, author):
    q = urllib.parse.urlencode({
        "query.bibliographic": title, "query.author": author, "rows": 8,
        "select": "DOI,title,subtitle,author,container-title,issued,type,publisher,page,volume,issue,abstract",
    })
    path = os.path.join(RAW, key + ".crossref_search.json")
    txt = cached(path, lambda: (time.sleep(1.0), get("https://api.crossref.org/works?" + q))[1])
    out = []
    try:
        items = json.loads(txt)["message"]["items"]
    except Exception:
        return out
    for it in items:
        t = (it.get("title") or [""])[0]
        sub = (it.get("subtitle") or [""])[0]
        full = t + ": " + sub if sub else t
        s = max(sim(title, t), sim(title, full))
        if s < 0.80:
            continue
        t = full
        year = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        out.append({"sim": round(s, 3), "doi": it.get("DOI"), "title": t, "type": it.get("type"),
                    "container": (it.get("container-title") or [""])[0], "year": year,
                    "authors": "; ".join("%s, %s" % (a.get("family", ""), a.get("given", ""))
                                         for a in it.get("author", [])),
                    "abstract": it.get("abstract", "")})
    out.sort(key=lambda d: -d["sim"])
    for n, d in enumerate(out[:3]):
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", d["doi"])
        bpath = os.path.join(RAW, "%s.doi_%s.bib" % (key, safe))
        cached(bpath, lambda: (time.sleep(0.7),
                               get("https://doi.org/" + urllib.parse.quote(d["doi"], safe="/"),
                                   accept="application/x-bibtex"))[1])
        d["bibfile"] = os.path.basename(bpath)
    return out


STOP = set("and with for from the via using towards toward into are can our new its not you that this alone".split())
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def arxiv(key, title):
    words = [w for w in norm(title).split() if len(w) > 2 and w not in STOP][:7]
    q = "+AND+".join("ti:" + urllib.parse.quote(w) for w in words)
    path = os.path.join(RAW, key + ".arxiv_search.xml")
    txt = cached(path, lambda: (time.sleep(3.2),
                                get("https://export.arxiv.org/api/query?search_query=%s&max_results=6" % q))[1])
    out = []
    try:
        root = ET.fromstring(txt)
    except Exception:
        return out
    for e in root.findall("a:entry", ATOM):
        t = " ".join((e.findtext("a:title", "", ATOM)).split())
        s = sim(title, t)
        if s < 0.80:
            continue
        aid = e.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1]
        aid = re.sub(r"v\d+$", "", aid)
        out.append({"sim": round(s, 3), "id": aid, "title": t,
                    "authors": "; ".join(a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)),
                    "published": e.findtext("a:published", "", ATOM)[:10],
                    "journal_ref": e.findtext("x:journal_ref", "", ATOM),
                    "comment": " ".join((e.findtext("x:comment", "", ATOM) or "").split()),
                    "doi": e.findtext("x:doi", "", ATOM),
                    "abstract": " ".join((e.findtext("a:summary", "", ATOM)).split())})
    out.sort(key=lambda d: -d["sim"])
    if out:
        d = out[0]
        bpath = os.path.join(RAW, "%s.arxiv_%s.bib" % (key, d["id"].replace("/", "_")))
        cached(bpath, lambda: (time.sleep(3.2), get("https://arxiv.org/bibtex/" + d["id"]))[1])
        d["bibfile"] = os.path.basename(bpath)
        with open(os.path.join(RAW, key + ".abstract_arxiv.txt"), "w", encoding="utf-8") as f:
            f.write("%s\narXiv:%s\n\n%s\n" % (d["title"], d["id"], d["abstract"]))
    return out


_cvf = {}


def cvf_listing(conf):
    if conf in _cvf:
        return _cvf[conf]
    path = os.path.join(RAW, "_cvf_%s.html" % conf)
    txt = cached(path, lambda: get("https://openaccess.thecvf.com/%s?day=all" % conf, timeout=180))
    entries = []
    for m in re.finditer(r'<dt class="ptitle">.*?<a href="([^"]+)">(.*?)</a>\s*</dt>(.*?)(?=<dt class="ptitle">|\Z)',
                         txt, re.S):
        href, title, rest = m.group(1), html.unescape(re.sub(r"<[^>]+>", "", m.group(2))), m.group(3)
        b = re.search(r'<div class="bibref[^"]*">(.*?)</div>', rest, re.S)
        bib = html.unescape(re.sub(r"<br\s*/?>", "\n", b.group(1))).strip() if b else ""
        entries.append((href, " ".join(title.split()), bib))
    _cvf[conf] = entries
    return entries


def cvf(key, title, conf):
    best = None
    for href, t, bib in cvf_listing(conf):
        s = sim(title, t)
        if best is None or s > best["sim"]:
            best = {"sim": round(s, 3), "title": t, "href": href, "bib": bib}
    if not best or best["sim"] < 0.80:
        return []
    with open(os.path.join(RAW, key + ".cvf.bib"), "w", encoding="utf-8") as f:
        f.write(best["bib"] + "\n")
    url = "https://openaccess.thecvf.com" + best["href"] if best["href"].startswith("/") else best["href"]
    page = cached(os.path.join(RAW, key + ".cvf_page.html"), lambda: (time.sleep(0.5), get(url))[1])
    a = re.search(r'<div id="abstract"\s*>(.*?)</div>', page, re.S)
    abstract = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", a.group(1))).split()) if a else ""
    with open(os.path.join(RAW, key + ".abstract_cvf.txt"), "w", encoding="utf-8") as f:
        f.write("%s\n%s\n\n%s\n" % (best["title"], url, abstract))
    best["url"] = url
    best["abstract_len"] = len(abstract)
    best["bibfile"] = key + ".cvf.bib"
    del best["bib"]
    return [best]


def main():
    want = set(sys.argv[1:])
    rows = []
    with open(os.path.join(ROOT, "tools", "works.tsv"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            key, title, author, year, hint = line.rstrip("\n").split("\t")
            if want and key not in want:
                continue
            rows.append((key, title, author, year, hint))
    summary = {}
    spath = os.path.join(RAW, "_summary.json")
    if os.path.exists(spath):
        with open(spath, encoding="utf-8") as f:
            summary = json.load(f)
    for n, (key, title, author, year, hint) in enumerate(rows, 1):
        rec = {"title": title, "author": author, "year": year, "hint": hint}
        rec["crossref"] = crossref(key, title, author)
        rec["arxiv"] = arxiv(key, title)
        rec["cvf"] = cvf(key, title, hint.split(":", 1)[1]) if hint.startswith("CVF:") else []
        summary[key] = rec
        cr = rec["crossref"][0] if rec["crossref"] else {}
        ax = rec["arxiv"][0] if rec["arxiv"] else {}
        cv = rec["cvf"][0] if rec["cvf"] else {}
        print("[%2d/%d] %-28s crossref=%s(%s) arxiv=%s(%s) cvf=%s" % (
            n, len(rows), key[:28], cr.get("sim", "-"), cr.get("doi", "-"), ax.get("sim", "-"), ax.get("id", "-"),
            cv.get("sim", "-")), flush=True)
        with open(spath, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
