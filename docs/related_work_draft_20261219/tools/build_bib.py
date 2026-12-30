#!/usr/bin/env python
"""Assemble the bibliography from the raw platform records in ../bib_raw/ (never from memory).

Every field of an entry is copied from a fetched record. The only edits are the ones listed in bib_config.py
(record choice, venue-name unification, title capitalisation / brace protection) and each of them is logged in
../bib_sources.tsv.

Usage: python build_bib.py [--style ieee|full] [--keys-from FILE.tex ...]
  --style ieee   IEEE-abbreviated venue names  -> ../ref.bib            (default)
  --style full   full venue names              -> ../ref_fullnames.bib
"""
import argparse
import glob
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bibtools import family_names, latexify, norm_title, parse_bib, protect_title, split_authors, to_bibtex  # noqa: E402
from bib_config import CONFIG, ORDER, PROPER, VENUE_NAMES, VENUE_RULES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "bib_raw")
PARTICLES = ("von", "van", "de", "der", "den", "del", "della", "di", "da", "le", "la", "Van")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def clean(s):
    """Plain text of a field of a raw record: HTML entities and tags removed, dashes normalised."""
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("\u2013", "-").replace("\u2010", "-").replace("\u2011", "-")
    return " ".join(s.split())


def raw_record(rk, src):
    """Return (fields, filename) of one raw record: 'cvf', 'doi:<doi>', 'arxiv', 'file:<name>'."""
    if src == "cvf":
        name = rk + ".cvf.bib"
    elif src.startswith("doi:"):
        name = "%s.doi_%s.bib" % (rk, re.sub(r"[^A-Za-z0-9._-]", "_", src[4:]))
    elif src == "arxiv":
        hits = sorted(glob.glob(os.path.join(RAW, rk + ".arxiv_*.bib")))
        if not hits:
            return None, None
        name = os.path.basename(hits[0])
    elif src.startswith("file:"):
        name = src[5:]
    else:
        raise ValueError(src)
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        return None, None
    txt = read(path)
    if txt.startswith("__ERROR__") or "@" not in txt:
        return None, None
    ents = parse_bib(txt)
    return (dict(ents[0][2], _type=ents[0][0]) if ents else None), name


def flip_name(name):
    """'First Middle Last' -> 'Last, First Middle'; initials written without spaces get them (H.A.P. -> H. A. P.)."""
    name = clean(name)
    if "," in name:
        fam, given = [x.strip() for x in name.split(",", 1)]
    else:
        toks = name.split()
        i = len(toks) - 1
        while i > 0 and toks[i - 1] in PARTICLES:
            i -= 1
        fam, given = " ".join(toks[i:]), " ".join(toks[:i])
    given = re.sub(r"\.(?=[A-Za-z])", ". ", given)
    # accent commands written without braces (H\"oschle) get them, as BibTeX name parsing expects
    return re.sub(r"(?<!\{)\\([\"'`^~])\{?([A-Za-z])\}?", r"{\\\1\2}", "%s, %s" % (fam, given))


def venue(raw_venue, year, style):
    """Return (printed venue, kind) for the venue string of a record, or (None, None) when no rule matches."""
    v = clean(raw_venue)
    for pat, vid in VENUE_RULES:
        if re.match(pat, v):
            full, abbr, kind = VENUE_NAMES[vid]
            return (abbr if style == "ieee" else full).replace("{year}", str(year)), kind
    return None, None


def pages(p):
    return re.sub(r"\s*-+\s*", "--", clean(p))


def escape(s):
    return re.sub(r"(?<!\\)&", r"\\&", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=("ieee", "full"), default="ieee")
    ap.add_argument("--keys-from", nargs="*", default=None,
                    help="emit only the keys cited in these tex files (default: ORDER, or every key of CONFIG)")
    args = ap.parse_args()

    summary = json.load(open(os.path.join(RAW, "_summary.json"), encoding="utf-8"))
    keys = list(ORDER) if ORDER else list(CONFIG)
    if args.keys_from is not None:
        cited = set()
        for tex in args.keys_from:
            for m in re.finditer(r"\\cite\{([^}]*)\}", re.sub(r"(?m)(?<!\\)%.*$", "", read(tex))):
                cited.update(k.strip() for k in m.group(1).split(","))
        missing = sorted(k for k in cited if k not in CONFIG)
        keys = [k for k in keys if k in cited]
        for k in missing:
            print("NOT IN CONFIG (cited in the tex files):", k)
    out, log, problems = [], [], []
    for key in keys:
        cfg = CONFIG.get(key, {})
        rk = cfg.get("raw", key)
        s = summary.get(rk, {})
        src = cfg.get("src")
        if not src:
            if s.get("cvf"):
                src = "cvf"
            elif s.get("crossref") and s["crossref"][0]["sim"] >= 0.95:
                src = "doi:" + s["crossref"][0]["doi"]
            elif s.get("arxiv") and s["arxiv"][0]["sim"] >= 0.95:
                src = "arxiv"
        if not src:
            problems.append("%s: no source record" % key)
            continue
        rec, fname = raw_record(rk, src)
        if rec is None:
            problems.append("%s: raw record for %s missing" % (key, src))
            continue
        notes = []
        ax, ax_name = raw_record(rk, "arxiv")
        if ax is not None and s.get("arxiv") and s["arxiv"][0]["sim"] < 0.95:
            ax = None  # the arXiv hit is another paper or another version of the title
        # ---- authors
        authors = [flip_name(a) for a in split_authors(rec["author"])]
        if cfg.get("authors_from") == "arxiv":
            alt = [flip_name(a) for a in split_authors(ax["author"])] if ax is not None else []
            if alt and family_names(" and ".join(alt)) == family_names(" and ".join(authors)):
                authors = alt
                notes.append("given names from arXiv record %s" % ax_name)
            else:
                problems.append("%s: author lists differ between %s and arXiv" % (key, src))
        # ---- title (capitalisation from the arXiv record when the wording is identical)
        title = clean(rec["title"])
        if "title" in cfg:
            if norm_title(cfg["title"]) != norm_title(title):
                problems.append("%s: title override differs from the record: %r" % (key, title))
            title = cfg["title"]
            notes.append("title capitalisation / markup set in bib_config")
        elif src.startswith("doi:") and ax is not None and norm_title(ax["title"]) == norm_title(title):
            if clean(ax["title"]) != title:
                notes.append("title capitalisation from arXiv record %s" % ax_name)
            title = clean(ax["title"])
        title = protect_title(title, extra=set(PROPER))
        year = rec.get("year", "")
        f = {"author": " and ".join(authors), "title": title}
        etype = cfg.get("type")
        # ---- venue
        if src == "arxiv":
            etype = etype or "article"
            f["journal"] = "arXiv preprint arXiv:" + rec["eprint"]
        elif etype != "techreport":
            raw_venue = clean(rec.get("journal") or rec.get("booktitle") or "")
            v, kind = venue(raw_venue, year, args.style)
            if v is None:
                problems.append("%s: no venue rule for %r" % (key, raw_venue))
                v, kind = raw_venue, ("jour" if rec["_type"] == "article" else "proc")
            notes.append("venue of the record: %s" % raw_venue)
            etype = etype or ("article" if kind == "jour" else "inproceedings")
            f["journal" if etype == "article" else "booktitle"] = v
            for name in ("volume", "number"):
                if rec.get(name):
                    f[name] = clean(rec[name])
            if rec.get("pages"):
                f["pages"] = pages(rec["pages"])
        for name, val in cfg.get("set", {}).items():
            f[name] = val
            notes.append("%s from %s" % (name, cfg.get("set_from", "bib_config")))
        for name in cfg.get("drop", ()):
            f.pop(name, None)
        f["year"] = str(year)
        doi = rec.get("doi")
        if not doi and src == "cvf":
            for c in s.get("crossref", []):
                if c["sim"] >= 0.98 and c.get("type") == "proceedings-article" and str(c.get("year")) == str(year):
                    doi = c["doi"]
                    notes.append("doi from the Crossref record of the same paper")
                    break
        if doi:
            f["doi"] = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi).lower()
        f = {k: (latexify(v) if k == "doi" else escape(latexify(v))) for k, v in f.items()}
        out.append(to_bibtex(etype, key, f))
        if "note" in cfg:
            notes.append(cfg["note"])
        log.append("\t".join([key, src, fname, f.get("doi", ""), "; ".join(notes)]))
    name = "ref.bib" if args.style == "ieee" else "ref_fullnames.bib"
    with open(os.path.join(ROOT, name), "w", encoding="utf-8") as fh:
        fh.write("% Generated by tools/build_bib.py from the platform records in bib_raw/ (see bib_sources.tsv).\n"
                 "% Do not edit by hand: change tools/bib_config.py and rebuild.\n\n")
        fh.write("\n\n".join(out) + "\n")
    with open(os.path.join(ROOT, "bib_sources.tsv"), "w", encoding="utf-8") as fh:
        fh.write("key\tsource\traw_record\tdoi\tedits\n" + "\n".join(log) + "\n")
    print("wrote %d entries to %s" % (len(out), name))
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
