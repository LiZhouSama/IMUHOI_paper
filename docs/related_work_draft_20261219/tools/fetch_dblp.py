#!/usr/bin/env python
"""Fetch the DBLP record of every entry of a .bib file through the DBLP SPARQL endpoint and compare.

The DBLP web pages and the search API sit behind a bot wall; https://sparql.dblp.org/sparql does not.
Lookup order per entry: DOI (DBLP stores DOIs in upper case), then exact title.
Records are cached in bib_raw/<key>.dblp.json; the comparison is printed.

    python tools/fetch_dblp.py [--bib ref.bib] [--refresh]
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "bib_raw")
sys.path.insert(0, HERE)
from bibtools import parse_bib, norm_title, family_names  # noqa: E402

ENDPOINT = "https://sparql.dblp.org/sparql"
UA = "bib-check/1.0"
FIELDS = """
  ?pub dblp:title ?title .
  OPTIONAL { ?pub dblp:yearOfPublication ?year }
  OPTIONAL { ?pub dblp:pagination ?pages }
  OPTIONAL { ?pub dblp:publishedIn ?venue }
  OPTIONAL { ?pub dblp:publishedInJournalVolume ?vol }
  OPTIONAL { ?pub dblp:publishedInJournalVolumeIssue ?issue }
  OPTIONAL { ?pub dblp:doi ?doi }
  OPTIONAL { ?pub dblp:hasSignature ?s . ?s dblp:signatureOrdinal ?ord ; dblp:signatureDblpName ?name }
"""


def sparql(query, timeout=90):
    data = urllib.parse.urlencode({"query": query}).encode()
    req = urllib.request.Request(ENDPOINT, data=data, headers={
        "User-Agent": UA, "Accept": "application/sparql-results+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["results"]["bindings"]


def collect(rows):
    """Group SPARQL rows into one record per publication URI."""
    recs = {}
    for b in rows:
        pub = b["pub"]["value"]
        r = recs.setdefault(pub, {"pub": pub, "authors": {}})
        for k in ("title", "year", "pages", "venue", "vol", "issue", "doi"):
            if k in b:
                r[k] = b[k]["value"]
        if "ord" in b and "name" in b:
            r["authors"][int(b["ord"]["value"])] = b["name"]["value"]
    out = []
    for r in recs.values():
        r["authors"] = [r["authors"][i] for i in sorted(r["authors"])]
        out.append(r)
    return out


def detex(s):
    s = re.sub(r"\\[\"'`^~=.]\{?([A-Za-z])\}?", r"\1", s or "")
    s = s.replace("---", "-").replace("--", "-").replace("\\&", "&")
    s = re.sub(r"\$\^\{?(\w+)\}?\$", r"\1", s)
    return re.sub(r"[{}\\]", "", s)


def lookup(fields):
    doi = (fields.get("doi") or "").strip()
    if doi:
        for d in dict.fromkeys([doi.upper(), doi, doi.lower()]):
            q = "PREFIX dblp: <https://dblp.org/rdf/schema#>\nSELECT * WHERE {\n  ?pub dblp:doi <https://doi.org/%s> .%s}" % (d, FIELDS)
            recs = collect(sparql(q))
            if recs:
                return recs, "doi"
    title = detex(fields.get("title", "")).strip()
    for t in dict.fromkeys([title + ".", title]):
        lit = t.replace("\\", "\\\\").replace('"', '\\"')
        q = "PREFIX dblp: <https://dblp.org/rdf/schema#>\nSELECT * WHERE {\n  ?pub dblp:title \"%s\" .%s}" % (lit, FIELDS)
        recs = collect(sparql(q))
        if recs:
            return recs, "title"
    return [], None


def strip_num(name):
    return re.sub(r"\s+\d{4}$", "", name)


COMB = {'"': "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", "=": "\u0304", ".": "\u0307",
        "c": "\u0327", "v": "\u030c", "u": "\u0306", "H": "\u030b", "k": "\u0328", "r": "\u030a"}


def tex2uni(s):
    """LaTeX accent commands -> Unicode, so that names compare with their accents."""
    s = re.sub(r"\\([\"'`^~=.])\s*\{?\\?([A-Za-z])\}?",
               lambda m: unicodedata.normalize("NFC", m.group(2) + COMB[m.group(1)]), s)
    s = re.sub(r"\\([cvuHkr])\s*\{([A-Za-z])\}",
               lambda m: unicodedata.normalize("NFC", m.group(2) + COMB[m.group(1)]), s)
    for x, y in ((r"\o", "\u00f8"), (r"\O", "\u00d8"), (r"\ss", "\u00df"), (r"\aa", "\u00e5"), (r"\AA", "\u00c5"),
                 (r"\l", "\u0142"), (r"\L", "\u0141"), (r"\ae", "\u00e6"), (r"\i", "i")):
        s = re.sub(re.escape(x) + r"(?![A-Za-z])\s*", y, s)
    return re.sub(r"[{}]", "", s)


def name_key(s):
    return re.sub(r"\s+", " ", re.sub(r"[.\-\u2010]", " ", unicodedata.normalize("NFC", s).lower())).strip()


def no_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def compare_name(bib_author, dblp_name):
    """None when equal, else ACCENT / GIVEN-FORM (same family, other form of the given names) / NAME."""
    fam, giv = [x.strip() for x in bib_author.split(",", 1)] if "," in bib_author else (bib_author, "")
    mine, theirs = name_key(tex2uni(giv + " " + fam)), name_key(dblp_name)
    if mine == theirs:
        return None
    if no_accents(mine) == no_accents(theirs):
        return "ACCENT"
    mt, tt = mine.split(), theirs.split()
    if mt and tt and no_accents(mt[-1]) == no_accents(tt[-1]) and mt[0][0] == tt[0][0]:
        return "GIVEN-FORM"
    return "NAME"


def to_family_given(name):
    """DBLP prints 'Given Middle Family'; return ('family', 'given') with a best-effort split."""
    parts = strip_num(name).split()
    return parts[-1], " ".join(parts[:-1])


def fam_seq_bib(author_field):
    return family_names(author_field)


def initials(given):
    return "".join(t[0].lower() for t in re.split(r"[\s.\-]+", detex(given)) if t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bib", default=os.path.join(ROOT, "ref.bib"))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    entries = parse_bib(open(args.bib, encoding="utf-8").read())
    found = missing = 0
    diffs = []
    for etype, key, f in entries:
        cache = os.path.join(RAW, key + ".dblp.json")
        if os.path.exists(cache) and not args.refresh:
            payload = json.load(open(cache, encoding="utf-8"))
        else:
            try:
                recs, how = lookup(f)
            except Exception as e:  # network or endpoint error: report, do not cache
                print("%-45s ERROR %s" % (key, e))
                continue
            payload = {"how": how, "records": recs}
            json.dump(payload, open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            time.sleep(0.4)
        # drop arXiv (CoRR) twins when a published record exists
        recs = [r for r in payload["records"] if r.get("venue") != "CoRR"] or payload["records"]
        if not recs:
            missing += 1
            print("%-45s not in DBLP (by DOI or exact title)" % key)
            continue
        found += 1
        r = recs[0]
        d = []
        if norm_title(detex(f.get("title", ""))) != norm_title(r.get("title", "").rstrip(".")):
            d.append("title: %s | %s" % (detex(f.get("title", "")), r.get("title")))
        bib_auth = [a.strip() for a in re.split(r"\s+and\s+", f.get("author", "")) if a.strip()]
        bib_fam = fam_seq_bib(f.get("author", ""))
        dblp_names = [strip_num(n) for n in r["authors"]]
        if len(bib_auth) != len(dblp_names):
            d.append("author count: %d | %d (%s)" % (len(bib_auth), len(dblp_names), "; ".join(dblp_names)))
        else:
            for a, n in zip(bib_auth, dblp_names):
                kind = compare_name(a, n)
                if kind:
                    d.append("author [%s]: %s | %s" % (kind, tex2uni(a), n))
        if r.get("year") and f.get("year") and r["year"] != f["year"]:
            d.append("year: %s | %s" % (f["year"], r["year"]))
        bp = re.sub(r"[^0-9]+", "-", f.get("pages", "")).strip("-")
        dp = re.sub(r"[^0-9:]+", "-", r.get("pages", "")).strip("-")
        if dp and bp != dp:
            d.append("pages: %s | %s" % (f.get("pages", "(none)"), r.get("pages")))
        if r.get("vol") and f.get("volume") and r["vol"] != f["volume"]:
            d.append("volume: %s | %s" % (f["volume"], r["vol"]))
        if r.get("issue") and f.get("number") and r["issue"] != f["number"]:
            d.append("number: %s | %s" % (f["number"], r["issue"]))
        tag = "DBLP[%s] %s" % (payload["how"], r["pub"].replace("https://dblp.org/rec/", ""))
        if d:
            diffs.append((key, tag, d))
        else:
            print("%-45s ok   %s  (%s %s)" % (key, tag, r.get("venue"), r.get("year")))
    print("\n== differences (ref.bib | DBLP) ==")
    for key, tag, d in diffs:
        print("%s   %s" % (key, tag))
        for x in d:
            print("    " + x)
    print("\nfound in DBLP: %d   not found: %d   with differences: %d" % (found, missing, len(diffs)))


if __name__ == "__main__":
    sys.exit(main())
