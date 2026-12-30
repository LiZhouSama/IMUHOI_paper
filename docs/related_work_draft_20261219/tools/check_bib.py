#!/usr/bin/env python
"""Format check of a .bib file and field-by-field comparison against the raw platform records in ../bib_raw/.

Every entry is compared with every raw record of the same work (matched by title, not by key), so the script
audits any bibliography, not only the one built by build_bib.py.

Usage: python check_bib.py [--bib FILE] [--quiet-style] [tex files that cite the entries ...]
"""
import argparse
import difflib
import glob
import html
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bibtools import family_names, norm_title, parse_bib, split_authors  # noqa: E402
from bib_config import FAMILY_SPLIT_REVIEWED, REVIEWED  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "bib_raw")
REQUIRED = {"article": ["author", "title", "journal", "year"],
            "inproceedings": ["author", "title", "booktitle", "year"],
            "techreport": ["author", "title", "institution", "year"]}


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def year_of(rec):
    return re.sub(r"\D", "", rec.get("year", ""))[:4]


def norm_pages(p):
    return re.sub(r"[^0-9]+", "-", p.replace("\u2013", "-")).strip("-")


def norm_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d.strip()).lower()


def _given(a):
    a = re.sub(r"\\[a-zA-Z]+\s*|[{}\\'\"`^~]", "", a)
    return (a.split(",", 1)[1] if "," in a else " ".join(a.split()[:-1])).strip()


def given_initials(author_field):
    """First letter of the given name of every author ('Last, First' or 'First Last')."""
    return [_given(a)[:1].lower() for a in split_authors(author_field)]


def has_full_given(author_field):
    return any(re.search(r"[A-Za-z]{2,}", _given(a)) for a in split_authors(author_field))


def name_tokens(author_field):
    """Per author, the sorted words of the whole name, whatever the given / family boundary."""
    out = []
    for a in split_authors(author_field):
        a = re.sub(r"\\[\"'`^~=.]\s*\{?\\?([A-Za-z])\}?", r"\1", a)
        a = "".join(c for c in unicodedata.normalize("NFD", a) if not unicodedata.combining(c))
        out.append(sorted(re.findall(r"[a-z]+", re.sub(r"[{}]", "", a).lower())))
    return out


def load_raw():
    recs = []
    for path in sorted(glob.glob(os.path.join(RAW, "*.bib"))):
        txt = read(path)
        if txt.startswith("__ERROR__") or "@" not in txt:
            continue
        try:
            ents = parse_bib(txt)
        except Exception:
            continue
        if ents:
            f = ents[0][2]
            for name in ("title", "author"):
                if name in f:
                    f[name] = " ".join(re.sub(r"<[^>]+>", "", html.unescape(f[name])).split())
            recs.append((os.path.basename(path), f, norm_title(f.get("title", ""))))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bib", default=os.path.join(ROOT, "ref.bib"))
    ap.add_argument("--quiet-style", action="store_true", help="skip the title-protection warnings")
    ap.add_argument("tex", nargs="*")
    args = ap.parse_args()

    entries = parse_bib(read(args.bib))
    raw = load_raw()
    errors, warnings, info, reviewed = [], [], [], []
    seen, by_doi, by_title = {}, {}, {}
    for etype, key, f in entries:
        if key in seen:
            errors.append("%s: duplicate key" % key)
        seen[key] = (etype, f)
        for name in REQUIRED.get(etype, []):
            if not f.get(name):
                errors.append("%s: missing field %s" % (key, name))
        if etype not in REQUIRED:
            errors.append("%s: unexpected entry type %s" % (key, etype))
        for name, val in f.items():
            if any(ord(c) > 127 for c in val):
                errors.append("%s: non-ASCII character in %s" % (key, name))
            if val.count("{") != val.count("}"):
                errors.append("%s: unbalanced braces in %s" % (key, name))
        for a in split_authors(f.get("author", "")):
            if a.count(",") != 1 or a.lower().strip() in ("others", "et al."):
                errors.append("%s: author not in 'Family, Given' form: %r" % (key, a))
        if not re.fullmatch(r"\d{4}", f.get("year", "")):
            errors.append("%s: bad year %r" % (key, f.get("year")))
        if "pages" in f and not re.fullmatch(r"\d+(--\d+)?", f["pages"]):
            errors.append("%s: bad pages %r" % (key, f["pages"]))
        if "doi" in f and not re.fullmatch(r"10\.\d{4,9}/\S+", f["doi"]):
            errors.append("%s: bad doi %r" % (key, f["doi"]))
        if etype != "techreport" and "pages" not in f and not f.get("journal", "").startswith("arXiv"):
            warnings.append("%s: no pages" % key)
        if not args.quiet_style:
            depth = 0
            for tok in re.split(r"(\s+)", f.get("title", "")):
                if depth == 0 and "{" not in tok:
                    for part in re.split(r"[-/]", re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok)):
                        if re.search(r"[A-Z]", part[1:]) or re.match(r"\d+[A-Z]", part):
                            warnings.append("%s: unprotected capital in title token %r" % (key, tok))
                            break
                depth += tok.count("{") - tok.count("}")
        if "doi" in f:
            by_doi.setdefault(norm_doi(f["doi"]), []).append(key)
        by_title.setdefault(norm_title(f.get("title", "")), []).append(key)
    for d, ks in by_doi.items():
        if len(ks) > 1:
            errors.append("same DOI under several keys: %s" % ks)
    for t, ks in by_title.items():
        if len(ks) > 1:
            warnings.append("same title under several keys (two versions of one work?): %s" % ks)

    # ---- comparison with every raw record of the same work (matched by title)
    for key, (etype, f) in seen.items():
        nt = norm_title(f.get("title", ""))
        compared, dois = 0, set()
        for name, r, rt in raw:
            sim = difflib.SequenceMatcher(None, rt, nt).ratio()
            if sim < 0.90:
                continue
            if name in REVIEWED.get(key, {}):
                reviewed.append("%s: %s not compared (%s)" % (key, name, REVIEWED[key][name]))
                continue
            compared += 1
            if rt != nt:
                warnings.append("%s: title wording differs from %s: %r" % (key, name, r.get("title")))
            fa, fb = family_names(f.get("author", "")), family_names(r.get("author", ""))
            ta, tb = name_tokens(f.get("author", "")), name_tokens(r.get("author", ""))
            # a reviewed boundary only excuses the authors whose family name differs, and only if the words of the name agree
            same_words = len(fa) == len(fb) == len(ta) == len(tb) and all(
                ta[i] == tb[i] for i in range(len(fa)) if fa[i] != fb[i])
            if fa != fb and key in FAMILY_SPLIT_REVIEWED and same_words:
                # same words per author, other boundary between given and family name: decided in bib_config
                reviewed.append("%s: family-name boundary differs from %s (%s)" % (key, name, FAMILY_SPLIT_REVIEWED[key]))
            elif fa != fb:
                errors.append("%s: author families differ from %s\n      bib: %s\n      raw: %s" % (key, name, fa, fb))
            else:
                ga, gb = given_initials(f["author"]), given_initials(r.get("author", ""))
                bad = [i for i, (x, y) in enumerate(zip(ga, gb)) if x and y and x != y]
                if bad:
                    errors.append("%s: given-name initials differ from %s at author positions %s" % (key, name, bad))
                if not has_full_given(f["author"]) and has_full_given(r.get("author", "")):
                    info.append("%s: initials only, %s has full given names" % (key, name))
            if year_of(r) and year_of(r) != f.get("year"):
                info.append("%s: year %s vs %s in %s" % (key, f.get("year"), year_of(r), name))
            if r.get("pages") and "pages" in f and norm_pages(r["pages"]) != norm_pages(f["pages"]):
                info.append("%s: pages %s vs %s in %s" % (key, f["pages"], r["pages"], name))
            for fld in ("volume", "number"):
                if r.get(fld) and f.get(fld) and r[fld] != f[fld]:
                    errors.append("%s: %s %s vs %s in %s" % (key, fld, f[fld], r[fld], name))
            if r.get("doi"):
                dois.add(norm_doi(r["doi"]))
        if compared == 0:
            errors.append("%s: no raw platform record to compare with" % key)
        elif "doi" in f and dois and norm_doi(f["doi"]) not in dois:
            errors.append("%s: doi %s is not the DOI of any matching platform record %s" % (key, f["doi"], sorted(dois)))

    # ---- citation coverage
    cited = {}
    for tex in args.tex:
        for m in re.finditer(r"\\cite\{([^}]*)\}", re.sub(r"(?m)(?<!\\)%.*$", "", read(tex))):
            for k in m.group(1).split(","):
                cited.setdefault(k.strip(), set()).add(os.path.basename(tex))
    if cited:
        for k in sorted(cited):
            if k not in seen:
                errors.append("cited but not in the bib: %s (%s)" % (k, ", ".join(sorted(cited[k]))))
        unused = [k for k in seen if k not in cited]
        if unused:
            warnings.append("entries not cited in the given tex files: %s" % ", ".join(unused))

    venues = {}
    for key, (etype, f) in seen.items():
        venues.setdefault(f.get("journal") or f.get("booktitle") or f.get("institution"), []).append(key)
    print("bib: %s   entries: %d   raw records indexed: %d" % (args.bib, len(seen), len(raw)))
    print("\n== venue strings ==")
    for v in sorted(venues, key=lambda s: s or ""):
        print("  %3d  %s" % (len(venues[v]), v))
    for title, items in (("ERRORS", errors), ("WARNINGS", warnings), ("INFO", info),
                         ("REVIEWED RECORD DISAGREEMENTS", reviewed)):
        print("\n== %s (%d) ==" % (title, len(items)))
        for it in items:
            print("  " + it)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
