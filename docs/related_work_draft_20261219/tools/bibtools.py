"""Small BibTeX helpers shared by build_bib.py and check_bib.py (standard library only)."""
import re
import unicodedata
from collections import OrderedDict


def parse_bib(text):
    """Tolerant parser: returns a list of (entry_type, key, OrderedDict(field -> value))."""
    entries = []
    i, n = 0, len(text)
    while True:
        m = re.search(r"@([A-Za-z]+)\s*\{", text[i:])
        if not m:
            break
        etype = m.group(1).lower()
        j = i + m.end()
        if etype in ("string", "comment", "preamble"):
            depth = 1
            while j < n and depth:
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                j += 1
            i = j
            continue
        k = text.index(",", j)
        key = text[j:k].strip()
        j = k + 1
        fields = OrderedDict()
        while j < n:
            while j < n and text[j] in " \t\r\n,":
                j += 1
            if j >= n or text[j] == "}":
                j += 1
                break
            m2 = re.match(r"([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*", text[j:])
            if not m2:
                raise ValueError("cannot parse field in entry %s near: %r" % (key, text[j:j + 40]))
            name = m2.group(1).lower()
            j += m2.end()
            if text[j] == "{":
                depth, s = 1, j + 1
                j += 1
                while j < n and depth:
                    depth += {"{": 1, "}": -1}.get(text[j], 0)
                    j += 1
                val = text[s:j - 1]
            elif text[j] == '"':
                s = j + 1
                j = text.index('"', s) + 1
                val = text[s:j - 1]
            else:
                m3 = re.match(r"[^,}\s]+", text[j:])
                val = m3.group(0)
                j += m3.end()
            fields[name] = " ".join(val.split())
        entries.append((etype, key, fields))
        i = j
    return entries


_ACCENTS = {"\u0301": "'", "\u0300": "`", "\u0302": "^", "\u0308": '"', "\u0303": "~", "\u030c": "v ", "\u0327": "c "}
_SPECIAL = {"\u2013": "--", "\u2014": "---", "\u2019": "'", "\u2018": "`", "\u201c": "``", "\u201d": "''",
            "\u00df": "{\\ss}", "\u00f8": "{\\o}", "\u00d8": "{\\O}", "\u0142": "{\\l}", "\u00e6": "{\\ae}",
            "\u00a0": " ", "\u2010": "-", "\u2011": "-", "\u00e5": "{\\aa}", "\u00c5": "{\\AA}"}


def latexify(s):
    """Replace non-ASCII characters by LaTeX commands (accented Latin letters, dashes, quotes)."""
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append(ch)
        elif ch in _SPECIAL:
            out.append(_SPECIAL[ch])
        else:
            d = unicodedata.normalize("NFD", ch)
            if len(d) == 2 and d[1] in _ACCENTS and ord(d[0]) < 128:
                base = {"i": "\\i", "j": "\\j"}.get(d[0], d[0]) if d[1] != "\u0327" else d[0]
                out.append("{\\%s%s}" % (_ACCENTS[d[1]], base))
            else:
                raise ValueError("no LaTeX mapping for character %r (U+%04X) in %r" % (ch, ord(ch), s))
    return "".join(out)


def norm_title(s):
    s = re.sub(r"&amp;|\\?&", " and ", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s)
    s = re.sub(r"[{}$^]", "", s)
    s = unicodedata.normalize("NFKD", s).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def split_authors(s):
    return [a.strip() for a in re.split(r"\s+and\s+", s.strip()) if a.strip()]


_PARTICLES = {"von", "van", "de", "der", "den", "del", "della", "di", "da", "le", "la"}


def family_names(s):
    """Family names of an author field ('Last, First and ...' or 'First Last and ...').

    Accents, particles (von, van, de, ...) and case are dropped, so that 'von Marcard, T.' and
    'Timo von Marcard' compare equal.
    """
    out = []
    for a in split_authors(s):
        a = re.sub(r"\\[a-zA-Z]+\s*|[{}\\'\"`^~]", "", a)
        fam = a.split(",")[0] if "," in a else a.split()[-1]
        fam = " ".join(t for t in fam.split() if t.lower() not in _PARTICLES) or fam
        fam = unicodedata.normalize("NFKD", fam).encode("ascii", "ignore").decode()
        out.append(re.sub(r"[^a-z]", "", fam.lower()))
    return out


def _needs_braces(part):
    """True for a word part that sentence-casing would damage: an inner capital (IMUs, TransPose) or 3D."""
    core = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", part)
    if not core:
        return False
    return bool(re.search(r"[A-Z]", core[1:])) or bool(re.match(r"\d+[A-Z]", core))


def protect_title(title, extra=()):
    """Wrap the parts of a title that BibTeX's sentence-casing would damage in braces.

    Acronyms, CamelCase names and 3D-like tokens are protected; ordinary capitalised words are left to the
    style file. In a hyphenated token only the acronym parts are protected (LSTM-Based -> {LSTM}-Based), except
    for a name in front of a colon, which is kept as printed (HMD-Poser: -> {HMD-Poser}:).
    """
    extra = set(extra)
    out = []
    for w in title.split(" "):
        if not w or "{" in w or "}" in w or "$" in w or "\\" in w:
            out.append(w)
            continue
        pre, core, post = re.match(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$", w).groups()
        if not core:
            out.append(w)
            continue
        if core in extra:
            out.append("%s{%s}%s" % (pre, core, post))
            continue
        parts = re.split(r"([-/])", core)
        flags = [p not in ("-", "/", "") and (_needs_braces(p) or p in extra) for p in parts]
        if not any(flags):
            out.append(w)
            continue
        if len(parts) == 1 or post.startswith(":"):
            out.append("%s{%s}%s" % (pre, core, post))
            continue
        new = []
        for p, fl in zip(parts, flags):
            new.append("{%s}" % p if fl or re.fullmatch(r"[A-Z]", p) else p)
        out.append(pre + "".join(new) + post)
    return " ".join(out)


FIELD_ORDER = ["author", "title", "journal", "booktitle", "institution", "volume", "number", "pages", "year",
               "publisher", "note", "doi"]


def to_bibtex(etype, key, fields):
    lines = ["@%s{%s," % (etype, key)]
    names = [f for f in FIELD_ORDER if f in fields] + [f for f in fields if f not in FIELD_ORDER]
    for f in names:
        lines.append("  %-9s = {%s}," % (f, fields[f]))
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)
