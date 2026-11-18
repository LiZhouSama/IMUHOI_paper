#!/usr/bin/env python3
"""Mechanical metrics for the Method-subsection drafts of the skill evaluation.

Usage: python metrics.py PACK.md OUT_DIR [--json out.json]
Reads every *.tex in OUT_DIR, prints one row per draft.
"""
import json
import re
import sys
from pathlib import Path

DEFENSIVE = [
    r"\balthough\b", r"\bit is worth noting\b", r"\bone might\b", r"\bnote that\b", r"\bnotably\b",
    r"\bimportantly\b", r"\bto address\b", r"\bwe argue\b", r"\badmittedly\b", r"\bit should be noted\b",
    r"\bnaturally\b", r"\bof course\b", r"\bclearly\b", r"\bobviously\b", r"\bunlike\b", r"\bnot merely\b",
    r"\bcrucially\b", r"\bnevertheless\b",
]
HEDGES = [r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bpossibly\b", r"\bpotentially\b", r"\bsomewhat\b",
          r"\bto some extent\b", r"\blikely\b", r"\bapproximately\b"]
BARE_THIS = re.compile(
    r"(?:^|(?<=[.!?]\s))(This|These)\s+(is|are|was|were|has|have|had|allows?|enables?|ensures?|makes?|means?|"
    r"lets?|gives?|yields?|forces?|removes?|prevents?|keeps?|provides?|separates?|turns?|reduces?|matters?|"
    r"implies|guarantees?|helps?|leads?|results?|avoids?|requires?|explains?|serves?|ties?|couples?|exposes?|"
    r"encourages?|captures?|follows?|decouples?|restricts?|limits?|frees?|supplies?|changes?)\b")
ALLOWED_CITES = {"imuhoi", "lin2017focal"}
ALLOWED_EXT_REFS = {"sec:overview", "eq:relrot", "sec:hp", "sec:ot", "sec:training", "sec:impl", "sec:exp_vc",
                    "fig:pipeline", "fig:vc"}
# Ubiquitous small integers that do not indicate invented content.
TRIVIAL_NUMBERS = {"0", "1", "2", "3", "4", "5", "6", "9", "10", "12", "15", "20"}


def strip_math(tex: str) -> str:
    tex = re.sub(r"(?m)^\s*%.*$", " ", tex)
    tex = re.sub(r"(?<!\\)%.*", " ", tex)
    tex = re.sub(r"(?s)\\begin\{(equation|align|gather|multline|eqnarray)\*?\}.*?\\end\{\1\*?\}", " MATH. ", tex)
    tex = re.sub(r"(?s)\\\[.*?\\\]", " MATH. ", tex)
    tex = re.sub(r"(?s)\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", tex)
    tex = re.sub(r"\$[^$]*\$", " X ", tex)
    return tex


def strip_commands(tex: str) -> str:
    tex = re.sub(r"\\(cite|ref|eqref|label|autoref|cref|Cref)\{[^}]*\}", " REF ", tex)
    tex = re.sub(r"\\(sub)*section\*?\{([^}]*)\}", r" \2. ", tex)
    tex = re.sub(r"\\(paragraph|textbf|emph|textit)\{([^}]*)\}", r" \2 ", tex)
    tex = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", tex)
    tex = tex.replace("~", " ").replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", tex)


def sentences(prose: str):
    protected = re.sub(r"\b(e\.g|i\.e|et al|cf|vs|Fig|Eq|Eqs|Sec|Secs|Tab|Alg|resp)\.",
                       lambda m: m.group(0).replace(".", "\x00"), prose)
    out = []
    for chunk in re.split(r"(?<=[.!?])\s+", protected):
        chunk = chunk.replace("\x00", ".").strip()
        if len(chunk.split()) >= 3:
            out.append(chunk)
    return out


def numbers_in(text: str):
    return set(re.findall(r"(?<![A-Za-z_\\])(\d+(?:\.\d+)?)", text))


def main():
    pack = Path(sys.argv[1]).read_text()
    out_dir = Path(sys.argv[2])
    pack_numbers = numbers_in(pack)
    rows = []
    for f in sorted(out_dir.glob("*.tex")):
        tex = f.read_text()
        prose = strip_commands(strip_math(tex))
        words = len(re.findall(r"[A-Za-z][A-Za-z\-']*", prose))
        sents = sentences(prose)
        lens = [len(s.split()) for s in sents]
        low = prose.lower()
        defensive = {p.strip(r"\b"): len(re.findall(p, low)) for p in DEFENSIVE}
        hedges = {p.strip(r"\b"): len(re.findall(p, low)) for p in HEDGES}
        cites = set()
        for group in re.findall(r"\\cite\{([^}]*)\}", tex):
            cites.update(k.strip() for k in group.split(","))
        labels = set(re.findall(r"\\label\{([^}]*)\}", tex))
        refs = set(re.findall(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]*)\}", tex))
        bad_refs = sorted(r for r in refs if r not in labels and r not in ALLOWED_EXT_REFS)
        tex_numbers = numbers_in(re.sub(r"\\(label|ref|eqref|cite)\{[^}]*\}", " ", tex))
        new_numbers = sorted(n for n in tex_numbers - pack_numbers if n not in TRIVIAL_NUMBERS)
        row = {
            "draft": f.stem,
            "prose_words": words,
            "sentences": len(sents),
            "mean_sent_len": round(sum(lens) / max(1, len(lens)), 1),
            "max_sent_len": max(lens) if lens else 0,
            "sent_over_35": sum(l > 35 for l in lens),
            "display_eqs": len(re.findall(r"\\begin\{(equation|align|gather|multline)\*?\}", tex))
            + len(re.findall(r"\\\[", tex)),
            "subsub_or_paragraph_heads": len(re.findall(r"\\subsubsection|\\paragraph\{|\\noindent\\textbf|\\textbf\{[^}]*\.\}", tex)),
            "figure": int(bool(re.search(r"\\begin\{figure", tex))),
            "defensive_total": sum(defensive.values()),
            "defensive": {k: v for k, v in defensive.items() if v},
            "hedges_total": sum(hedges.values()),
            "hedges": {k: v for k, v in hedges.items() if v},
            "can": len(re.findall(r"\bcan(not)?\b", low)),
            "bare_this": len(BARE_THIS.findall(prose)),
            "semicolons": prose.count(";"),
            "dashes": tex.count("---") + tex.count("\u2014"),
            "anticipat": len(re.findall(r"anticipat", low)),
            "cites": sorted(cites),
            "bad_cites": sorted(cites - ALLOWED_CITES),
            "bad_refs": bad_refs,
            "numbers_not_in_pack": new_numbers,
        }
        rows.append(row)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1))
    keys = ["draft", "prose_words", "sentences", "mean_sent_len", "max_sent_len", "sent_over_35", "display_eqs",
            "subsub_or_paragraph_heads", "figure", "defensive_total", "hedges_total", "can", "bare_this",
            "semicolons", "dashes", "anticipat"]
    print("\t".join(keys))
    for r in rows:
        print("\t".join(str(r[k]) for k in keys))
    print()
    for r in rows:
        print(r["draft"], "defensive:", r["defensive"], "hedges:", r["hedges"], "cites:", r["cites"],
              "bad_cites:", r["bad_cites"], "bad_refs:", r["bad_refs"], "new_numbers:", r["numbers_not_in_pack"])


if __name__ == "__main__":
    main()
