#!/usr/bin/env python3
"""Place the full-width floats of Sec. 5 (Experiments) of docs/latex.tex inside the text and check where they land.

Full-width floats (figure*, table*) of a two-column IEEEtran page can only go to the top of a page, and at the
earliest to the page AFTER the one on which LaTeX reads them.  A float therefore lands on the page of its first
citation only if its source sits in text that is typeset one page earlier.  This script moves every float block of
the section to the source position named in a plan, compiles a pdfLaTeX copy, and reports for every float the page
on which it lands, the page of its first citation in the section, and the difference (0 = same page, +1 = next page).

    python scripts/paper_layout/place_floats.py scripts/paper_layout/plan_times_20261129.json            # dry run
    python scripts/paper_layout/place_floats.py scripts/paper_layout/plan_times_20261129.json --apply    # write docs/latex.tex
    options: --tex PATH (default docs/latex.tex)   --build-dir DIR (default /tmp/imuhoi_paper_build)

Plan (JSON): {"defs_anchor": "...", "stretch_before": ["...", ...],
              "floats": [[label, anchor, spec, note], ...]}
  anchor   beginning of a source line of the section text; the float block is inserted before this line (blocks that
           share an anchor keep the order of the plan).  Float blocks are found wherever they currently are.
  spec     float specifier written into the block ("t", "tp", ...); null keeps the block's own.
  note     free text for the comment line written above the block.
  defs_anchor      where the column-type definitions used by the tables (\\cw, \\mw, C, L) go (before the first table).
  stretch_before   headings that get "\\vspace{0pt plus 3\\baselineskip}" in front: a column that cannot take the
                   heading then ends early instead of opening a gap between two paragraphs (IEEEtran sets the
                   columns flush at the bottom).

Build: pdfLaTeX with the IEEE fonts (Times), which is what the final paper uses.  The build copy disables
fontspec / xeCJK (XeLaTeX only) and stmaryrd if it is not installed.  IEEEtran.cls and algorithm2e.sty must be in
BUILD_DIR/texdl (download them from CTAN) and the figure PDFs in BUILD_DIR/Figures (copy them from the experiment
folders).  The positions depend on every line break before them: re-run after the text changes, and after
switching the compiler (XeLaTeX with fontspec falls back to Latin Modern and breaks lines differently).
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTE = "% [float placement] "
STRETCH = "\\vspace{0pt plus 3\\baselineskip}% [float placement] lets a column end early before this heading"
BEGIN = re.compile(r"\\begin\{(table|figure)\*\}")
END = re.compile(r"\\end\{(table|figure)\*\}")
DEF = re.compile(r"\\(newcommand\{\\(cw|mw)\}|newcolumntype\{[CL]\})")


def split_section(tex):
    i0 = tex.index("\\section{Experiments}")
    i1 = tex.index("\\bibliography{ref}")
    return tex[:i0], tex[i0:i1], tex[i1:]


def extract(section):
    """-> remaining text lines, definition lines, {label: block lines} (blocks in source order)."""
    lines = section.split("\n")
    text, defs, blocks, order = [], [], {}, []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(STRETCH[:30]):          # old stretch lines are regenerated from the plan
            i += 1
            continue
        if DEF.match(line):
            while text and text[-1].startswith("%") and "column widths" in text[-1]:
                defs.append(text.pop())
            defs.append(line)
            i += 1
            continue
        if BEGIN.match(line):
            head = []
            while text and text[-1].startswith("%"):
                head.insert(0, text.pop())
            head = [h for h in head if not h.startswith(NOTE)]
            j = i
            while not END.match(lines[j]):
                j += 1
            block = head + lines[i:j + 1]
            label = re.search(r"\\label\{((?:tab|fig):[^}]*)\}", "\n".join(block)).group(1)
            blocks[label] = block
            order.append(label)
            i = j + 1
            continue
        text.append(line)
        i += 1
    # collapse the blank lines that the removed blocks leave behind
    out = []
    for line in text:
        if not line.strip() and out and not out[-1].strip():
            continue
        out.append(line)
    return out, defs, blocks, order


def insert_before(lines, anchor, new_lines):
    hits = [i for i, l in enumerate(lines) if l.startswith(anchor)]
    if len(hits) != 1:
        raise SystemExit(f"anchor matches {len(hits)} lines: {anchor[:70]!r}")
    return lines[:hits[0]] + new_lines + lines[hits[0]:]


def compose(tex, plan, mark=False):
    pre, section, post = split_section(tex)
    text, defs, blocks, order = extract(section)
    planned = [f[0] for f in plan["floats"]]
    if sorted(planned) != sorted(order):
        raise SystemExit(f"plan/labels mismatch: not in plan {set(order) - set(planned)}, unknown {set(planned) - set(order)}")
    if mark:  # build copy only: record the page of the first citation in the section text
        joined = "\n".join(text)
        for label in order:
            key = "\\ref{%s}" % label
            j = joined.find(key)
            if j < 0:
                raise SystemExit(f"{label} is not cited in the section text")
            joined = joined[:j + len(key)] + "\\label{cite:%s}" % label + joined[j + len(key):]
        text = joined.split("\n")
    for anchor in plan.get("stretch_before", []):
        text = insert_before(text, anchor, [STRETCH])
    if defs:
        text = insert_before(text, plan["defs_anchor"], defs + [""])
    for entry in plan["floats"]:
        label, anchor, spec = entry[0], entry[1], entry[2]
        note = entry[3] if len(entry) > 3 and entry[3] else ""
        block = list(blocks[label])
        if spec:
            k = next(i for i, l in enumerate(block) if BEGIN.match(l))
            block[k] = re.sub(r"(\\begin\{(?:table|figure)\*\})(\[[^\]]*\])?", lambda m: m.group(1) + "[" + spec + "]", block[k])
        if note:
            block = [NOTE + note] + block
        text = insert_before(text, anchor, block + [""])
    return pre + "\n".join(text).rstrip("\n") + "\n\n\n" + post, [f[0] for f in plan["floats"]]


def build(tex, build_dir):
    build_dir.mkdir(parents=True, exist_ok=True)
    have_stmaryrd = subprocess.run(["kpsewhich", "stmaryrd.sty"], capture_output=True, text=True).stdout.strip()
    src = re.sub(r"(?m)^(\s*)\\setCJKmainfont", r"\1% \\setCJKmainfont", tex)
    src = re.sub(r"(?m)^(\s*)\\usepackage\{(fontspec|xeCJK)\}", r"\1% \\usepackage{\2}", src)
    if not have_stmaryrd:
        src = re.sub(r"(?m)^(\s*)\\usepackage\{stmaryrd\}", r"\1% \\usepackage{stmaryrd}", src)
    hook = ("\\usepackage{etoolbox}\\makeatletter\\apptocmd{\\@endfloatbox}{\\typeout{FLOATHT \\the\\ht\\@currbox}}{}{}"
            "\\makeatother\n\\begin{document}\\typeout{TEXTHEIGHT \\the\\textheight}")
    src = re.sub(r"(?m)^\s*\\begin\{document\}", lambda m: hook, src, count=1)
    (build_dir / "main.tex").write_text(src, encoding="utf-8")
    for f in ("main.aux", "main.out"):
        if (build_dir / f).exists():
            (build_dir / f).unlink()
    env = dict(os.environ, TEXINPUTS=f"{build_dir / 'texdl'}:")
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=build_dir,
                           capture_output=True, text=True, env=env, errors="replace")
        if r.returncode != 0:
            print("\n".join(l for l in r.stdout.split("\n") if l.startswith("!") or l.startswith("l."))[:2000])
            raise SystemExit("pdflatex failed (see %s/main.log)" % build_dir)
    log = (build_dir / "main.log").read_text(errors="replace")
    pages = re.search(r"Output written on main.pdf \((\d+) pages", log).group(1)
    print(f"{pages} pages; undefined references {len(re.findall('Reference .* undefined', log))}; "
          f"overfull boxes {log.count('Overfull')}; underfull columns {len(re.findall('Underfull .vbox', log))}")


def report(plan, labels_in_order, build_dir):
    aux = (build_dir / "main.aux").read_text(errors="replace")
    lab = {m.group(1): (m.group(2), int(m.group(3))) for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{(\d+)\}", aux)}
    log = (build_dir / "main.log").read_text(errors="replace")
    heights = [float(x) for x in re.findall(r"FLOATHT ([0-9.]+)pt", log)][-len(labels_in_order):]
    textheight = float(re.search(r"TEXTHEIGHT ([0-9.]+)pt", log).group(1))
    rows = [(l, lab[l][0], lab[l][1], lab["cite:" + l][1], h) for l, h in zip(labels_in_order, heights)]
    print(f"{'float':26s} {'no':>3s} {'page':>4s} {'cited':>5s} {'delta':>5s} {'height':>7s}")
    for l, num, page, cpage, h in rows:
        d = page - cpage
        print(f"{l:26s} {num:>3s} {page:4d} {cpage:5d} {d:+5d} {h:7.1f}" + ("" if d in (0, 1) else "   <<<"))
    secs = sorted((v[1], k, v[0]) for k, v in lab.items() if k.startswith("sec:exp") or k == "sec:backbone_context")
    print()
    for p in range(lab["sec:experiments"][1], max(r[2] for r in rows) + 1):
        fl = [r for r in rows if r[2] == p]
        tot = sum(r[4] for r in fl) + 10.2 * max(len(fl) - 1, 0)
        print(f"p{p:2d}: floats {tot:4.0f} pt ({tot / textheight:4.0%})  {', '.join(r[0].split(':')[1] for r in fl):55s}"
              f" | starts {' '.join(num for pg, k, num in secs if pg == p)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--tex", default=str(REPO / "docs/latex.tex"))
    ap.add_argument("--build-dir", default="/tmp/imuhoi_paper_build")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    tex = Path(args.tex).read_text(encoding="utf-8")
    marked, labels = compose(tex, plan, mark=True)
    build(marked, Path(args.build_dir))
    report(plan, labels, Path(args.build_dir))
    if args.apply:
        final, _ = compose(tex, plan)
        with open(args.tex, "w", encoding="utf-8", newline="\n") as f:
            f.write(final)
        print("written:", args.tex)


if __name__ == "__main__":
    main()
