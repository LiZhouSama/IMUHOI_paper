# -*- coding: utf-8 -*-
"""Apply the draft revision (version 3) to a copy of latex/ and write the before/after list.

    python docs/revision_ot_packages_20261217/build_draft.py

Reads   latex/main.tex, latex/sec/{Introduction,method,experiments}.tex   (never written)
Writes  draft/         clean revised sources
        draft_marked/  same text, every changed span coloured (for reading the PDF)
        CHANGES.md     location-by-location before/after list
                       (changes_head.md + generated section A + changes_tail.md)

Every edit must match the current manuscript exactly once, so the script fails loudly if latex/ has moved on.
In the hand-written parts, <<L:file|needle>> is replaced by the number of the only line of latex/<file> that
contains the needle, so that every cited line number is checked against the current manuscript.
A file name starting with "@" is taken relative to the repository root instead of latex/.
"""
import hashlib
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(REPO, "latex")
sys.path.insert(0, HERE)
from edits import EDITS, SEC34_START, SEC34_END  # noqa: E402

FILES = ["main.tex", "sec/Introduction.tex", "sec/method.tex", "sec/experiments.tex"]
MARK_OPEN, MARK_CLOSE = "{\\color{revcolor}", "}"
BLOCK_OPEN, BLOCK_CLOSE = "\\begingroup\\color{revcolor}\n", "\\endgroup\n"


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def line_of(text, idx):
    return text.count("\n", 0, idx) + 1


def resolve_line_refs(text, sources, records=()):
    """Replace <<L:file|needle>> by the line number of the unique line of `file` containing `needle`,
    and <<E:id>> by the line number of the sentence-level edit `id`."""
    by_id = {r["id"]: r["line"] for r in records}
    text = re.sub(r"<<E:([A-Z]-\d+)>>", lambda m: str(by_id[m.group(1)]), text)

    def repl(m):
        f, needle = m.group(1), m.group(2)
        if f.startswith("@") and f not in sources:  # any other file of the repository
            sources[f] = read(os.path.join(REPO, f[1:]))
        hits = [k for k, l in enumerate(sources[f].split("\n"), 1) if needle in l]
        if len(hits) != 1:
            raise SystemExit(f"line reference <<L:{f}|{needle}>>: expected one line, found {hits}")
        return str(hits[0])
    return re.sub(r"<<L:([^|>]+)\|(.+?)>>", repl, text)


def main():
    orig = {f: read(os.path.join(SRC, f)) for f in FILES}
    clean = dict(orig)
    marked = dict(orig)
    records = []

    # ---- Section 3.4 block ------------------------------------------------------------------
    m = "sec/method.tex"
    new34 = read(os.path.join(HERE, "new", "sec34.tex"))
    assert orig[m].count(SEC34_START) == 1 and orig[m].count(SEC34_END) == 1
    i0, i1 = orig[m].index(SEC34_START), orig[m].index(SEC34_END)
    assert i0 < i1
    sec34_lines = (line_of(orig[m], i0), line_of(orig[m], i1) - 1)
    clean[m] = orig[m][:i0] + new34 + orig[m][i1:]
    marked[m] = orig[m][:i0] + BLOCK_OPEN + new34 + BLOCK_CLOSE + orig[m][i1:]

    # ---- sentence-level edits ---------------------------------------------------------------
    for e in EDITS:
        f = e["file"]
        n = clean[f].count(e["old"])
        if n != 1:
            raise SystemExit(f"[{e['id']}] expected exactly one match in {f}, found {n}")
        # original line number: locate the first line of the old text in the untouched file
        first_line = e["old"].split("\n")[0]
        cands = [k for k, l in enumerate(orig[f].split("\n"), 1) if first_line in l]
        if e["id"] == "E-6":  # row label: the stand-alone line of the table
            cands = [k for k, l in enumerate(orig[f].split("\n"), 1) if l.strip() == e["old"]]
        assert len(cands) == 1, (e["id"], cands)
        if "show_old" in e:  # display-only context must be consistent with the applied span
            assert orig[f].count(e["show_old"]) == 1 and e["old"] in e["show_old"], e["id"]
            assert e["show_old"].replace(e["old"], e["new"]) == e["show_new"], e["id"]
        records.append(dict(e, line=cands[0]))
        clean[f] = clean[f].replace(e["old"], e["new"])
        assert marked[f].count(e["old"]) == 1
        marked[f] = marked[f].replace(e["old"], MARK_OPEN + e["new"] + MARK_CLOSE)

    # ---- main.tex: untouched in the clean draft; the marked draft only defines the colour ------
    assert clean["main.tex"] == orig["main.tex"]
    marked["main.tex"] = orig["main.tex"].replace(
        "\\begin{document}", "\\definecolor{revcolor}{HTML}{0B5FB4}\n\\begin{document}")

    for name, texts in (("draft", clean), ("draft_marked", marked)):
        for f in FILES:
            write(os.path.join(HERE, name, f), texts[f])

    # ---- CHANGES.md -------------------------------------------------------------------------
    out = []
    out.append("# 修改对照（第 3 版）：二（两个包）与三（对会议版的三处表述）\n")
    out.append("草稿在 `docs/revision_ot_packages_20261217/draft/` ， `latex/` 没有改动。前两版存档在 "
               "`docs/revision_ot_packages_20261217/v1_20261217/` 和 "
               "`docs/revision_ot_packages_20261217/v2_20261218/` 。"
               "重新生成： `bash docs/revision_ot_packages_20261217/compile_draft.sh` "
               "（每条替换要求在当前稿件里恰好匹配一次，本文件里的行号也是对着当前稿件查出来的，稿件变了会直接报错）。\n")
    out.append("基准文件（生成时的 `latex/` ）：\n")
    out.append("| 文件 | 修改时间 | sha256 前 12 位 |\n|---|---|---|")
    for f in FILES:
        p = os.path.join(SRC, f)
        out.append(f"| `latex/{f}` | {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(p)))} | "
                   f"`{hashlib.sha256(orig[f].encode('utf-8')).hexdigest()[:12]}` |")
    out.append("")
    head = os.path.join(HERE, "changes_head.md")
    if os.path.exists(head):
        out.append(resolve_line_refs(read(head), dict(orig), records))
    out.append("## A. 逐句替换（已应用到草稿，九条都与第 2 版相同）\n")
    out.append("标题里的方括号表示这一条属于第二点（两个包）还是第三点（对会议版的表述）。\n")
    for r in records:
        out.append(f"### {r['id']}　[{r['topic']}]　`latex/{r['file']}:{r['line']}`　{r['title']}\n")
        out.append("原文：\n")
        out.append("```latex\n" + r.get("show_old", r["old"]) + "\n```\n")
        out.append("改为：\n")
        out.append("```latex\n" + r.get("show_new", r["new"]) + "\n```\n")
        out.append("理由：" + r["why"] + "\n")
    out.append("## B. 3.4 节整段重写\n")
    out.append(f"位置： `latex/sec/method.tex:{sec34_lines[0]}`–`{sec34_lines[1]}` ，"
               f"新文本： `docs/revision_ot_packages_20261217/new/sec34.tex` 。没有附录， `latex/main.tex` 不需要改。\n")
    tail = os.path.join(HERE, "changes_tail.md")
    if os.path.exists(tail):
        out.append(resolve_line_refs(read(tail), dict(orig), records))
    write(os.path.join(HERE, "CHANGES.md"), "\n".join(out) + "\n")

    print(f"Section 3.4 block: method.tex:{sec34_lines[0]}-{sec34_lines[1]} "
          f"({sec34_lines[1] - sec34_lines[0] + 1} lines -> {new34.count(chr(10))} lines)")
    for r in records:
        print(f"  {r['id']:4s} [{r['topic']}] {r['file']}:{r['line']}")
    print("wrote draft/, draft_marked/, CHANGES.md")


if __name__ == "__main__":
    main()
