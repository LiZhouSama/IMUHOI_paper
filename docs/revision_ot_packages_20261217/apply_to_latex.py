# -*- coding: utf-8 -*-
"""Apply the draft revision (version 3) to the official manuscript under latex/.

    python docs/revision_ot_packages_20261217/apply_to_latex.py

Steps
  1. rebuild draft/ from the current latex/ (build_draft.py fails if an edit no longer matches exactly once)
  2. back up the files that will change to docs/backup/latex_before_ot_packages_<timestamp>/
  3. copy draft/sec/{Introduction,method,experiments}.tex over latex/sec/
  4. rename the Table 5 row in docs/paper_tables_protocol_registry.md (three mentions)

latex/main.tex and the figures are not touched. The script refuses to run twice.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TEX = ["sec/Introduction.tex", "sec/method.tex", "sec/experiments.tex"]
REGISTRY = os.path.join(REPO, "docs", "paper_tables_protocol_registry.md")
OLD_ROW, NEW_ROW = "w/o object-state mod.", "w/o state feedback & constraints"
REGISTRY_HITS = 3


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def main():
    marker = os.path.join(HERE, "APPLIED.md")
    if os.path.exists(marker):
        raise SystemExit("already applied (APPLIED.md exists)")

    before = {f: read(os.path.join(REPO, "latex", f)) for f in TEX}
    subprocess.run([sys.executable, os.path.join(HERE, "build_draft.py")], check=True)
    # the manuscript must not have moved while the draft was being rebuilt
    assert all(read(os.path.join(REPO, "latex", f)) == before[f] for f in TEX)
    after = {f: read(os.path.join(HERE, "draft", f)) for f in TEX}
    assert all(after[f] != before[f] for f in TEX)

    registry = read(REGISTRY)
    assert registry.count(OLD_ROW) == REGISTRY_HITS, registry.count(OLD_ROW)
    header_old = "#### 5.2 下半表学习消融行：`w/o object-state mod.`、`w/o adaptive fusion`、`IMU-HOI++`（全部统一为协议 P2）"
    assert registry.count(header_old) == 1
    header_renamed = header_old.replace(OLD_ROW, NEW_ROW)
    note = ("\n- **行名**：`w/o state feedback & constraints` 在 2026-12-18 之前名为 `w/o object-state mod.`"
            "（与 Sec. 3.4.2 标题对齐；规格、检查点和数值不变，规格与输出目录仍沿用 `wo_state` 命名）。")
    registry_new = registry.replace(OLD_ROW, NEW_ROW)
    assert registry_new.count(header_renamed) == 1
    registry_new = registry_new.replace(header_renamed, header_renamed + note)
    # the only remaining mention of the old name is the note just added
    assert registry_new.count(OLD_ROW) == 1

    stamp = time.strftime("%Y%m%dT%H%M%S")
    backup = os.path.join(REPO, "docs", "backup", f"latex_before_ot_packages_{stamp}")
    os.makedirs(os.path.join(backup, "sec"))
    for f in TEX:
        shutil.copy2(os.path.join(REPO, "latex", f), os.path.join(backup, f))
    shutil.copy2(REGISTRY, os.path.join(backup, os.path.basename(REGISTRY)))

    for f in TEX:
        write(os.path.join(REPO, "latex", f), after[f])
    write(REGISTRY, registry_new)

    lines = ["# 已生效", "",
             f"第 3 版于 {time.strftime('%Y-%m-%d %H:%M:%S')} 应用到 `latex/` 。"
             f"应用前的文件备份在 `docs/backup/latex_before_ot_packages_{stamp}/` 。", "",
             "| 文件 | 应用前 sha256 前 12 位 | 应用后 |", "|---|---|---|"]
    for f in TEX:
        lines.append(f"| `latex/{f}` | `{sha(before[f])}` | `{sha(after[f])}` |")
    lines.append(f"| `docs/paper_tables_protocol_registry.md` | `{sha(registry)}` | `{sha(registry_new)}` |")
    lines += ["", "应用以后 `build_draft.py` 不能再跑（替换的原文已经不在稿件里），这是预期的。"
                  "要回退，把备份目录里的文件拷回原处即可。", ""]
    write(marker, "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
