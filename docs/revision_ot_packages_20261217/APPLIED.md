# 已生效

第 3 版于 2026-12-18 01:10:45 应用到 `latex/` 。应用前的文件备份在 `docs/backup/latex_before_ot_packages_20261218T011045/` 。

| 文件 | 应用前 sha256 前 12 位 | 应用后 |
|---|---|---|
| `latex/sec/Introduction.tex` | `315af6b37884` | `f222909c1db9` |
| `latex/sec/method.tex` | `1051cb8a3eff` | `54b9872355bb` |
| `latex/sec/experiments.tex` | `143764b591ba` | `1934ee21c11d` |
| `docs/paper_tables_protocol_registry.md` | `4a5866a0a357` | `43ab302d9867` |

应用以后 `build_draft.py` 不能再跑（替换的原文已经不在稿件里），这是预期的。要回退，把备份目录里的文件拷回原处即可。

## 之后的符号审计（2026-12-18 01:27 起）

生效后对正式稿做了一次符号与公式自洽性审计，又改了 12 处（ `latex/sec/method.tex` 9 处、 `latex/sec/experiments.tex` 3 处），逐条对照见 `SYMBOL_AUDIT_20261218.md` 。审计前的状态（即上表“应用后”）备份在 `docs/backup/latex_before_symbol_audit_20261218T012723/` 。

| 文件 | 审计前 | 审计后 |
|---|---|---|
| `latex/sec/method.tex` | `54b9872355bb` | `1ad7096e251b` |
| `latex/sec/experiments.tex` | `1934ee21c11d` | `4775f4f363dc` |

## 精修符号改名与总览图（2026-12-18 01:56 起）

按你的指示把精修的 `u_{xz,t}` / `\delta c_{xz,t}` 改为 `\Delta r_{xz,t}` / `\delta r_{xz,t}` （ `latex/sec/method.tex` 5 行），并在 Figma 里把总览图的 `cl` 上标与 “Closed-loop” 字样改成与正文一致，导出后替换了 `latex/Figures/pipeline.pdf` 。逐条对照见 `SYMBOL_AUDIT_20261218.md` 的 E 节。改前备份在 `docs/backup/latex_before_refine_rename_and_pipeline_20261218T015606/` 。

| 文件 | 修改前 | 修改后 |
|---|---|---|
| `latex/sec/method.tex` | `1ad7096e251b` | `53f29820269d` |
| `latex/Figures/pipeline.pdf` | `4079ddab67c7` | `5ed2fa75a278` |
