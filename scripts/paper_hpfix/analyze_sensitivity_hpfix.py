#!/usr/bin/env python
"""Contact-sensitivity tables and figure (fig:contact_sensitivity) from the HP-fix batch.

Same analysis as scripts/paper_newfull/analyze_sensitivity.py (2026-11-13) on the re-evaluated runs
(runs/sens/<ds>_<cond>, exposed as <batch>/sens_view/<ds>_ours_<cond>.* by make_views.py).  All 140 runs are
local; each p00 replay equals the main-table IMUHOI++ run (checked by run_job.py).
Outputs go to <batch>/results/sensitivity; nothing under experiments/05 is touched.

    python scripts/paper_hpfix/make_views.py
    python scripts/paper_hpfix/analyze_sensitivity_hpfix.py [--plot]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/paper_newfull'))
import analyze_sensitivity as S  # noqa: E402

BATCH = ROOT / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
S.C, S.RUNS, S.OUT = BATCH, BATCH / 'sens_view', BATCH / 'results/sensitivity'


def main():
    S.wire()
    S.OUT.mkdir(parents=True, exist_ok=True)
    plot = '--plot' in sys.argv[1:]
    status = {ds: [n for n in S.conditions() if not S.verified(ds, n)] for ds in S.T.DATASETS}
    for ds, missing in status.items():
        print(f'{ds}: {28 - len(missing)}/28 conditions verified' + (f'; missing {",".join(missing)}' if missing else ''))
    ready = [ds for ds, missing in status.items() if not missing]
    if not ready:
        return 0
    sys.argv = [sys.argv[0], '--datasets', ','.join(ready)]
    S.T.main()
    # the shared table code describes the 2026-11-05 pipeline; restate the model and the provenance of these runs
    replacements = (
        ('与已发表的真实 VC 评估逐项一致。',
         '为本机对 seed-42 final 模型的重评（2026-11-18 HP 初值修复后），与主表评测逐值一致（各扰动条件在其通过核对后才运行）。'),
        ('IMUHOI++（VC-v5ar + OT-v2_armrot_biclose，各数据集的发表版检查点）',
         'IMUHOI++（VC-v5ar + OT-v2c_lg_static_biclose，seed 42 final 检查点，即论文主表的新 full）'),
        # uniform shifts and shrink / extend were not rerun for the new full (not in fig:contact_sensitivity)
        ('（5–30 帧）；缩短 K = 开始晚 K 帧且结束早 K 帧，延长 K = 开始早 K 帧且结束晚 K 帧（5–15 帧）。',
         '（5–30 帧）。'),
        ('- 表中不列整段平移（起止同移）和预测翻转（2026-11-07 起）；它们的数值仍在 `results_ours.json`，预测翻转见 `flicker_dose_response.pdf`。',
         '- 新 full 没有重跑整段平移（起止同移）和缩短 / 延长。预测翻转不列在表中，数值在 `results_ours.json`，曲线见 `contact_sensitivity_obj.pdf` / `contact_sensitivity_hoi.pdf`。'),
    )
    main_only = (('缩短 / 延长约等于对应的仅起始与仅结束之和，只在完整表（`paper_table_full.md`）中列出，区间也见完整表。',
                  '其余平移量和 2 / 10% 的翻转只在完整表（`paper_table_full.md`）中列出，区间也见完整表。'),)
    for name in ('paper_table_full.md', 'paper_table_main.md'):
        path = S.OUT / name
        text = path.read_text()
        for old, new in replacements + (main_only if name == 'paper_table_main.md' else ()):
            if old not in text:
                raise RuntimeError(f'{path}: sentence not found: {old}')
            text = text.replace(old, new)
        path.write_text(text)
    if plot:
        if len(ready) != len(S.T.DATASETS):
            raise SystemExit('figure needs all five datasets')
        S.P.main()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
