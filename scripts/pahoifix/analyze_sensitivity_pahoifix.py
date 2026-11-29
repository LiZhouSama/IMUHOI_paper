#!/usr/bin/env python
"""fig:contact_sensitivity and the contact-sensitivity tables with the PAHOI runs of the PAHOI fix campaign.

Runs scripts/paper_hpfix/analyze_sensitivity_hpfix.py unchanged on a merged view: OMOMO / IMHD / BEHAVE / HODOME
from the HP-fix batch of the main tree (<batch>/sens_view), PAHOI from this campaign (evals/sens/pahoi_<cond>,
the runner's per-job log, and the verify_evals.py marker as the .done proof).

    python scripts/pahoifix/verify_evals.py
    python scripts/pahoifix/analyze_sensitivity_pahoifix.py [--plot]   # -> outputs/pahoifix_20261120/paper/sensitivity
    python scripts/pahoifix/analyze_sensitivity_pahoifix.py --self-test # PAHOI from the HP-fix batch as well; the text
                                                                         # outputs must equal the published ones
"""
from __future__ import annotations

import filecmp
import json
import os
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
MAIN = Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI')
BATCH = MAIN / 'outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118'
CAMP = WS / 'outputs/pahoifix_20261120'
sys.path.insert(0, str(WS / 'scripts/paper_hpfix'))
import analyze_sensitivity_hpfix as H  # noqa: E402

S = H.S
LOG_PATTERNS = (re.compile(r"\[A3\] events onset [-+]\d+ release [-+]\d+: (\d+) segments, (\d+) vanished"),
                re.compile(r"\[A3\] (?:prediction )?flicker [0-9.]+: flipped (\d+) of (\d+)"))


def link(target: Path, name: Path):
    if name.is_symlink() or name.exists():
        name.unlink()
    os.symlink(target, name)


def build_view(view: Path, self_test: bool):
    view.mkdir(parents=True, exist_ok=True)
    for old in view.iterdir():
        old.unlink()
    for src in sorted((BATCH / 'sens_view').iterdir()):
        if src.name.startswith('pahoi_') and not self_test:
            continue
        link(src.resolve(strict=True), view / src.name)
    if self_test:
        return []
    pending = []
    for cond in S.conditions():
        run = CAMP / 'evals/sens' / f'pahoi_{cond}'
        log = CAMP / 'local/state' / f'eval_sens__pahoi_{cond}.log'
        proof = CAMP / 'paper/verification' / f'sens__pahoi_{cond}.json'
        if not proof.is_file():
            pending.append(cond)
            continue
        if json.loads(proof.read_text()).get('passed') is not True:
            raise SystemExit(f'{proof}: verification failed')
        text = log.read_text()
        for pattern in LOG_PATTERNS:  # a retried job appends a second attempt: all of its counts must agree
            if len(set(pattern.findall(text))) > 1:
                raise SystemExit(f'{log}: attempts logged different counts {set(pattern.findall(text))}')
        stem = view / f'pahoi_ours_{cond}'
        link(run / 'eval.json', stem.with_suffix('.json'))
        link(run / 'records.json', stem.with_name(stem.name + '_records.json'))
        link(log, stem.with_suffix('.log'))
        link(proof, stem.with_suffix('.done'))
    return pending


def same_output(a: Path, b: Path) -> bool:
    """Byte-identical, except results_ours.json, whose per-run source paths name the view it was built from."""
    if a.name != 'results_ours.json':
        return filecmp.cmp(a, b, shallow=False)
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    for data in (x, y):
        for entry in data['datasets'].values():
            entry.pop('sources', None)
    return x == y


def main():
    self_test = '--self-test' in sys.argv[1:]
    plot = '--plot' in sys.argv[1:] or self_test
    tag = 'sensitivity_selftest' if self_test else 'sensitivity'
    view = CAMP / 'paper' / f'{tag}_view'
    S.C, S.RUNS, S.OUT = CAMP, view, CAMP / 'paper' / tag
    S.wire()  # restricts the condition list to the 28 conditions of the study (idempotent; H.main wires again)
    pending = build_view(view, self_test)
    if pending:
        print(f'pahoi pending: {",".join(pending)}')
    argv = sys.argv
    sys.argv = [argv[0]] + (['--plot'] if plot and not pending else [])
    rc = H.main()
    sys.argv = argv
    if self_test:
        published = BATCH / 'results/sensitivity'
        names = sorted(p.name for p in published.iterdir() if p.is_file() and p.suffix in ('.json', '.md', '.tex'))
        diff = [n for n in names if not (S.OUT / n).is_file() or not same_output(S.OUT / n, published / n)]
        print(f'self-test: {len(names) - len(diff)}/{len(names)} text outputs identical to {published}'
              + (f'; differ: {diff}' if diff else ''), flush=True)
        return 1 if diff else rc
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
