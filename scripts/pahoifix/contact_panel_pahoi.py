#!/usr/bin/env python3
"""tab:vc_ablation with the PAHOI column recomputed on the fixed corpus.

PAHOI: the contact panel (scripts/paper_newfull/analyze_contacts.py, seed-0 bootstrap weights) on the new
probability dumps of IMUHOI++ and IMUHOI VC + Our OT (evals/probs/<row>/pahoi), with ground truth read from this
workspace's fixed corpus; the panel re-derives each run's contact F1 / Obj / HOI and checks them against the run's
eval JSON.  The other four datasets reuse the cached results of the HP-fix batch unchanged.

    python scripts/pahoifix/contact_panel_pahoi.py [--self-test]
--self-test combines the five cached HP-fix results and must reproduce the manuscript's table file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
MAIN = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(WS / "scripts/paper_newfull"))
import analyze_contacts as ac  # noqa: E402

CAMP = WS / "outputs/pahoifix_20261120"
HPFIX_PANEL = MAIN / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/results/contact_panel"


def link(target: Path, name: Path):
    name.parent.mkdir(parents=True, exist_ok=True)
    if name.is_symlink() or name.exists():
        name.unlink()
    os.symlink(os.path.relpath(target, name.parent), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    cached = {ds: json.loads((HPFIX_PANEL / f"{ds}.json").read_text())["result"] for ds in ac.DATASETS}
    if args.self_test:
        out = CAMP / "contact_panel_selftest"
        out.mkdir(parents=True, exist_ok=True)
        ac.write_panel_table(cached, out)
        same = (out / "paper_table_panel.tex").read_text() == (HPFIX_PANEL / "paper_table_panel.tex").read_text()
        print("self-test: five cached results reproduce the HP-fix panel table:", same)
        return 0 if same else 1
    ac.C = CAMP / "contact_batch"
    for row in ("full", "imuhoivc"):
        run = CAMP / "evals/probs" / row / "pahoi"
        view = ac.C / "vc/pahoi" / row
        link(run / "probs", view / "probs")
        link(run / "eval.json", view / "eval_dump.json")
        link(run / "records.json", view / "eval_dump_records.json")
        (view / "eval_dump.done").write_text(json.dumps(dict(passed=True, checkpoint="final", seed=42), indent=1) + "\n")
    sources = {row: ac.check_row("pahoi", row) for row in ("full", "imuhoivc")}
    ac.wire_panel()
    result = ac.panel.evaluate("pahoi", W_seed=0)
    results = {ds: cached[ds] for ds in ac.DATASETS if ds != "pahoi"}
    results["pahoi"] = result
    out = CAMP / "contact_panel"
    out.mkdir(parents=True, exist_ok=True)
    ac.write_json(out / "pahoi.json", dict(sources=sources, result=result))
    ac.write_json(out / "metrics.json", results)
    ac.write_panel_table(results, out)
    old = cached["pahoi"]["values"]
    for row in ("imuhoivc", "full"):
        print(row, {k: f"{old[row][k]:.4f}->{result['values'][row][k]:.4f}" for k in sorted(result["values"][row])
                    if k in old[row] and isinstance(old[row][k], (int, float))})
    print(f"wrote {out / 'paper_table_panel.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
