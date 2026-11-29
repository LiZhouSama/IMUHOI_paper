#!/usr/bin/env python3
"""Re-point the PAHOI jobs of the HP-fix batch at the PAHOI-fix campaign (2026-11-21, after the in-place swap).

Each PAHOI spec keeps its command (the checkpoint paths it names are now links into the retrained runs).
Its "original" -- the output the re-run is verified against (same protocol after resolving files, same
sequence set) -- becomes the campaign evaluation of the same cell, outputs/pahoifix_20261120/evals/...; the old
pre-fix originals are archived.  main__full__pahoi had the experiments/12 remap measurement (old corpus) as
reference; it now must reproduce the campaign value within the same tolerances.  Legacy PAHOI jobs (their specs
are archived) leave jobs.json, and probs__imuhoi__pahoi (IMUHOI contact probabilities for the response curves)
is added, verified against the main-table IMUHOI run.

    python scripts/pahoifix/repoint_hpfix_specs.py [--apply]
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
BATCH = MAIN / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118"
CAMP = MAIN / "outputs/pahoifix_20261120/evals"
NOTE = ("2026-11-21 PAHOI fix: original re-pointed to the campaign evaluation of this cell (fixed corpus, retrained "
        "checkpoints, which the command's checkpoint paths now link to); pre-fix outputs archived outside the repo")


def campaign_outputs(spec: dict) -> dict:
    group, row = spec["group"], spec["row"]
    if spec.get("kind") == "npz":
        name = Path(spec["outputs"]["npz"]).name
        return {"npz": str(CAMP / Path(spec["outputs"]["npz"]).parent.name / name)}
    if group == "sens":
        d = CAMP / "sens" / Path(spec["out_dir"]).name
    elif group == "cross":
        d = CAMP / "cross/pahoi"
    else:
        d = CAMP / group / Path(spec["out_dir"]).parent.name / "pahoi"
    return {"eval": str(d / "eval.json"), "records": str(d / "records.json")}


def main():
    apply = "--apply" in sys.argv[1:]
    specs = sorted(p for p in (BATCH / "specs").glob("*pahoi*.json") if not p.name.startswith("legacy__"))
    changed = {}
    for path in specs:
        spec = json.loads(path.read_text())
        new = campaign_outputs(spec)
        missing = [v for v in new.values() if not Path(v).is_file()]
        if missing:
            raise SystemExit(f"{path.name}: campaign output missing {missing}")
        spec["original"] = new
        if spec["id"] == "main/full/pahoi":
            spec["reference"] = dict(spec["reference"], eval=new["eval"])
        spec["pahoifix_20261121"] = NOTE
        changed[path] = spec
        print(f"{path.name:34s} original -> {Path(next(iter(new.values()))).relative_to(MAIN)}")

    # IMUHOI contact probabilities on PAHOI (fig:vc_response re-test): the main-table IMUHOI command with the dump
    main_imuhoi = json.loads((BATCH / "specs/main__imuhoi__pahoi.json").read_text())
    template = json.loads((BATCH / "specs/probs__imuhoi__omomo.json").read_text())
    probs = copy.deepcopy(template)
    out_dir = BATCH / "runs/probs/imuhoi/pahoi"
    argv = list(template["argv"][:template["argv"].index("--") + 1])
    argv[argv.index("--feature_dir") + 1] = str(out_dir / "probs")
    tail = [a for a in main_imuhoi["argv"][2:]]  # main-table arguments after the interpreter and eval script
    cut = tail.index("--output_json")
    tail = tail[:cut] + ["--output_json", str(out_dir / "eval.json"), "--sequence_records_json", str(out_dir / "records.json")]
    probs.update(id="probs/imuhoi/pahoi", dataset="pahoi", argv=argv + tail, out_dir=str(out_dir),
                 outputs={"eval": str(out_dir / "eval.json"), "records": str(out_dir / "records.json")},
                 original={"eval": str(out_dir / "eval.json"), "records": str(out_dir / "records.json")},
                 reference=dict(template["reference"], eval=str(BATCH / "runs/main/imuhoi/pahoi/eval.json")),
                 legacy=False, ready=[], pahoifix_20261121="2026-11-21: new job (IMUHOI contact probabilities on the fixed "
                 "PAHOI corpus for the fig:vc_response re-test); no earlier output, so original = itself and the check "
                 "is the reference: the main-table IMUHOI run of the same checkpoints")
    for k in ("ready",):
        probs[k] = []
    print("probs__imuhoi__pahoi argv:", " ".join(probs["argv"][2:6]), "...")
    assert "--frame_errors_npz" not in probs["argv"], probs["argv"]

    jobs = json.loads((BATCH / "jobs.json").read_text())
    kept = [j for j in jobs if not (j["id"].startswith("legacy__") and j.get("dataset") == "pahoi")]
    template_job = next(j for j in jobs if j["id"] == "probs__imuhoi__omomo")
    if not any(j["id"] == "probs__imuhoi__pahoi" for j in kept):
        job = copy.deepcopy(template_job)
        spec_path = BATCH / "specs/probs__imuhoi__pahoi.json"
        job.update(id="probs__imuhoi__pahoi", dataset="pahoi", output=str(out_dir),
                   command=[job["command"][0], job["command"][1], str(spec_path)],
                   required=[str(out_dir / "records.json"), str(out_dir / "job.done")])
        kept.append(job)
    print(f"jobs.json: {len(jobs)} -> {len(kept)} jobs (legacy PAHOI removed, probs__imuhoi__pahoi added)")
    if not apply:
        print("dry run; pass --apply")
        return 0
    for path, spec in changed.items():
        path.write_text(json.dumps(spec, indent=1) + "\n")
    (BATCH / "specs/probs__imuhoi__pahoi.json").write_text(json.dumps(probs, indent=1) + "\n")
    (BATCH / "jobs.json").write_text(json.dumps(kept, indent=1) + "\n")
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
