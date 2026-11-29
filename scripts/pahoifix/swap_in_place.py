#!/usr/bin/env python3
"""Swap the PAHOI object-alignment fix into the main tree (2026-11-21, after the user approved the review).

1. Moves every artifact built from the old PAHOI corpus (object translation shifted by the per-frame
   SMPL-pelvis minus BVH-hips offset) out of the repository into ARCHIVE, mirroring its relative path:
   the corpus, every PAHOI-trained VC / OT / baseline model, every PAHOI evaluation, view, cache and figure.
   Kept: code, recipe configs (*.yaml) the evaluation specs name, the PAHOI human-pose model (HP sees only body
   data, which the fix leaves byte-identical) and the TIP stationary-body-point cache (body data only).
2. Moves the PAHOI-fix campaign in: the fixed corpus and the campaign record outputs/pahoifix_20261120
   (retrained runs, evaluations, review, verification) from the campaign workspace.
3. Re-creates every checkpoint path the paper's PAHOI evaluation specs name as a relative symlink into the
   retrained run that replaces it (run directories keep their original names, so every spec, config and
   script resolves unchanged).

    python scripts/pahoifix/swap_in_place.py            # dry run: print the plan
    python scripts/pahoifix/swap_in_place.py --apply    # execute; writes ARCHIVE/manifest.json and
                                                        # outputs/pahoifix_20261120/swap_manifest.json
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
CAMPAIGN_WS = MAIN.parent / "IMUHOI_pahoifix"
ARCHIVE = MAIN.parent / "IMUHOI_pahoi_prefix_archive_20261120"
CAMP = "outputs/pahoifix_20261120"
R = "outputs/IMUHOI++/RNN_cano"
T = f"{CAMP}/train"


def new_run(job: str) -> str:
    runs = sorted(p.name for p in (CAMPAIGN_WS / T / job).iterdir()) if (CAMPAIGN_WS / T / job).is_dir() else \
        sorted(p.name for p in (MAIN / T / job).iterdir())
    assert len(runs) == 1, (job, runs)
    return f"{T}/{job}/{runs[0]}"


# ---- 1. in-place replacements: (experiment dir, kept paths, {old run path: new run path}) -----------------------
CONFIGS = ("hp_config.yaml", "vc_config.yaml", "shared_config.yaml")
REPLACE = [
    (f"{R}/ot_combo_20261110/local/pahoi/v2c_lg_static_biclose_s42",  # IMUHOI++ (full)
     CONFIGS + ("v2c_lg_static_biclose/config.yaml",),
     {"v2c_lg_static_biclose/object_trans_v2_11111824_pahoi_ot_v2c_lg_static_biclose_combo_pahoi_v2c_lg_static_biclose_s42":
      new_run("ot_full")}),
    (f"{R}/ot_combo_20261110/local/pahoi/v2n_wo_state_s42",  # w/o object-state modelling
     CONFIGS + ("v2n_wo_state/config.yaml",),
     {"v2n_wo_state/object_trans_v2_11121840_pahoi_ot_v2n_wo_state_combo_pahoi_v2n_wo_state_s42": new_run("ot_wo_state")}),
    (f"{R}/paper_newfull_20261113/train/imuhoivc_pahoi_s42",  # IMUHOI VC + Our OT
     CONFIGS + ("v2c_lg_static_biclose/config.yaml",),
     {"v2c_lg_static_biclose/object_trans_v2_vc_IMUHOI_11140005_pahoi_ot_v2c_lg_static_biclose_imuhoivc_pahoi_s42":
      new_run("ot_imuhoivc")}),
    (f"{R}/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/proposed",  # w/o adaptive expert fusion + our VC; HP kept
     CONFIGS + ("v2_armrot_biclose/config.yaml", "hp"),
     {"v2_armrot_biclose/object_trans_v2_10101149_pahoi_ot_v2_armrot_biclose_remaining3_20261010": new_run("ot_wo_fusion"),
      "vc_v5/velocity_contact_v5_10101041_pahoi_vc_v5_remaining3_20261010": new_run("vc_ours")}),
    (f"{R}/remaining3_v5ar_vs_imuhoi3b_20261010/pahoi/imuhoi3b",  # IMUHOI (three-branch OT, protocol seed 42)
     CONFIGS + ("vc_imuhoi_ot_3branch/config.yaml",),
     {"vc_imuhoi/velocity_contact_IMUHOI_10101407_pahoi_vc_imuhoi_remaining3_20261010": new_run("vc_imuhoi"),
      "vc_imuhoi_ot_3branch/object_trans_IMUHOI_vc_IMUHOI_10101501_pahoi_ot_vc_imuhoi_ot_3branch_remaining3_20261010":
      new_run("ot_imuhoi3b")}),
    (f"{R}/vc_ablation_pahoi_20261101/ourvc_imuhoiot",  # Our VC + IMUHOI OT (protocol seed 42)
     tuple(f"pipeline/{c}" for c in CONFIGS) + ("pipeline/vc_imuhoi_ot_3branch/config.yaml",),
     {"pipeline/vc_imuhoi_ot_3branch/object_trans_IMUHOI_11081812_pahoi_ot_vc_imuhoi_ot_3branch_abl_ourvc_imuhoiot":
      new_run("ot_ourvc_imuhoiot")}),
    (f"{R}/paper_newfull_20261113/assets/full/pahoi",  # copies of the full row (probability / sensitivity specs)
     ("config.yaml", "hp_stage.pt"),
     {"final_object_trans.pt": new_run("ot_full") + "/final_object_trans.pt",
      "final_velocity_contact.pt": new_run("ot_full") + "/final_velocity_contact.pt",
      "reference.json": f"{CAMP}/evals/main/full/pahoi/eval.json",
      "reference_records.json": f"{CAMP}/evals/main/full/pahoi/records.json"}),
]
for m in ("dip18", "globalpose", "tip", "transpose"):  # plug-in rows: published final-checkpoint evaluations
    REPLACE.append((f"{R}/paper_newfull_20261113/server_results/train/plugin_pahoi_{m}_s42",
                    ("v2c_lg_static_biclose/config.yaml",),
                    {"v2c_lg_static_biclose/eval_pahoi_final.json": f"{CAMP}/evals/plugin/{m}/pahoi/eval.json",
                     "v2c_lg_static_biclose/eval_pahoi_final_records.json": f"{CAMP}/evals/plugin/{m}/pahoi/records.json",
                     "v2c_lg_static_biclose/" + new_run(f"plug_ot_{m}").rsplit("/", 1)[1]: new_run(f"plug_ot_{m}"),
                     "vc/" + new_run(f"plug_vc_{m}").rsplit("/", 1)[1]: new_run(f"plug_vc_{m}")}))
REPLACE += [
    ("outputs/Comparisons/all4_cano_20261023/pahoi", (), {".": f"{CAMP}/comparisons/pahoi"}),  # baselines
    (f"{R}/state_recovery_b3_20261116/specs/pahoi.json", (), {".": f"{CAMP}/specs_b3/pahoi.json"}),  # B3 events
]

# ---- 2. corpus: old one out, fixed one in (moved from the campaign workspace) ------------------------------------
CORPUS = ["process/IMUHOI++cano/processed_split_data_PAHOI_full", "process/IMUHOI++cano/rebuild_report_PAHOI.json",
          "process/IMUHOI++cano/logs/preprocess_PAHOI.log"]

# ---- 3. everything else built from the old corpus: moved out whole ----------------------------------------------
KEEP_EXACT = {  # PAHOI-named paths that stay: code, recipe configs, specs (re-pointed), the TIP body-point cache
    "process/preprocess_PAHOI.py", "process/__pycache__/preprocess_PAHOI.cpython-38.pyc",
    f"{R}/paper_newfull_20261113/inputs/full_eval_pahoi.yaml", f"{R}/paper_newfull_20261113/inputs/imuhoivc_pahoi_s42.yaml",
    "Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_PAHOI_full",
}
SPECS = f"{R}/paper_hpfix_20261118/specs"  # non-legacy PAHOI specs are kept and re-pointed; legacy ones go out
EXTRA_OUT = [  # old PAHOI content without "pahoi" in its own name: manuscript backups holding the old PAHOI cells
    "docs/backup/latex.before_hpfix_20261118T142406.tex", "docs/backup/latex.before_hpfix_20261118T145120.tex",
    "docs/backup/latex.before_method_20261117T173230.tex", "docs/backup/latex.before_method_v2_20261117T184431.tex",
]


def is_under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def kept_named(path: str) -> bool:
    return path in KEEP_EXACT or (is_under(path, SPECS) and "legacy__" not in path)


def pahoi_named():
    out = []
    for top in ("outputs", "Comparisons", "experiments", "docs", "process"):
        for root, dirs, files in os.walk(MAIN / top):
            rel_root = os.path.relpath(root, MAIN)
            if rel_root == CAMP or rel_root.startswith(CAMP + "/"):
                dirs[:] = []
                continue
            for name in list(dirs):
                if "pahoi" in name.lower():
                    out.append(f"{rel_root}/{name}")
                    dirs.remove(name)  # whole directory, do not descend
            out += [f"{rel_root}/{n}" for n in files if "pahoi" in n.lower()]
    return sorted(out)


def plan():
    moves, links, keeps = [], [], []
    handled = []
    for base, keep, repl in REPLACE:
        handled.append(base)
        src = MAIN / base
        if repl.keys() == {"."}:  # whole directory / file replaced by one link
            moves.append(base)
            links.append((base, repl["."]))
            continue
        keep_set = {f"{base}/{k}" for k in keep}
        keeps += sorted(keep_set)

        def walk(rel):
            for child in sorted((MAIN / rel).iterdir(), key=lambda p: p.name):
                c = f"{rel}/{child.name}"
                if c in keep_set:
                    continue
                if child.is_dir() and not child.is_symlink() and any(is_under(k, c) for k in keep_set):
                    walk(c)
                else:
                    moves.append(c)
        walk(base)
        for old, new in repl.items():
            links.append((f"{base}/{old}", new))
        assert src.is_dir(), src
    moves += CORPUS

    def strip_around(rel):
        """Move out everything under rel except the replaced experiment dirs (and the dirs leading to them)."""
        for child in sorted((MAIN / rel).iterdir(), key=lambda p: p.name):
            c = f"{rel}/{child.name}"
            if c in handled:
                continue
            if child.is_dir() and not child.is_symlink() and any(is_under(h, c) for h in handled):
                strip_around(c)
            else:
                moves.append(c)

    for p in pahoi_named():
        if kept_named(p):
            keeps.append(p)
        elif p in CORPUS or any(is_under(p, h) for h in handled):
            continue
        elif any(is_under(h, p) for h in handled):  # e.g. vc_ablation_pahoi_20261101 around the replaced row
            strip_around(p)
        else:
            moves.append(p)
    for p in EXTRA_OUT:
        if (MAIN / p).exists() or (MAIN / p).is_symlink():
            if not any(is_under(p, m) for m in moves):
                moves.append(p)
    # a moved directory already carries its children; drop nested duplicates
    moves = sorted(set(moves))
    pruned = [m for m in moves if not any(m != o and is_under(m, o) for o in moves)]
    # every replaced experiment dir that is itself inside a moved directory would be lost: forbid it
    for base, _, _ in REPLACE:
        for m in pruned:
            if m != base and is_under(base, m):
                raise SystemExit(f"plan error: {base} lies inside moved {m}")
    return pruned, links, sorted(set(keeps))


def main():
    if "--finish" in sys.argv[1:]:  # links + manifest only (the archive moves are done; plan in ARCHIVE/plan.txt)
        plan_text = (ARCHIVE / "plan.txt").read_text().splitlines()
        links = [tuple(l.split(None, 1)[1].split(" -> ")) for l in plan_text if l.startswith("  LINK ")]
        finish([(a.strip(), b.strip()) for a, b in links])
        return 0
    apply = "--apply" in sys.argv[1:]
    for p in (CAMPAIGN_WS / CAMP, CAMPAIGN_WS / CORPUS[0]):
        if not p.is_dir() and not (MAIN / CAMP).is_dir():
            raise SystemExit(f"missing campaign source {p}")
    moves, links, keeps = plan()
    print(f"archive root: {ARCHIVE}")
    print(f"move out ({len(moves)}):")
    for m in moves:
        print("  OUT ", m)
    print(f"links ({len(links)}):")
    for name, target in links:
        print("  LINK", name, "->", target)
    print(f"kept PAHOI-named paths ({len(keeps)}): {len([k for k in keeps if 'specs/' in k])} specs + "
          f"{[k for k in keeps if 'specs/' not in k]}")
    if not apply:
        print("dry run; pass --apply to execute")
        return 0

    log = dict(started=datetime.datetime.now().isoformat(timespec="seconds"), archive=str(ARCHIVE), moved_out=[],
               moved_in=[], links=[])
    for m in moves:
        src, dst = MAIN / m, ARCHIVE / m
        if not (src.exists() or src.is_symlink()):
            print("  skip (gone)", m)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        assert not (dst.exists() or dst.is_symlink()), dst
        os.rename(src, dst)
        log["moved_out"].append(m)
    for rel in (*CORPUS, CAMP):  # fixed corpus + campaign record from the campaign workspace (same volume: rename)
        src, dst = CAMPAIGN_WS / rel, MAIN / rel
        if dst.exists():
            assert rel == CAMP, dst
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(src, dst)
            log["moved_in"].append(rel)
        except PermissionError:  # 2026-11-21: Windows refused the rename (a file of the campaign record was open)
            raise SystemExit(f"rename refused for {rel}: copy it (cp -a {src} {dst}), then run --finish")
    finish(links, log)
    return 0


def finish(links, log=None):
    """Create the in-place links and write the manifests (also usable after a manual copy of the campaign)."""
    log = log or dict(started=datetime.datetime.now().isoformat(timespec="seconds"), archive=str(ARCHIVE),
                      moved_out=[l.split(None, 1)[1].strip() for l in (ARCHIVE / "plan.txt").read_text().splitlines()
                                 if l.startswith("  OUT ")],
                      moved_in=[*CORPUS, f"{CAMP} (copied with cp -a: Windows refused the rename)"], links=[])
    for name, target in links:
        dst = MAIN / name
        assert (MAIN / target).exists(), target
        if dst.exists() or dst.is_symlink():
            raise SystemExit(f"link target name still exists: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(MAIN / target, dst.parent), dst)
        log["links"].append([name, target])
    log["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    text = json.dumps(log, indent=1) + "\n"
    (ARCHIVE / "manifest.json").write_text(text)
    (MAIN / CAMP / "swap_manifest.json").write_text(text)
    print(f"done: {len(log['moved_out'])} moved out, {len(log['moved_in'])} moved in, {len(log['links'])} links")


if __name__ == "__main__":
    raise SystemExit(main())
