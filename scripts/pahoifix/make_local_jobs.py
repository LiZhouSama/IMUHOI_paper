#!/usr/bin/env python3
"""Local job list of the PAHOI fix campaign: fetch server runs, re-run every PAHOI paper evaluation on the
fixed corpus with the retrained checkpoints, build / upload the plug-in HP caches.

Each evaluation is the paper_hpfix_20261118 spec of the same cell with only its config (same content,
workspace copy), checkpoints (retrained runs) and output directory replaced; every other argument is kept.

    python scripts/pahoifix/make_local_jobs.py      # writes outputs/pahoifix_20261120/local/jobs.json
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
MAIN = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
SPECS = MAIN / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
OLD_RUNS = str(MAIN / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/runs") + "/"
CAMP = "outputs/pahoifix_20261120"
PY = "/home/l/anaconda3/envs/SAGE/bin/python"
SERVER = "/disk2/mmzhou/IMUHOI_pahoifix"
HP = f"{CAMP}/inputs/hp_pahoi/best.pt"
T = f"{CAMP}/train"
RUN = {  # retrained run directories (shell globs, resolved when the job starts)
    "vc_ours": f"{T}/vc_ours/velocity_contact_v5_*_pahoi_vc_v5_pahoifix",
    "vc_imuhoi": f"{T}/vc_imuhoi/velocity_contact_IMUHOI_*_pahoi_vc_imuhoi_pahoifix",
}
for job in ("ot_full", "ot_wo_fusion", "ot_wo_state", "ot_imuhoi3b", "ot_imuhoivc", "ot_ourvc_imuhoiot"):
    RUN[job] = f"{T}/{job}/object_trans_*_pahoi_{job}_pahoifix"
# 2026-11-20 17:50: v2/v2c OT trainings moved to the local training lane (local_train/); the server trains the VC
# stages, the three-branch OTs and the GlobalPose / TIP plug-in OTs.
# 21:15: the GlobalPose / TIP plug-in OTs moved to the local training lane too (shared server GPUs made the v2 OT
# loop > 1 day per run); every plug-in VC is fetched from the server.
LOCAL_TRAINED = {"ot_full", "ot_wo_fusion", "ot_wo_state", "ot_imuhoivc", "plug_ot_dip18", "plug_ot_transpose",
                 "plug_ot_tip", "plug_ot_globalpose"}
SERVER_JOBS = [j for j in RUN if j not in LOCAL_TRAINED] + [f"plug_vc_{m}" for m in ("dip18", "transpose", "tip", "globalpose")]


def done_marker(job: str) -> str:
    if job in LOCAL_TRAINED:
        return f"{CAMP}/local_train/state/{job}.done"
    return f"{CAMP}/local/state/fetch_{job}.done"

# paper row -> (config, hp, vc, ot, fetched runs it needs)
ROWS = {
    "full": (f"{CAMP}/configs/ot_full.yaml", HP, f"{RUN['ot_full']}/final_velocity_contact.pt",
             f"{RUN['ot_full']}/final_object_trans.pt", ["ot_full"]),
    "imuhoi": (f"{CAMP}/configs/ot_imuhoi3b.yaml", f"{RUN['ot_imuhoi3b']}/best_human_pose.pt",
               f"{RUN['vc_imuhoi']}/best.pt", f"{RUN['ot_imuhoi3b']}/best_object_trans.pt", ["ot_imuhoi3b", "vc_imuhoi"]),
    "imuhoivc": (f"{CAMP}/configs/ot_imuhoivc.yaml", HP, f"{RUN['ot_imuhoivc']}/final_velocity_contact.pt",
                 f"{RUN['ot_imuhoivc']}/final_object_trans.pt", ["ot_imuhoivc"]),
    "ourvc_imuhoiot": (f"{CAMP}/configs/ot_ourvc_imuhoiot.yaml", f"{RUN['ot_ourvc_imuhoiot']}/best_human_pose.pt",
                       f"{RUN['vc_ours']}/best.pt", f"{RUN['ot_ourvc_imuhoiot']}/best_object_trans.pt",
                       ["ot_ourvc_imuhoiot", "vc_ours"]),
    "wo_fusion": (f"{CAMP}/configs/ot_wo_fusion.yaml", HP, f"{RUN['ot_wo_fusion']}/final_velocity_contact.pt",
                  f"{RUN['ot_wo_fusion']}/final_object_trans.pt", ["ot_wo_fusion"]),
    "wo_state": (f"{CAMP}/configs/ot_wo_state.yaml", HP, f"{RUN['ot_wo_state']}/final_velocity_contact.pt",
                 f"{RUN['ot_wo_state']}/final_object_trans.pt", ["ot_wo_state"]),
}


def relocated_config(path: str) -> str:
    import yaml
    sys_path = Path(__file__).resolve().parent
    import sys
    sys.path.insert(0, str(sys_path))
    from make_jobs import relocate
    cfg = relocate(yaml.safe_load(Path(path).read_text()))
    out = WS / CAMP / "configs" / ("cross_" + Path(path).name)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if "/mnt/" in out.read_text() or "/workspace" in out.read_text():
        raise ValueError(f"{out}: absolute paths left")
    return f"{CAMP}/configs/{out.name}"


def spec_row(spec_id: str) -> str | None:
    group = spec_id.split("__")[0]
    if group in ("main", "probs", "b3"):
        return spec_id.split("__")[1]
    if group == "abl":
        return spec_id.split("__")[1]
    if group == "sens":
        return "full"
    if group == "cross":
        return None  # OMOMO-trained model, only the test data changes
    raise ValueError(spec_id)


def rewrite(spec_id: str):
    spec = json.loads((SPECS / f"{spec_id}.json").read_text())
    argv = [a for a in spec["argv"]]
    row = spec_row(spec_id)
    out = []
    i = 0
    needs = []
    while i < len(argv):
        a = argv[i]
        if i == 0:
            out.append(PY)
        elif a.startswith(str(MAIN) + "/") and a.endswith(".py") and i == 1:
            out.append(a[len(str(MAIN)) + 1:])  # the workspace copy of the script
        elif a in ("--config", "--hp_ckpt", "--vc_ckpt", "--ot_ckpt") and row is not None:
            cfg, hp, vc, ot, needs = ROWS[row]
            out += [a, dict(zip(("--config", "--hp_ckpt", "--vc_ckpt", "--ot_ckpt"), (cfg, hp, vc, ot)))[a]]
            i += 1
        elif a == "--config" and row is None:  # cross-dataset: the frozen OMOMO eval config, relocated so
            out += [a, relocated_config(argv[i + 1])]  # its PAHOI paths resolve to this workspace
            i += 1
        elif a == "--state_injection_spec":  # B3 events re-drawn from the fixed corpus's GT contact (same seed and
            assert argv[i + 1].endswith("state_recovery_b3_20261116/specs/pahoi.json"), argv[i + 1]  # procedure)
            out += [a, f"{CAMP}/specs_b3/pahoi.json"]
            i += 1
        elif a.startswith(OLD_RUNS):
            out.append(f"{CAMP}/evals/" + a[len(OLD_RUNS):])
        else:
            out.append(a)
        i += 1
    for flag in ("--output_json", "--feature_dir", "--state_injection_out"):
        if flag in out:
            target = out[out.index(flag) + 1]
            break
    else:
        raise ValueError(f"{spec_id}: no output flag")
    out_dir = target if out.count("--feature_dir") else str(Path(target).parent)
    cmd = "mkdir -p " + shlex.quote(str(Path(target).parent)) + " && " + " ".join(
        a if "*" in a else shlex.quote(a) for a in out)
    requires = [done_marker(n) for n in needs]
    return dict(id="eval_" + spec_id, cmd=cmd, requires=requires, gpu=True, out_dir=out_dir)


def main():
    jobs = []
    for job in SERVER_JOBS:
        jobs.append(dict(id=f"fetch_{job}", cmd=f"bash scripts/pahoifix/fetch_run.sh {job}",
                         remote_requires=[f"{SERVER}/{CAMP}/lanes/state/{job}.done"]))
    pahoi_specs = sorted(p.stem for p in SPECS.glob("*__pahoi*.json") if not p.stem.startswith("legacy__"))
    for sid in pahoi_specs:
        jobs.append(rewrite(sid))
    comp = f"{CAMP}/comparisons/pahoi"
    recipe = MAIN / "outputs/IMUHOI++/RNN_cano/remaining3_v5ar_vs_imuhoi3b_20261010/recipe.yaml"
    for m in ("dip18", "transpose", "tip", "globalpose"):
        last = "eval_pahoi_test_online_gtroot.json" if m == "dip18" else "eval_pahoi_test_online.json"
        jobs.append(dict(id=f"cache_{m}", gpu=True, requires=[f"{comp}/{m}/{last}"],
                         cmd=(f"{PY} scripts/hp_plugin/build_hp_cache.py --dataset pahoi --method {m} "
                              f"--cache_dir {CAMP}/cache/pahoi/{m} --cfg {recipe} --python {PY} --physics_workers 12")))
        jobs.append(dict(id=f"upload_cache_{m}", requires=[f"{CAMP}/cache/pahoi/{m}/manifest.json"],
                         cmd=f"bash scripts/pahoifix/upload_cache.sh {m}"))
    # Plug-in rows: GlobalPose / TIP train on the server, DIP / TransPose in the local training runner.  The
    # evaluation repeats the orchestrator's final-checkpoint command of the published plug-in runs.
    for m in ("globalpose", "tip", "dip18", "transpose"):
        run = f"{T}/plug_ot_{m}/object_trans_*_pahoi_plug_ot_{m}_pahoifix"
        requires = [f"{CAMP}/local_train/state/plug_ot_{m}.done"]
        out_dir = f"{CAMP}/evals/plugin/{m}/pahoi"
        cmd = (f"mkdir -p {out_dir} && {PY} eval_batch_online.py --config {CAMP}/configs/plug_ot_{m}.yaml --dataset pahoi "
               f"--hp_ckpt {CAMP}/cache/pahoi/{m}/manifest.json --vc_ckpt {run}/final_velocity_contact.pt "
               f"--ot_ckpt {run}/final_object_trans.pt --velocity_contact_arch v5 --object_trans_arch v2 "
               f"--simulate_imu_noise --simulate_imu_noise_seed 42 --seed 42 --num_workers 2 --online_batch_size 48 "
               f"--per_joint_rot_error --output_json {out_dir}/eval.json --sequence_records_json {out_dir}/records.json")
        jobs.append(dict(id=f"eval_plugin_{m}", cmd=cmd, requires=requires, gpu=True))
    # Same gate-weight export for Our VC + IMU-HOI OT (the same three-branch OT with our VC; no B3 row in the paper):
    # the main-table command with its outputs replaced by the B3 state-injection export.
    main_ourvc = next(j for j in jobs if j["id"] == "eval_main__ourvc_imuhoiot__pahoi")
    out_dir = f"{CAMP}/evals/diag/ourvc_imuhoiot_b3"
    body = main_ourvc["cmd"].split(" && ", 1)[1]
    assert body.count(" --output_json ") == 1 and body.rstrip().endswith("frames.npz"), body
    body = (body.split(" --output_json ")[0] + f" --state_injection_spec {CAMP}/specs_b3/pahoi.json "
            f"--state_injection_variants d10,d20,d40 --state_injection_out {out_dir}/ourvc_imuhoiot.npz")
    jobs.append(dict(id="eval_diag_ourvc_imuhoiot_b3", cmd=f"mkdir -p {out_dir} && {body}", gpu=True,
                     requires=list(main_ourvc["requires"])))
    # Extra seeds of both three-branch OT rows (s42 of each collapsed): main-table evaluation + gate-weight export.
    gate_cmd = {"imuhoi3b": next(j for j in jobs if j["id"] == "eval_b3__imuhoi__pahoi")["cmd"],
                "ourvc_imuhoiot": next(j for j in jobs if j["id"] == "eval_diag_ourvc_imuhoiot_b3")["cmd"]}
    gate_out = {"imuhoi3b": f"{CAMP}/evals/b3__imuhoi__pahoi", "ourvc_imuhoiot": f"{CAMP}/evals/diag/ourvc_imuhoiot_b3"}
    main_cmd = {"imuhoi3b": next(j for j in jobs if j["id"] == "eval_main__imuhoi__pahoi")["cmd"],
                "ourvc_imuhoiot": next(j for j in jobs if j["id"] == "eval_main__ourvc_imuhoiot__pahoi")["cmd"]}
    main_out = {"imuhoi3b": f"{CAMP}/evals/main/imuhoi/pahoi", "ourvc_imuhoiot": f"{CAMP}/evals/main/ourvc_imuhoiot/pahoi"}
    vc_fetch = {"imuhoi3b": "fetch_vc_imuhoi", "ourvc_imuhoiot": "fetch_vc_ours"}
    for base, tag in (("imuhoi3b", "s43"), ("imuhoi3b", "s44"), ("ourvc_imuhoiot", "s43"), ("ourvc_imuhoiot", "s44")):
        job = f"ot_{base}_{tag}"
        jobs.append(dict(id=f"fetch_{job}", cmd=f"bash scripts/pahoifix/fetch_run.sh {job}",
                         remote_requires=[f"{SERVER}/{CAMP}/lanes/state/{job}.done"]))
        run_old = f"train/ot_{base}/object_trans_*_pahoi_ot_{base}_pahoifix"
        run_new = f"train/{job}/object_trans_*_pahoi_{job}_pahoifix"
        requires = [f"{CAMP}/local/state/fetch_{job}.done", f"{CAMP}/local/state/{vc_fetch[base]}.done"]
        cmd = main_cmd[base].replace(run_old, run_new).replace(main_out[base], f"{CAMP}/evals/diag/{base}_{tag}/pahoi")
        assert f"train/ot_{base}/" not in cmd and "evals/main/" not in cmd and cmd.count(run_new) == 2, cmd
        jobs.append(dict(id=f"eval_diag_{base}_{tag}", cmd=cmd, gpu=True, requires=requires))
        cmd = gate_cmd[base].replace(run_old, run_new).replace(gate_out[base], f"{CAMP}/evals/diag/{base}_{tag}_b3")
        assert f"train/ot_{base}/" not in cmd and cmd.count(run_new) == 2 and f"{CAMP}/specs_b3/pahoi.json" in cmd, cmd
        jobs.append(dict(id=f"eval_diag_{base}_{tag}_b3", cmd=cmd, gpu=True, requires=requires))
    out = WS / CAMP / "local/jobs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, indent=1))
    print(out, len(jobs), "jobs")


if __name__ == "__main__":
    main()
