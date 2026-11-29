#!/usr/bin/env python3
"""Export IMUHOI++ predictions and ground truth of the example sequences of the interaction-mode figure.

The paper's main-table command of IMUHOI++ (``paper_hpfix_20261118/specs/main__full__<ds>.json``) is re-run on the
selected test sequences only (``--sequence_path``); nothing in the evaluator is modified. The run is captured at
``eval_batch_online._batched_online_predict_dataset`` and every sequence is saved in the schema of
``scripts/qual_render`` (one ``ours.pt`` and one ``gt.pt`` per sequence), so that ``render_qualitative.geometry``
can turn it into meshes. The object translation is the published one (``_build_published_object_trans``, the
trajectory that Obj Err scores); the object orientation is the measured object-IMU orientation, as in the pipeline.

The saved prediction is checked against the per-frame errors of the paper evaluation (``frames.npz``).

    python scripts/b4_modes/export_mode_examples.py --selection <selection.json> [--datasets omomo ...]

``selection.json``: ``{"examples": [{"dataset": ..., "stem": ...}, ...]}`` (other keys are ignored here).
Output: ``outputs/IMUHOI++/RNN_cano/b4_mode_examples_20261126/predictions/<ds>/<stem>/{ours,gt}.pt`` and
``export_check_<ds>.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/qual_render"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SPECS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
OUT = ROOT / "outputs/IMUHOI++/RNN_cano/b4_mode_examples_20261126"
TEST_DIR = {"omomo": "processed_split_data_OMOMO_full", "imhd": "processed_split_data_IMHD",
            "behave": "processed_split_data_BEHAVE", "hodome": "processed_split_data_HODOME",
            "pahoi": "processed_split_data_PAHOI_full"}
DROP_WITH_VALUE = ("--output_json", "--sequence_records_json", "--frame_errors_npz")


def sequence_file(ds: str, stem: str) -> Path:
    return ROOT / "process/IMUHOI++cano" / TEST_DIR[ds] / "test" / f"{stem}.pt"


def export_dataset(ds: str, stems: list[str]) -> list[dict]:
    import common as qual  # scripts/qual_render/common.py: payload schema shared with the renderers
    import eval_batch_online as ev
    from eval_IMUHOI import _build_published_object_trans, _global_to_local_rotmat, _to_smpl24_joint_positions
    from utils.human_pose import SMPL_PARENTS
    from utils.rotation_conversions import rotation_6d_to_matrix

    qual.OUT = OUT  # save_payload / save_gt write below OUT / "predictions"
    spec = json.loads((SPECS / f"main__full__{ds}.json").read_text())
    argv, skip = [], False
    for a in spec["argv"][2:]:
        if skip:
            skip = False
        elif a in DROP_WITH_VALUE:
            skip = True
        else:
            argv.append(a)
    raw = OUT / "raw" / ds
    raw.mkdir(parents=True, exist_ok=True)
    argv += ["--output_json", str(raw / "eval.json")]
    rows = {}
    for stem in stems:
        path = sequence_file(ds, stem)
        if not path.exists():
            raise FileNotFoundError(path)
        argv += ["--sequence_path", str(path)]
        rows[stem] = {"dataset": ds, "seq_name": stem, "seq_path": str(path)}
    predict = ev._batched_online_predict_dataset
    done = []

    def capture(model, dataset, config, device, **kwargs):
        cache, samples = predict(model, dataset, config, device, **kwargs)
        for sample in samples:
            row = dict(rows[Path(sample["_cache_key"]).stem])  # the cache key is the sequence file
            row["obj_name"] = str(sample.get("obj_name", ""))
            pred = cache[sample["_cache_key"]]
            n = pred["root_trans_pred"].shape[1]

            def field(key):
                value = pred.get(key)
                return value[0, :n].to(device) if isinstance(value, torch.Tensor) else None

            joints = field("pred_joints_global")
            palms = _to_smpl24_joint_positions(joints)[:, 22:24]
            stage1 = field("stage1_pred_palm_glb_pos")
            if stage1 is None:
                stage1 = palms
            obj = _build_published_object_trans(
                field("pred_obj_trans"), stage1, palms,
                *[field(k) for k in ("pred_lhand_obj_trans", "pred_rhand_obj_trans", "pred_imu_obj_trans",
                                     "pred_static_obj_trans", "gating_weights")])
            local = _global_to_local_rotmat(field("pred_full_pose_rotmat"), list(SMPL_PARENTS))
            rotation = rotation_6d_to_matrix(sample["obj_imu"][:n, 3:9])
            qual.save_gt(row, sample)
            qual.save_payload(row, "ours", local, field("root_trans_pred"), joints, obj, rotation, sample,
                              {"spec": spec["id"], "export_command": argv,
                               "object_rotation_source": "measured noisy object IMU orientation, obj_imu[:, 3:9]",
                               "object_translation_source": "eval_IMUHOI._build_published_object_trans"})
            done.append({"stem": row["seq_name"], "frames": int(n),
                         "obj_err_cm": (obj.cpu() - sample["obj_trans"][:n].cpu()).norm(dim=-1).numpy() * 100.0})
        return cache, samples

    ev._batched_online_predict_dataset = capture
    sys.argv = ["eval_batch_online.py"] + argv
    rc = ev.main()
    if rc:
        raise SystemExit(rc)
    return done


def check(ds: str, done: list[dict]) -> dict:
    """Compare the exported object error with the per-frame errors of the paper evaluation."""
    from partition_io import FRAME_NPZ, load_frame_errors

    ref = load_frame_errors(FRAME_NPZ["full"][ds])
    report = {}
    for d in done:
        r = ref[d["stem"]]["obj_err_cm"]
        n = min(len(r), len(d["obj_err_cm"]))
        diff = np.abs(d["obj_err_cm"][:n] - r[:n])
        report[d["stem"]] = {"frames_export": d["frames"], "frames_paper": int(len(r)),
                             "obj_err_export_cm": float(d["obj_err_cm"][:n].mean()), "obj_err_paper_cm": float(r[:n].mean()),
                             "max_frame_diff_cm": float(diff.max()), "mean_frame_diff_cm": float(diff.mean())}
        print(f"[check] {ds}/{d['stem']}: Obj {report[d['stem']]['obj_err_export_cm']:.3f} vs paper "
              f"{report[d['stem']]['obj_err_paper_cm']:.3f} cm, max frame diff {diff.max():.3f} cm", flush=True)
    (OUT / f"export_check_{ds}.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--force", action="store_true", help="re-export sequences that already have ours.pt and gt.pt")
    args = ap.parse_args()
    examples = json.loads(args.selection.read_text())["examples"]
    datasets = list(dict.fromkeys(e["dataset"] for e in examples))
    if args.datasets:
        datasets = [d for d in datasets if d in args.datasets]
    if len(datasets) != 1:
        # eval_batch_online keeps module state (the captured function); one dataset per process keeps it simple.
        raise SystemExit(f"run one dataset per process (--datasets), got {datasets}")
    ds = datasets[0]
    stems = list(dict.fromkeys(e["stem"] for e in examples if e["dataset"] == ds))
    if not args.force:
        stems = [s for s in stems if not all((OUT / "predictions" / ds / s / f"{m}.pt").exists() for m in ("ours", "gt"))]
    if not stems:
        print(f"[export] {ds}: nothing to do")
        return 0
    from common import gpu_gate

    gpu_gate()
    torch.set_num_threads(4)
    print(f"[export] {ds}: {len(stems)} sequences", flush=True)
    done = export_dataset(ds, stems)
    check(ds, done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
