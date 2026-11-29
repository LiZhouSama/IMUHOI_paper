#!/usr/bin/env python3
"""Export the published root and object trajectories of every compared method on whole test sequences.

The two recurrent pipelines are re-run with their main-table commands (``paper_hpfix_20261118/specs``):
    ours    IMUHOI++ (``main__full__<ds>``)
    imuhoi  the original three-branch IMUHOI (``main__imuhoi__<ds>``)
and the four baselines with the checkpoint and protocol of their paper evaluation
(``outputs/Comparisons/all4_cano_20261023/<ds>/<method>``, OMOMO in ``omomo_cano_20261023/<method>``; DIP with
ground-truth root translation, as in the paper).
Neither evaluator is modified: the recurrent runs are captured at ``eval_batch_online._batched_online_predict_dataset``
and the object trajectory is the published one (``eval_IMUHOI._build_published_object_trans``, the trajectory the
Obj Err of the main table scores); the baselines use ``eval_comparison.py --save_predictions``.

    python scripts/bev_traj/export_trajectories.py --dataset behave --method ours

Output ``<out>/<ds>/<method>.npz``: ``seq_name`` [S], ``offsets`` [S + 1] and flat per-frame ``root_pred``, ``obj_pred``,
``root_gt``, ``obj_gt`` [N, 3] (metres, canonical world, y up), plus ``obj_err_seq_cm`` [S].  The per-sequence and
mean Obj Err recomputed from the saved trajectories are compared with the reference evaluation.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SPECS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
COMPARISONS = ROOT / "outputs/Comparisons/all4_cano_20261023"
COMPARISONS_OMOMO = ROOT / "outputs/Comparisons/omomo_cano_20261023"
OUT = ROOT / "outputs/IMUHOI++/RNN_cano/bev_traj_20261122"
RNN = {"ours": "full", "imuhoi": "imuhoi"}
BASELINES = ("dip18", "tip", "transpose", "globalpose")
DROP_WITH_VALUE = ("--output_json", "--sequence_records_json", "--frame_errors_npz")


def _save(path: Path, records: list[dict], meta: dict) -> dict:
    records = sorted(records, key=lambda r: r["seq_name"])
    lengths = [len(r["obj_pred"]) for r in records]
    err = np.array([float(np.linalg.norm(r["obj_pred"] - r["obj_gt"], axis=1).mean() * 100.0) for r in records])
    payload = {"seq_name": np.array([r["seq_name"] for r in records]),
               "offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
               "obj_err_seq_cm": err, "meta": np.array(json.dumps(meta))}
    for key in ("root_pred", "obj_pred", "root_gt", "obj_gt"):
        payload[key] = np.concatenate([r[key] for r in records]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return {r["seq_name"]: float(e) for r, e in zip(records, err)}


def export_rnn(ds: str, method: str, out: Path) -> tuple[dict, dict, float]:
    import eval_batch_online as ev
    from eval_IMUHOI import _build_published_object_trans, _to_smpl24_joint_positions

    spec = json.loads((SPECS / f"main__{RNN[method]}__{ds}.json").read_text())
    argv, skip = [], False
    for a in spec["argv"][2:]:
        if skip:
            skip = False
        elif a in DROP_WITH_VALUE:
            skip = True
        else:
            argv.append(a)
    raw = out / ds / f"{method}_eval.json"
    argv += ["--output_json", str(raw)]
    records = []
    predict = ev._batched_online_predict_dataset

    def capture(model, dataset, config, device, **kwargs):
        cache, samples = predict(model, dataset, config, device, **kwargs)
        for sample in samples:
            pred = cache[sample["_cache_key"]]
            n = pred["root_trans_pred"].shape[1]

            def field(key):
                value = pred.get(key)
                return value[0, :n].to(device) if isinstance(value, torch.Tensor) else None

            palms = _to_smpl24_joint_positions(field("pred_joints_global"))[:, 22:24]
            stage1 = field("stage1_pred_palm_glb_pos")
            if stage1 is None:
                stage1 = palms
            obj = _build_published_object_trans(
                field("pred_obj_trans"), stage1, palms,
                *[field(k) for k in ("pred_lhand_obj_trans", "pred_rhand_obj_trans", "pred_imu_obj_trans",
                                     "pred_static_obj_trans", "gating_weights")])
            records.append({"seq_name": Path(sample["_cache_key"]).stem,
                            "root_pred": field("root_trans_pred").cpu().numpy(), "obj_pred": obj.cpu().numpy(),
                            "root_gt": sample["trans"][:n].cpu().numpy(), "obj_gt": sample["obj_trans"][:n].cpu().numpy()})
        return cache, samples

    ev._batched_online_predict_dataset = capture
    sys.argv = ["eval_batch_online.py"] + argv
    rc = ev.main()
    if rc:
        raise SystemExit(rc)
    err = _save(out / ds / f"{method}.npz", records, {"spec": spec["id"], "argv": argv})
    reference = json.loads(Path(spec["outputs"]["records"]).read_text())
    ref_seq = _reference_sequences(reference, ds)
    ref_mean = json.loads(Path(spec["outputs"]["eval"]).read_text())["results"][ds]["obj_trans_err_fusion_refine"]
    return err, ref_seq, float(ref_mean)


def _reference_sequences(records: dict, ds: str) -> dict:
    """Per-sequence published Obj Err of a ``--sequence_records_json`` file (sequence name -> cm)."""
    rows = records.get("datasets", {}).get(ds, [])
    return {str(row["seq_name"]): float(row["obj_trans_err_fusion_published_cm"]) for row in rows
            if "obj_trans_err_fusion_published_cm" in row}


def export_baseline(ds: str, method: str, out: Path) -> tuple[dict, dict, float]:
    import Comparisons.eval_comparison as ev

    name = f"eval_{ds}_test_online" + ("_gtroot" if method == "dip18" else "") + ".json"
    run_dir = (COMPARISONS_OMOMO if ds == "omomo" else COMPARISONS / ds) / method
    report = json.loads((run_dir / name).read_text())
    checkpoint = Path(report["checkpoint"])
    if not checkpoint.exists():
        # Reports written in another checkout (the PAHOI fix tree) name a path that no longer exists; the selected
        # checkpoint was moved into the run directory.  The per-sequence check below catches a wrong file.
        checkpoint = run_dir / "selected.pt"
    raw = out / ds / f"{method}_raw"
    if raw.exists():
        shutil.rmtree(raw)
    argv = ["--method", method, "--checkpoint", str(checkpoint), "--dataset", ds,
            "--cfg", str(ROOT / "configs/IMUHOI_train_rnn.yaml"), "--simulate_imu_noise",
            "--simulate_imu_noise_seed", "42", "--seed", "42", "--num_workers", "0", "--physics_workers", "12",
            "--save_predictions", str(raw), "--output_json", str(out / ds / f"{method}_eval.json")]
    if method == "dip18":
        argv.append("--gt_root_trans")
    sys.argv = ["eval_comparison.py"] + argv
    ev.main()
    records = []
    for path in sorted(raw.glob("*.pt")):
        p = torch.load(path, map_location="cpu", weights_only=False)
        records.append({"seq_name": str(p["seq_name"]), "root_pred": p["root_trans"].numpy(), "obj_pred": p["obj_trans"].numpy(),
                        "root_gt": p["target_root_trans"].numpy(), "obj_gt": p["target_obj_trans"].numpy()})
    err = _save(out / ds / f"{method}.npz", records, {"reference": str(run_dir / name), "argv": argv})
    shutil.rmtree(raw)
    ref_seq = {str(r["seq_name"]): float(r["metrics"]["obj_err_cm"]) for r in report["per_sequence"]}
    return err, ref_seq, float(report["metrics"]["obj_err_cm"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, choices=[*RNN, *BASELINES])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    done = args.out / args.dataset / f"{args.method}.json"
    export = export_rnn if args.method in RNN else export_baseline
    err, ref_seq, ref_mean = export(args.dataset, args.method, args.out)
    mean = float(np.mean(list(err.values())))
    common = sorted(set(err) & set(ref_seq))
    worst = max((abs(err[k] - ref_seq[k]) for k in common), default=float("nan"))
    summary = {"dataset": args.dataset, "method": args.method, "sequences": len(err), "obj_err_cm": mean,
               "reference_obj_err_cm": ref_mean, "mean_diff_cm": abs(mean - ref_mean),
               "sequences_checked": len(common), "worst_sequence_diff_cm": worst}
    done.write_text(json.dumps(summary, indent=1))
    print(f"[bev_traj] {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
