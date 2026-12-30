#!/usr/bin/env python3
"""Unified Route B2-Gate (135D, tau=5s) trainer & evaluator for TPAMI 2026-12-14 rebuttal.

Modes:
  --mode local_t5     : Evaluate all 5 Main B2-Gate anchors (reusing b2_gate_all25_ckpts) and
                        all 5 datasets x {wo_fusion, wo_state} (reusing OMOMO/BEHAVE/HODome ckpts
                        from b2_gate_t1_ckpts, training IMHD2 & PAHOI B2-Gate heads locally),
                        saving eval.json + partition_io-verified frames.npz for Table 5 & strata.
  --mode colab_attach : Discover all synced Colab imuhoipp_se2 runs with joint/final_object_trans.pt,
                        train B2-Gate (135D) on top of frozen HP+VC+OT (1-2 min/run), and evaluate
                        on their exact test split(s) (including all 4 OMOMO isolated strata).

Usage:
  /home/l/anaconda3/envs/SAGE/bin/python scripts/tpami_20261214/run_b2gate_suite.py --mode local_t5
  /home/l/anaconda3/envs/SAGE/bin/python scripts/tpami_20261214/run_b2gate_suite.py --mode colab_attach
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.pop("IMUHOI_NOISE_MODEL", None)
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ.setdefault("TORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
IMHDFIX = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI_imhdfix")
B2_SCRATCH = Path("/mnt/c/Users/Lizhou/.gemini/antigravity/brain/b2e797e5-4012-464a-bf88-8c899b443f6e/scratch")
OUT_ROOT = WS / "outputs/IMUHOI++/tpami_rebuttal_20261214"
LOCAL_EVALS = OUT_ROOT / "local_evals"
B2_CKPT_DIR = OUT_ROOT / "b2gate_ckpts"
COLAB_RUNS = OUT_ROOT / "colab/runs"
HPFIX_SPECS = WS / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
IMHD_SIM_TRAIN = IMHDFIX / "process/IMUHOI++cano/processed_seg_data_IMHD_full/train"
IMHD_REAL_TEST = WS / "process/IMUHOI++cano/processed_split_data_IMHD/test"

for _p in (str(WS), str(B2_SCRATCH), str(WS / "scripts/b4_modes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from pytorch3d.transforms import rotation_6d_to_matrix

import run_b2_gate_all25 as b2
import run_t1_remaining_b2 as t1
import partition_io as pio
from configs import load_config
from dataset.dataset_IMUHOI import IMUDataset
from eval_IMUHOI import (
    _build_published_object_trans,
    _to_smpl24_joint_positions,
    compute_hoi_error_at_gt_contact,
    resolve_evaluation_body_model_path,
)
from eval_batch_online import _batched_online_predict_dataset
from model.rnn.imuhoi_model import load_model
from model.rnn.online import resolve_online_lookahead, resolve_online_window
from utils.human_pose import select_hand_anchor_positions


def now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No match for glob: {pattern}")
    return hits[-1]


def parse_spec(name: str) -> dict:
    d = json.loads((HPFIX_SPECS / f"{name}.json").read_text(encoding="utf-8"))
    argv = d["argv"]
    get = lambda k: argv[argv.index(k) + 1] if k in argv else None
    return {
        "config": get("--config"),
        "hp_ckpt": get("--hp_ckpt"),
        "vc_ckpt": get("--vc_ckpt"),
        "ot_ckpt": get("--ot_ckpt"),
        "vc_arch": get("--velocity_contact_arch"),
        "ot_arch": get("--object_trans_arch"),
    }


def load_b2_heads(ckpt_path: Path, device: torch.device):
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    pos_head = b2.DecoupledPoseYHead().to(device).eval()
    pos_head.load_state_dict(ck["pos_head"])
    gamma = float(ck["gamma"])
    vel_head = b2.LeakyGatedVelHead(135, gamma=gamma).to(device).eval()
    if "vel_head" in ck:
        vel_head.load_state_dict(ck["vel_head"])
    else:
        vel_head.load_state_dict(ck["vel_heads"]["b2_full135"])
    return pos_head, vel_head, gamma


def save_frames_npz(path: Path, ds: str, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{ds}/"
    offsets = [0]
    for r in records:
        offsets.append(offsets[-1] + int(len(r["obj_err_cm"])))
    payload = {
        prefix + "seq_name": np.asarray([r["seq_name"] for r in records]),
        prefix + "offsets": np.asarray(offsets, dtype=np.int64),
        prefix + "obj_err_seq_cm": np.asarray([r["obj_err_seq_cm"] for r in records], dtype=np.float32),
        prefix + "hoi_err_seq_cm": np.asarray([r["hoi_err_seq_cm"] for r in records], dtype=np.float32),
        prefix + "obj_err_cm": np.concatenate([r["obj_err_cm"] for r in records], axis=0).astype(np.float32),
        prefix + "root_err_cm": np.concatenate([r["root_err_cm"] for r in records], axis=0).astype(np.float32),
        prefix + "hoi_rel_err_cm": np.concatenate([r["hoi_rel_err_cm"] for r in records], axis=0).astype(np.float32),
        prefix + "gt_contact": np.concatenate([r["gt_contact"] for r in records], axis=0).astype(np.uint8),
    }
    np.savez_compressed(str(path), **payload)


def evaluate_b2gate(
    model,
    cfg,
    ds: str,
    test_dir: Path,
    pos_head,
    vel_head,
    out_dir: Path,
    device: torch.device,
    save_frames: bool = True,
    verify_partition: bool = False,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    b2.u_mod.setup_seed(42)
    test_ds = IMUDataset(
        data_dir=str(test_dir),
        window_size=60,
        debug=False,
        simulate_imu_noise=True,
        simulate_imu_noise_seed=42,
        min_obj_contact_frames=0,
        full_sequence=True,
        resolve_bimanual_contact_conflicts=False,
        require_canonical_skeleton=True,
    )
    b2.u_mod.setup_seed(42)
    with torch.inference_mode():
        pred_cache, sample_cache = _batched_online_predict_dataset(
            model,
            test_ds,
            cfg,
            device,
            online_batch_size=32,
            online_window=resolve_online_window(cfg, 60),
            online_lookahead=resolve_online_lookahead(cfg, 10),
            use_object_data=True,
            compute_fk=False,
            refine_human=True,
            sort_desc=True,
            eval_imu_noise=False,
            eval_imu_noise_seed=None,
            online_chunk=16,
        )

    hp_mod = model.human_pose_module
    agg = {k: [] for k in ("mpjpe", "mpjre", "root", "root_xz", "root_y", "obj", "hoi", "obj_jit_raw", "obj_jit_pub", "hum_jit")}
    frame_records = []
    seq_records = []
    max_se2 = 0.0

    with torch.inference_mode():
        for seq_idx, sample in enumerate(sample_cache):
            raw_pred = pred_cache[sample["_cache_key"]]
            pred = {
                k: (v[0] if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[0] == 1 else v)
                for k, v in raw_pred.items()
            }
            T = min(int(pred["p_pred"].shape[0]), int(sample["trans"].shape[0]))
            if T < 5:
                continue

            gt_trans = sample["trans"][:T].float().to(device)
            gt_obj = sample["obj_trans"][:T].float().to(device)
            gt_joints = _to_smpl24_joint_positions(sample["position_global"][:T].float().to(device))
            gt_palms = select_hand_anchor_positions(gt_joints)
            gt_pose = sample["pose"][:T].float().to(device)
            l_gt = sample["lhand_contact"][:T].bool().to(device)
            r_gt = sample["rhand_contact"][:T].bool().to(device)

            s1_palms = pred["stage1_pred_palm_glb_pos"][:T].float().to(device)
            raw_obj = pred["pred_obj_trans"][:T].float().to(device)
            l_fk = pred["pred_lhand_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_lhand_obj_trans"), torch.Tensor) else None
            r_fk = pred["pred_rhand_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_rhand_obj_trans"), torch.Tensor) else None
            imu_p = pred["pred_imu_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_imu_obj_trans"), torch.Tensor) else None
            sta_p = pred["pred_static_obj_trans"][:T].float().to(device) if isinstance(pred.get("pred_static_obj_trans"), torch.Tensor) else None
            gw = pred["gating_weights"][:T].float().to(device) if isinstance(pred.get("gating_weights"), torch.Tensor) else None

            b2_pose, b2_root = t1.run_online_b2_135(pos_head, vel_head, pred, sample, device, T, stress_se2=False)
            if seq_idx < 4:
                _, b2_root_s = t1.run_online_b2_135(pos_head, vel_head, pred, sample, device, T, stress_se2=True)
                max_se2 = max(max_se2, float((b2_root_s - b2_root).abs().max().item() * 100.0))

            orient_6d = hp_mod.fk_orientation_6d(sample["human_imu"][:T].float().to(device).unsqueeze(0))
            orient_mat = rotation_6d_to_matrix(orient_6d.reshape(-1, 6)).reshape(1, T, -1, 3, 3)
            b2_jloc = hp_mod._compute_fk_joints_batched(b2_pose.unsqueeze(0), orient_mat.clone(), sample.get("body_model_type"))[0]
            b2_full = hp_mod._reduced_glb_6d_to_full_glb_mat(b2_pose.reshape(T, -1, 6), orient_mat[0, :, :6]).reshape(T, 24, 3, 3)
            b2_palms = select_hand_anchor_positions(b2_jloc) + b2_root.unsqueeze(1)
            ob = _build_published_object_trans(raw_obj, s1_palms, b2_palms, l_fk, r_fk, imu_p, sta_p, gw)

            mpjpe_v = float(((b2_jloc[:, :22] - b2_jloc[:, 0:1]) - (gt_joints[:, :22] - gt_joints[:, 0:1])).norm(dim=-1).mean().item() * 100.0)
            mpjre_v = float(b2.compute_mpjre(b2_full, gt_pose, hp_mod))
            rdiff = b2_root - gt_trans
            r_err = rdiff.norm(dim=-1) * 100.0
            o_err = (ob - gt_obj).norm(dim=-1) * 100.0
            hv = compute_hoi_error_at_gt_contact(ob, gt_obj, b2_palms, gt_palms, l_gt, r_gt)
            hv_f = float(hv) if (hv is not None and not np.isnan(float(hv))) else float("nan")
            jit_raw = t1.jitter_mm(raw_obj)
            jit_pub = t1.jitter_mm(ob)
            jit_hum = t1.jitter_mm(b2_jloc[:, :22] + b2_root.unsqueeze(1))

            agg["mpjpe"].append(mpjpe_v)
            agg["mpjre"].append(mpjre_v)
            agg["root"].append(float(r_err.mean().item()))
            agg["root_xz"].append(float(rdiff[:, [0, 2]].norm(dim=-1).mean().item() * 100.0))
            agg["root_y"].append(float(rdiff[:, 1].abs().mean().item() * 100.0))
            agg["obj"].append(float(o_err.mean().item()))
            agg["obj_jit_raw"].append(jit_raw)
            agg["obj_jit_pub"].append(jit_pub)
            agg["hum_jit"].append(jit_hum)
            if not np.isnan(hv_f):
                agg["hoi"].append(hv_f)

            seq_name = str(sample.get("seq_name") or Path(sample["seq_file"]).stem)
            seq_records.append({
                "seq_name": seq_name,
                "num_frames": int(T),
                "obj_err_cm": float(o_err.mean().item()),
                "hoi_err_cm": hv_f,
                "root_err_cm": float(r_err.mean().item()),
                "mpjpe_cm": mpjpe_v,
                "obj_jitter": jit_pub,
                "obj_jitter_raw": jit_raw,
            })
            if save_frames:
                l_rel = ((ob - b2_palms[:, 0]) - (gt_obj - gt_palms[:, 0])).norm(dim=-1) * 100.0
                r_rel = ((ob - b2_palms[:, 1]) - (gt_obj - gt_palms[:, 1])).norm(dim=-1) * 100.0
                hoi_rel = torch.stack([l_rel, r_rel], dim=-1).detach().cpu().numpy()
                gtc = torch.stack([l_gt, r_gt], dim=-1).detach().cpu().numpy().astype(np.uint8)
                frame_records.append({
                    "seq_name": seq_name,
                    "obj_err_cm": o_err.detach().cpu().numpy(),
                    "root_err_cm": r_err.detach().cpu().numpy(),
                    "hoi_rel_err_cm": hoi_rel,
                    "gt_contact": gtc,
                    "obj_err_seq_cm": float(o_err.mean().item()),
                    "hoi_err_seq_cm": hv_f,
                })

    m = {k: float(np.mean(v)) if v else float("nan") for k, v in agg.items()}
    eval_payload = {
        "refine_route": "b2_gate_135d_tau5s",
        "max_se2_cm": max_se2,
        "results": {
            ds: {
                "obj_trans_err_fusion_refine": m["obj"],
                "obj_trans_err_fusion": m["obj"],
                "hoi_err_fusion": m["hoi"],
                "mpjpe": m["mpjpe"],
                "mpjre": m["mpjre"],
                "mpjre_angle": m["mpjre"],
                "root_trans_err": m["root"],
                "root_trans_err_xz": m["root_xz"],
                "root_trans_err_y": m["root_y"],
                "obj_jitter": m["obj_jit_pub"],
                "obj_jitter_raw": m["obj_jit_raw"],
                "jitter": m["hum_jit"],
            }
        },
    }
    (out_dir / "eval.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    (out_dir / "records.json").write_text(json.dumps({"datasets": {ds: seq_records}}, indent=2), encoding="utf-8")
    if save_frames and frame_records:
        fnpz = out_dir / "frames.npz"
        save_frames_npz(fnpz, ds, frame_records)
        if verify_partition:
            pio.join(ds, fnpz)

    print(
        f"[{now()}] B2-Gate DONE {out_dir.relative_to(OUT_ROOT)} in {time.time()-t0:.1f}s | "
        f"Obj={m['obj']:.2f} HOI={m['hoi']:.2f} MPJPE={m['mpjpe']:.2f} Root={m['root']:.2f} "
        f"JitPub={m['obj_jit_pub']:.2f} maxSE2={max_se2:.5f}cm",
        flush=True,
    )
    del test_ds, pred_cache, sample_cache
    torch.cuda.empty_cache()
    return eval_payload


def run_local_t5(device: torch.device, force: bool = False) -> int:
    B2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    imhd_cfg_dir = IMHDFIX / "outputs/imhdfix_20261202/configs"
    imhd_tr = IMHDFIX / "outputs/imhdfix_20261202/train"
    imhd_hp = str(IMHDFIX / "outputs/imhdfix_20261202/inputs/hp_imhd/best.pt")

    specs = []
    # 1. All 5 Main B2-Gate anchors (reusing b2_gate_all25_ckpts/main_*_b2_leaky.pt)
    for ds in ("pahoi", "imhd", "hodome", "behave", "omomo"):
        if ds == "imhd":
            ot_dir = Path(one(str(imhd_tr / "ot_full/*/final_object_trans.pt"))).parent
            cfg_p = str(imhd_cfg_dir / "eval_main__full__imhd.yaml")
            hp_p, vc_p, ot_p = imhd_hp, str(ot_dir / "final_velocity_contact.pt"), str(ot_dir / "final_object_trans.pt")
        else:
            s = parse_spec(f"main__full__{ds}")
            cfg_p, hp_p, vc_p, ot_p = s["config"], s["hp_ckpt"], s["vc_ckpt"], s["ot_ckpt"]
        specs.append({
            "tag": f"full_{ds}",
            "ds": ds,
            "cfg": cfg_p,
            "hp": hp_p,
            "vc": vc_p,
            "ot": ot_p,
            "b2_ckpt": B2_SCRATCH / f"b2_gate_all25_ckpts/main_{ds}_b2_leaky.pt",
            "out_dir": LOCAL_EVALS / f"b2gate_full/{ds}",
        })

    # 2. All 5 x {wo_fusion, wo_state} (reuse existing OMOMO/BEHAVE/HODome B2 ckpts; train IMHD2 & PAHOI!)
    for row in ("wo_fusion", "wo_state"):
        for ds in ("pahoi", "imhd", "hodome", "behave", "omomo"):
            if ds == "imhd":
                ot_dir = Path(one(str(imhd_tr / f"ot_{row}/*/final_object_trans.pt"))).parent
                cfg_p = str(imhd_cfg_dir / f"eval_abl__{row}__imhd.yaml")
                hp_p, vc_p, ot_p = imhd_hp, str(ot_dir / "final_velocity_contact.pt"), str(ot_dir / "final_object_trans.pt")
            else:
                s = parse_spec(f"abl__{row}__{ds}")
                cfg_p, hp_p, vc_p, ot_p = s["config"], s["hp_ckpt"], s["vc_ckpt"], s["ot_ckpt"]
            existing_t1 = B2_SCRATCH / f"b2_gate_t1_ckpts/{row}_{ds}_b2_leaky.pt"
            b2_ckpt = existing_t1 if existing_t1.is_file() else (B2_CKPT_DIR / f"{row}_{ds}_b2_leaky.pt")
            specs.append({
                "tag": f"{row}_{ds}",
                "ds": ds,
                "cfg": cfg_p,
                "hp": hp_p,
                "vc": vc_p,
                "ot": ot_p,
                "b2_ckpt": b2_ckpt,
                "out_dir": LOCAL_EVALS / f"b2gate_t5/{row}/{ds}",
            })

    print(f"[{now()}] local_t5: {len(specs)} B2-Gate pipelines queued.", flush=True)
    for i, sp in enumerate(specs, 1):
        out_dir = sp["out_dir"]
        if (out_dir / "eval.json").is_file() and (out_dir / "frames.npz").is_file() and not force:
            print(f"[{now()}] [{i}/{len(specs)}] SKIP {sp['tag']} (done)", flush=True)
            continue

        ds = sp["ds"]
        print(f"[{now()}] [{i}/{len(specs)}] START {sp['tag']} ...", flush=True)
        cfg = load_config(sp["cfg"])
        cfg.enable_ot_refine = True
        cfg.refine_coord_frame = "world"
        train_dir, test_dir = t1.resolve_ds_dirs(cfg, ds)
        bm_type = cfg.datasets[ds]["body_model_type"]
        cfg.body_model_path = cfg.body_model_paths[bm_type]

        model = load_model(
            cfg,
            device,
            no_trans=False,
            module_paths={"human_pose": sp["hp"], "velocity_contact": sp["vc"], "object_trans": sp["ot"]},
            object_trans_arch="v2",
            velocity_contact_arch="v5",
        )
        model.eval()

        ck_path: Path = sp["b2_ckpt"]
        if ck_path.is_file():
            pos_head, vel_head, _ = load_b2_heads(ck_path, device)
            print(f"  Loaded existing B2-Gate ckpt: {ck_path.name}", flush=True)
        else:
            target_wins = 6000 if ds in ("imhd", "pahoi", "hodome") else 10000
            tr_buf, _ = t1.extract_windows_single_ds(model, cfg, ds, train_dir, device, target_wins=target_wins)
            pos_head, vel_head = t1.train_b2_135([tr_buf], [1.0], device, steps=3000, batch_size=512)
            torch.save(
                {"pos_head": pos_head.state_dict(), "vel_head": vel_head.state_dict(), "gamma": b2.LEAKY_GAMMA},
                str(ck_path),
            )
            del tr_buf
            print(f"  Trained & saved B2-Gate ckpt: {ck_path.name}", flush=True)

        evaluate_b2gate(
            model,
            cfg,
            ds,
            test_dir,
            pos_head,
            vel_head,
            out_dir,
            device,
            save_frames=True,
            verify_partition=True,
        )
        del model, pos_head, vel_head
        torch.cuda.empty_cache()

    print(f"[{now()}] ALL local_t5 B2-Gate runs FINISHED!", flush=True)
    return 0


def _remap_colab_path(p: str | None) -> str | None:
    if not p:
        return p
    if p.startswith("/content/IMUHOI/"):
        rel = p[len("/content/IMUHOI/"):]
        if "processed_seg_data_IMHD_synth" in rel:
            return str(IMHD_SIM_TRAIN)
        if "processed_split_data_IMHD_real" in rel:
            return str(IMHD_REAL_TEST)
        return str(WS / rel)
    return p


def run_colab_attach(device: torch.device, force: bool = False) -> int:
    """Attach Route B2-Gate (135D) to every synced Colab imuhoipp_se2 run with joint weights."""
    B2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if not COLAB_RUNS.is_dir():
        print(f"[{now()}] No Colab runs dir yet: {COLAB_RUNS}", flush=True)
        return 0

    candidates = []
    for run_dir in sorted(COLAB_RUNS.iterdir()):
        jdir = run_dir / "joint"
        ot_ckpt = jdir / "final_object_trans.pt"
        vc_ckpt = jdir / "final_velocity_contact.pt"
        cfg_yaml = jdir / "config.yaml"
        if not (ot_ckpt.is_file() and vc_ckpt.is_file() and cfg_yaml.is_file()):
            continue
        candidates.append((run_dir, cfg_yaml, vc_ckpt, ot_ckpt))

    print(f"[{now()}] colab_attach: found {len(candidates)} completed Colab joint runs.", flush=True)
    for run_dir, cfg_yaml, vc_ckpt, ot_ckpt in candidates:
        name = run_dir.name
        cfg = load_config(str(cfg_yaml))
        meta = getattr(cfg, "_meta", {}) or {}
        dataset_key = str(meta.get("dataset_key", ""))
        # Infer canonical ds_name reliably from dataset_key / run_dir.name (cfg.datasets contains all base datasets!)
        if dataset_key.startswith("omomo") or "omomo" in name:
            ds = "omomo"
        elif dataset_key.startswith("behave") or "behave" in name:
            ds = "behave"
        elif dataset_key.startswith("hodome") or "hodome" in name:
            ds = "hodome"
        elif dataset_key.startswith("imhd") or "imhd" in name:
            ds = "imhd"
        elif dataset_key.startswith("pahoi") or "pahoi" in name:
            ds = "pahoi"
        else:
            raise ValueError(f"Cannot infer dataset name for {name} (dataset_key={dataset_key!r})")
        ds_entry = cfg.datasets[ds]
        train_dir = Path(_remap_colab_path(ds_entry["train_path"]))
        eval_default = Path(_remap_colab_path(ds_entry.get("full_sequence_test_path") or ds_entry["test_path"]))
        hp_ckpt = _remap_colab_path(cfg.pretrained_modules.get("human_pose"))
        if not hp_ckpt or not Path(hp_ckpt).is_file():
            # Fallback to frozen_hp mapping
            if name.startswith("omomo_iso"):
                hp_ckpt = str(COLAB_RUNS / "omomo_iso_shared/hp/final.pt")
            elif name.startswith("behave_xsub"):
                hp_ckpt = str(COLAB_RUNS / "behave_xsub_shared/hp/final.pt")
            else:
                hp_ckpt = str(WS / f"inputs/frozen_hp/hp_{ds}.pt")
                if not Path(hp_ckpt).is_file():
                    if ds == "imhd":
                        hp_ckpt = str(IMHDFIX / "outputs/imhdfix_20261202/inputs/hp_imhd/best.pt")
                    else:
                        hp_ckpt = parse_spec(f"main__full__{ds}")["hp_ckpt"]

        if name == "omomo_iso_imuhoipp_se2":
            split_root = OUT_ROOT / "splits/omomo_iso"
            eval_targets = [
                ("b2gate_eval_all", split_root / "test"),
                ("b2gate_eval_unseen_sub", split_root / "test_unseen_sub"),
                ("b2gate_eval_unseen_obj", split_root / "test_unseen_obj"),
                ("b2gate_eval_unseen_both", split_root / "test_unseen_both"),
            ]
        else:
            eval_targets = [("b2gate_eval", eval_default)]

        if all((run_dir / tag / "eval.json").is_file() for tag, _ in eval_targets) and not force:
            print(f"[{now()}] SKIP {name} (B2-Gate evals already done)", flush=True)
            continue

        print(f"[{now()}] ATTACH B2-Gate -> {name} (ds={ds}, train={train_dir})", flush=True)
        # Keep cfg.refine_coord_frame as stored in config.yaml ('se2') so refine_head loads cleanly,
        # while B2-Gate extracts strictly with enable_refine=False and evaluates from stage1_*!
        bm_type = ds_entry["body_model_type"]
        cfg.body_model_path = cfg.body_model_paths[bm_type]
        for dk in list(cfg.datasets.keys()):
            for pk in ("train_path", "test_path", "debug_path", "full_sequence_test_path"):
                if pk in cfg.datasets[dk]:
                    cfg.datasets[dk][pk] = _remap_colab_path(cfg.datasets[dk][pk])

        model = load_model(
            cfg,
            device,
            no_trans=False,
            module_paths={"human_pose": hp_ckpt, "velocity_contact": str(vc_ckpt), "object_trans": str(ot_ckpt)},
            object_trans_arch="v2",
            velocity_contact_arch="v5",
        )
        model.eval()

        ck_path = run_dir / "b2gate_135_ckpt.pt"
        if ck_path.is_file() and not force:
            pos_head, vel_head, _ = load_b2_heads(ck_path, device)
            print(f"  Loaded cached {ck_path.name}", flush=True)
        else:
            target_wins = 6000 if ds in ("imhd", "pahoi", "hodome") else 10000
            tr_buf, _ = t1.extract_windows_single_ds(model, cfg, ds, train_dir, device, target_wins=target_wins)
            pos_head, vel_head = t1.train_b2_135([tr_buf], [1.0], device, steps=3000, batch_size=512)
            torch.save(
                {"pos_head": pos_head.state_dict(), "vel_head": vel_head.state_dict(), "gamma": b2.LEAKY_GAMMA},
                str(ck_path),
            )
            del tr_buf

        for eval_tag, tdir in eval_targets:
            out_dir = run_dir / eval_tag
            if (out_dir / "eval.json").is_file() and not force:
                continue
            evaluate_b2gate(
                model,
                cfg,
                ds,
                tdir,
                pos_head,
                vel_head,
                out_dir,
                device,
                save_frames=True,
                verify_partition=False,
            )

        del model, pos_head, vel_head
        torch.cuda.empty_cache()

    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local_t5", "colab_attach"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.mode == "local_t5":
        return run_local_t5(device, force=args.force)
    return run_colab_attach(device, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
