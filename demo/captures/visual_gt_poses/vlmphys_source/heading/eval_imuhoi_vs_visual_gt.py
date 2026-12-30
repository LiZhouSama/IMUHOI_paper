"""Evaluate IMU-HOI++ online inference against the fixed-TB100-rotation visual GT.

GT object translation : demo/captures/visual_gt_poses/<cls>/<stem>_tb100rot_visual_gt.pt (RGB + Xsens + mesh,
                        rotation fixed to TB100 obj_rot, translation never read from the capture)
GT human              : Xsens MVN 17-IMU retarget in the capture .pt
GT contact labels     : regenerated from (visual-GT obj_trans, TB100 obj_rot, Xsens joints) with the exact training
                        label pipeline of process/preprocess.py (compute_improved_contact_labels ->
                        postprocess_contact_labels(30, 30) -> remove_short_contact_runs, no bimanual resolution)
Prediction            : <stem>_infer.pt (online, window 60, lookahead 10)

Metric definitions mirror eval_IMUHOI.py / utils/hoi_metrics.py (contact_palm protocol).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from sklearn.metrics import f1_score, precision_score, recall_score

REPO = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "demo"))

import process.preprocess as pp  # noqa: E402
from utils.hoi_metrics import (compute_contact_subset_errors, compute_hoi_error_at_gt_contact,  # noqa: E402
                               hoi_window_errors)
from visual_gt.inputs import resolve_mesh_path, resolve_take  # noqa: E402

OUT = Path(__file__).resolve().parent
FPS = 30.0


def native_geometry_loader(mesh_path: Path, scale: float, max_vertices: int = 4096):
    mesh = trimesh.load(str(mesh_path), process=False, force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64) * scale
    if len(v) > max_vertices:
        v = v[np.linspace(0, len(v) - 1, max_vertices).astype(np.int64)]
    v_t = torch.from_numpy(v).float()

    def load(obj_name, obj_rot, obj_trans, obj_scale=None, obj_geo_root=None, device="cpu", max_vertices=None,
             max_faces=None):
        R = obj_rot.float().cpu()
        t = obj_trans.float().cpu()
        return (torch.einsum("tij,vj->tvi", R, v_t) + t[:, None]).to(device), np.zeros((0, 3), np.int64)

    return load


def gt_contact_labels(obj_trans, obj_rot, joints24, mesh_path, scale):
    pp.load_object_geometry = native_geometry_loader(mesh_path, scale)
    T = obj_trans.shape[0]
    l_raw, r_raw, o_raw = pp.compute_improved_contact_labels(
        obj_trans, obj_rot, torch.ones(T), joints24, "native", "native", torch.device("cpu"), T)
    l = pp.postprocess_contact_labels(l_raw, max_hole_frames=30, min_contact_frames=30)
    r = pp.postprocess_contact_labels(r_raw, max_hole_frames=30, min_contact_frames=30)
    o = pp.remove_short_contact_runs(o_raw, pp.OBJ_MOVE_MIN_RUN_FRAMES)
    return l.bool(), r.bool(), o.bool()


def canonical_rotvec(R):
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def seq_metrics(pred_obj, gt_obj, pred_hand, gt_hand, gl, gr):
    """Object/HOI metrics of one trajectory, cm."""
    out = {}
    err = torch.linalg.norm(pred_obj - gt_obj, dim=-1)
    out["obj_trans_err"] = err.mean().item() * 100.0
    out["obj_trans_err_t0"] = err[0].item() * 100.0
    out["hoi_err"] = compute_hoi_error_at_gt_contact(pred_obj, gt_obj, pred_hand, gt_hand, gl, gr)
    sub = compute_contact_subset_errors(pred_obj, gt_obj, pred_hand, gt_hand, gl, gr)
    out.update({k: v for k, v in sub.items()})
    rel = torch.stack([torch.linalg.norm((pred_obj - pred_hand[:, h]) - (gt_obj - gt_hand[:, h]), dim=-1)
                       for h in range(2)], dim=-1)
    for k, v in hoi_window_errors(rel, gl, gr).items():
        out["hoi_" + k] = v.mean().item() * 100.0 if v.numel() else float("nan")
    acc = pred_obj[2:] - 2 * pred_obj[1:-1] + pred_obj[:-2]
    out["obj_jitter"] = torch.linalg.norm(acc, dim=-1).mean().item() * 1000.0
    return out


def binary(fn, y, p):
    return float("nan") if np.unique(y).size <= 1 else float(fn(y, p, zero_division=0))


GT_TAG = {"tag": "tb100rot"}


def eval_take(query: str, variant: str = "") -> dict:
    take = resolve_take(query)
    exp = take.pt_path.parent
    src_name = take.pt_path.stem + variant
    src = torch.load(str(exp / f"{src_name}.pt"), map_location="cpu")
    inf = torch.load(str(exp / f"{src_name}_infer.pt"), map_location="cpu")
    vgt = torch.load(str(REPO / "demo/captures/visual_gt_poses" / take.obj_cls / f"{take.stem}_{GT_TAG['tag']}_visual_gt.pt"),
                     map_location="cpu")
    assert vgt["strict_translation_free"] is True
    T = int(min(len(vgt["obj_trans"]), len(inf["pred_obj_trans"]), src["num_frames"]))

    # Object frames: visual GT is in the tip/native frame of the default capture; a variant (badmin _center/_handle)
    # predicts its own origin. Compare in the variant frame: x_gt_variant = c_world - R c_variant.
    mesh_default = resolve_mesh_path(vgt["obj_mesh_path"])
    mesh_var = resolve_mesh_path(src["obj_mesh_path"])
    s_def, s_var = float(vgt["obj_mesh_scale"]), float(src["obj_mesh_scale"])
    vd = np.asarray(trimesh.load(str(mesh_default), process=False, force="mesh").vertices) * s_def
    vv = np.asarray(trimesh.load(str(mesh_var), process=False, force="mesh").vertices) * s_var
    c_def, c_var = 0.5 * (vd.min(0) + vd.max(0)), 0.5 * (vv.min(0) + vv.max(0))

    R_gt = vgt["obj_rot"][:T].double()
    R_var = src["obj_rot"][:T].double()
    R_pred = inf["pred_obj_rot"][:T].double()
    rot_gap_pred = float(np.degrees(np.arccos(np.clip(
        ((R_pred.transpose(1, 2) @ R_var).diagonal(dim1=1, dim2=2).sum(-1).numpy() - 1) / 2, -1, 1))).max())
    # Origin of the variant frame expressed in the default mesh frame is (c_def - c_var) (bbox centres coincide);
    # the GT rotation is used, which also covers GT rotations corrected away from the TB100 input.
    gt_obj = (vgt["obj_trans"][:T].double() + torch.einsum("tij,j->ti", R_gt, torch.from_numpy(c_def - c_var))).float()
    center_gt = vgt["obj_trans"][:T].double() + torch.einsum("tij,j->ti", R_gt, torch.from_numpy(c_def))
    gt_center = center_gt.float()

    joints_gt = src["position_global_full_gt_world"][:T].float()
    joints_pred = inf["pred_joints_24"][:T].float()
    gt_hand, pred_hand = joints_gt[:, 22:24], joints_pred[:, 22:24]
    palms_gap = float((inf["pred_palms"][:T] - pred_hand).abs().max())

    # GT contact from visual GT with the training label pipeline (native geometry of the variant mesh).
    gl, gr, go = gt_contact_labels(gt_obj.double(), R_gt, joints_gt, mesh_var, s_var)

    # Visual-GT reliability: frames whose nearest keyframe had an object mask and visible IoU >= 0.5.
    kf = vgt["keyframe_indices"].numpy()
    conf = vgt["mask_conf"].numpy()
    iou_kf = np.asarray(vgt["diagnostics"]["pose"]["keyframe_iou"], dtype=np.float64)
    near = np.clip(np.searchsorted(kf, np.arange(T)), 0, len(kf) - 1)
    near = np.where(np.abs(kf[np.clip(near - 1, 0, len(kf) - 1)] - np.arange(T)) < np.abs(kf[near] - np.arange(T)),
                    np.clip(near - 1, 0, len(kf) - 1), near)
    reliable = torch.from_numpy((conf[near] > 0) & np.nan_to_num(iou_kf[near] >= 0.5))
    kind_frame = vgt["kind"].numpy()[near]

    res = dict(take=take.stem + variant, model=inf.get("model_name"), T=T, mesh=src["obj_mesh_path"],
               pred_rot_vs_tb100_max_deg=round(rot_gap_pred, 3), pred_palms_vs_joints_max_m=round(palms_gap, 5),
               gt_contact_frames=dict(lhand=int(gl.sum()), rhand=int(gr.sum()), obj=int(go.sum()),
                                      any_hand=int((gl | gr).sum()), bimanual=int((gl & gr).sum())),
               visual_held_vs_obj_contact_agree=float((torch.from_numpy(kind_frame == 1) == go).float().mean()),
               reliable_frames=int(reliable.sum()),
               gt_visible_iou_mean=float(np.nanmean(iou_kf)) if np.isfinite(iou_kf).any() else float("nan"),
               gt_observed_keyframe_share=float((conf > 0).mean()))

    # ---- Human metrics (Xsens GT, independent of the visual GT) ----
    pe, ge = joints_pred[:, :22], joints_gt[:, :22]
    res["mpjpe_cm"] = torch.linalg.norm((pe - pe[:, :1]) - (ge - ge[:, :1]), dim=-1).mean().item() * 100.0
    acc = pe[2:] - 2 * pe[1:-1] + pe[:-2]
    res["jitter"] = torch.linalg.norm(acc, dim=-1).mean().item() * 1000.0
    res["root_trans_err_cm"] = torch.linalg.norm(inf["pred_trans"][:T] - src["trans"][:T], dim=-1).mean().item() * 100.0
    gt_axis = src["pose"][:T, 3:66].reshape(T, 21, 3).numpy()
    pred_axis = inf["pred_pose_body"][:T].reshape(T, 21, 3).numpy()
    ga = canonical_rotvec(Rotation.from_rotvec(gt_axis.reshape(-1, 3)).as_matrix()).reshape(T, 21, 3)
    pa = canonical_rotvec(Rotation.from_rotvec(pred_axis.reshape(-1, 3)).as_matrix()).reshape(T, 21, 3)
    res["mpjre_deg"] = float(np.abs(ga - pa).mean() * 57.2958)
    rel = Rotation.from_rotvec(ga.reshape(-1, 3)).inv() * Rotation.from_rotvec(pa.reshape(-1, 3))
    res["mpjre_geodesic_deg"] = float(np.degrees(rel.magnitude()).mean())

    # ---- Object metrics against visual GT ----
    candidates = {
        "published": inf["pred_obj_trans"][:T].float(),
        "fusion_raw": inf["pred_obj_trans_raw"][:T].float(),
    }
    vel = inf["pred_obj_vel"][:T].float() / FPS
    disp = torch.cat([torch.zeros(1, 3), torch.cumsum(vel, 0)[:-1]], 0)
    candidates["imu_integration"] = src["obj_trans_init"].float()[None] + disp
    candidates["baseline_static_init"] = src["obj_trans_init"].float()[None].expand(T, 3).clone()
    res["object"] = {name: seq_metrics(p, gt_obj, pred_hand, gt_hand, gl, gr) for name, p in candidates.items()}

    # Reliable-frame subset and t0-anchored sensitivity (GT shifted by its own t0 offset to the physical anchor).
    pub = candidates["published"]
    e = torch.linalg.norm(pub - gt_obj, dim=-1)
    res["object"]["published"]["obj_trans_err_reliable"] = e[reliable].mean().item() * 100.0
    res["object"]["published"]["obj_trans_err_held_frames"] = e[torch.from_numpy(kind_frame == 1)].mean().item() * 100.0
    res["object"]["published"]["obj_trans_err_rest_frames"] = e[torch.from_numpy(kind_frame == 2)].mean().item() * 100.0
    offset = src["obj_trans_init"].float() - gt_obj[0]
    res["gt_t0_offset_vs_physical_anchor_cm"] = offset.norm().item() * 100.0
    res["object_t0_anchored_gt"] = seq_metrics(pub, gt_obj + offset, pred_hand, gt_hand, gl, gr)

    # ---- Contact metrics (pred_contact > 0.5 vs regenerated GT) ----
    pc = inf["pred_contact"][:T].numpy() > 0.5
    for name, y, p in (("lhand", gl.numpy(), pc[:, 0]), ("rhand", gr.numpy(), pc[:, 1]), ("obj", go.numpy(), pc[:, 2])):
        y = y.astype(int)
        p = p.astype(int)
        res[f"contact_f1_{name}"] = binary(f1_score, y, p)
        res[f"contact_precision_{name}"] = binary(precision_score, y, p)
        res[f"contact_recall_{name}"] = binary(recall_score, y, p)
    return res


ALL_TAKES = ("box_002 box_003 box_005 box_008 box_009 badmin_002 badmin_003 badmin_005 badmin_006 badmin_007 "
             "bag_001 bag_002 bag_003 bag_004 bag_005 bag_006 chair_001 chair_002 chair_003 chair_004 chair_005 "
             "mob_001 mob_002 mob_003 mob_004 mob_005 mob_006 monitor_001 monitor_002 monitor_003 monitor_004 "
             "monitor_005 monitor_006").split()
# Default policy: the racket is evaluated with its centroid-origin export, all other objects keep their native origin.
DEFAULT_VARIANT = {"badmin": "_center"}


def summarize(rows, out_name):
    keys = ["obj_trans_err", "obj_trans_err_t0", "hoi_err", "hoi_err_bimanual", "hoi_err_single_hand", "hoi_win15",
            "hoi_win30", "obj_jitter"]
    human = ("mpjpe_cm", "mpjre_deg", "jitter", "root_trans_err_cm", "contact_f1_lhand", "contact_f1_rhand",
             "contact_f1_obj", "gt_t0_offset_vs_physical_anchor_cm")
    groups = {"ALL": rows, "GT_OK(IoU>=0.5)": [r for r in rows if r["gt_visible_iou_mean"] >= 0.5]}
    for r in rows:
        groups.setdefault(r["take"].split("_")[0], []).append(r)
    summary = {}
    for g, rs in groups.items():
        if not rs:
            continue
        s = {"n": len(rs)}
        for name in rs[0]["object"]:
            s[name] = {k: float(np.nanmean([r["object"][name][k] for r in rs])) for k in keys}
        s["published"]["obj_trans_err_reliable"] = float(np.nanmean([r["object"]["published"]["obj_trans_err_reliable"] for r in rs]))
        s["t0_anchored_gt"] = {k: float(np.nanmean([r["object_t0_anchored_gt"][k] for r in rs])) for k in ("obj_trans_err", "hoi_err")}
        for k in human + ("gt_visible_iou_mean",):
            s[k] = float(np.nanmean([r[k] for r in rs]))
        summary[g] = s
    (OUT / out_name).write_text(json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="+", default=list(ALL_TAKES))
    ap.add_argument("--badmin-variants", action="store_true", help="also evaluate badmin tip/handle exports")
    ap.add_argument("--out", default="imuhoi_eval_vs_visual_gt_all.json")
    ap.add_argument("--gt-tag", default="tb100rot")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    GT_TAG["tag"] = args.gt_tag
    rows, extra, missing = [], [], []
    for q in args.takes:
        cls = q.split("_")[0]
        try:
            rows.append(eval_take(q, DEFAULT_VARIANT.get(cls, "")))
        except FileNotFoundError as exc:
            missing.append((q, str(exc)))
            continue
        if args.badmin_variants and cls == "badmin":
            for v in ("", "_handle"):
                extra.append(eval_take(q, v))
    if missing:
        print("MISSING:", missing)
    summary = summarize(rows, args.out)
    if extra:
        summarize(extra, args.out.replace(".json", "_badmin_variants.json"))
    rows = rows + extra

    def f(x):
        return "  nan" if x is None or not np.isfinite(x) else f"{x:6.2f}"

    print("\n=== Human (Xsens GT) ===")
    print(f"{'take':48s} MPJPE  MPJRE  geoRE  Jitter RootErr")
    for r in rows:
        print(f"{r['take']:48s} {f(r['mpjpe_cm'])} {f(r['mpjre_deg'])} {f(r['mpjre_geodesic_deg'])} {f(r['jitter'])} {f(r['root_trans_err_cm'])}")
    print("\n=== Object vs visual GT (cm; jitter mm/frame^2) ===")
    print(f"{'take':48s} {'traj':22s} ObjErr  t0Err  HOI   HOIbi  HOIsg  win15  win30  ObjJit  GTIoU")
    for r in rows:
        for name, m in r["object"].items():
            if name != "published" and not args.verbose:
                continue
            print(f"{r['take']:48s} {name:22s} {f(m['obj_trans_err'])} {f(m['obj_trans_err_t0'])} {f(m['hoi_err'])} "
                  f"{f(m['hoi_err_bimanual'])} {f(m['hoi_err_single_hand'])} {f(m['hoi_win15'])} {f(m['hoi_win30'])} {f(m['obj_jitter'])}  {r['gt_visible_iou_mean']:.2f}")
        if not args.verbose:
            continue
        p = r["object"]["published"]
        a = r["object_t0_anchored_gt"]
        print(f"{'':48s} published: reliable {f(p['obj_trans_err_reliable'])} held {f(p['obj_trans_err_held_frames'])} "
              f"rest {f(p['obj_trans_err_rest_frames'])} | GT t0 offset {f(r['gt_t0_offset_vs_physical_anchor_cm'])} | "
              f"t0-anchored GT: ObjErr {f(a['obj_trans_err'])} HOI {f(a['hoi_err'])}")
    print("\n=== Contact (pred_contact>0.5 vs labels regenerated from visual GT) ===")
    for r in rows:
        print(f"{r['take']:48s} F1 L {f(r['contact_f1_lhand'])} R {f(r['contact_f1_rhand'])} Obj {f(r['contact_f1_obj'])} | "
              f"P/R L {f(r['contact_precision_lhand'])}/{f(r['contact_recall_lhand'])} R {f(r['contact_precision_rhand'])}/{f(r['contact_recall_rhand'])} "
              f"| GT frames {r['gt_contact_frames']} | held/objc agree {r['visual_held_vs_obj_contact_agree']:.2f} | "
              f"rot gap {r['pred_rot_vs_tb100_max_deg']} deg, palms gap {r['pred_palms_vs_joints_max_m']} m")

    print("\n=== Summary (mean of per-sequence values; badmin = _center export) ===")
    print(f"{'group':16s} n  GTIoU ObjErr ObjRel  HOI   HOIbi HOIsg win30 ObjJit | static  imuInt | t0off | MPJPE MPJRE Jit  Root | F1 L   R    Obj")
    for g, s in summary.items():
        p = s["published"]
        print(f"{g:16s} {s['n']:2d} {s['gt_visible_iou_mean']:.2f} {f(p['obj_trans_err'])} {f(p['obj_trans_err_reliable'])} {f(p['hoi_err'])} {f(p['hoi_err_bimanual'])} "
              f"{f(p['hoi_err_single_hand'])} {f(p['hoi_win30'])} {f(p['obj_jitter'])} | {f(s['baseline_static_init']['obj_trans_err'])} "
              f"{f(s['imu_integration']['obj_trans_err'])} | {f(s['gt_t0_offset_vs_physical_anchor_cm'])} | {f(s['mpjpe_cm'])} {f(s['mpjre_deg'])} "
              f"{f(s['jitter'])} {f(s['root_trans_err_cm'])} | {s['contact_f1_lhand']:.3f} {s['contact_f1_rhand']:.3f} {s['contact_f1_obj']:.3f}")
    fr = summary["ALL"]["fusion_raw"]
    print(f"ALL fusion_raw: ObjErr {fr['obj_trans_err']:.2f} HOI {fr['hoi_err']:.2f} | t0-anchored GT: "
          f"ObjErr {summary['ALL']['t0_anchored_gt']['obj_trans_err']:.2f} HOI {summary['ALL']['t0_anchored_gt']['hoi_err']:.2f}")


if __name__ == "__main__":
    main()
