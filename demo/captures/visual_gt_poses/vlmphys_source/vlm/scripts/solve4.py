"""VLM-semantics + physics object pose for takes where the silhouette pipeline failed (v4: physical rotation model).

Rotation   : R(t) = Ry(psi) R_tb(t + a0 + rel t) Exp(m), read from the joint fit of rot_fit.py and fixed here.
             rel = clock-rate error of the export (device clocks), a0 = residual offset (hand/object gyro matching),
             psi = heading offset of the take (IMU prior + VLM points), m = sensor mount, shared by the takes of an object.
Semantics  : GPT-6.3-astra / Claude consensus at 1 Hz (held/resting, hands, head-on-floor, 2D head and butt points)
Physics    : Xsens 17-IMU palms grasp the handle segment; mop head on the floor when labelled; no floor penetration;
             while the object does not turn for a second it has one position in the room (v4.1: hard constraint, room frame);
             labelled rest and motion are smooth.
Never read : obj_trans, obj_trans_init, obj_imu, obj_vel, contact_init, calibration, *_infer.pt.
             (obj_trans_init is read only after solving, for the independent check.)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

REPO = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(REPO / "demo"))
sys.path.insert(0, str(REPO))
sys.path[:0] = ["/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading", "/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm/scripts"]

from visual_gt import PIPELINE_VERSION  # noqa: E402
from visual_gt.camera_calib import CameraCalibration  # noqa: E402
from visual_gt.inputs import load_strict_visual_inputs_with_audit, resolve_mesh_path, resolve_take  # noqa: E402
from visual_gt.pose_optimizer import PoseOptConfig, still_runs  # noqa: E402
import vlm_labels  # noqa: E402

VLM = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/vlm")
OUT_ROOT = REPO / "demo/captures/visual_gt_poses"
GEOM = {
    # The cloth head deforms on the floor: its visible centre lies on the pole axis ~0.62 m from the sensor, about 3 cm
    # above the floor; only the rigid pole is used for floor penetration.
    "mob": dict(handle=(-0.48, 0.57), axis_yz=(0.0, -0.0225), head=(-0.62, 0.0, -0.0225), butt=(0.57, 0.0, -0.0225),
                head_x_max=-0.48, grip_center=0.30, rigid_only=True, head_point_floor=0.03),
    "badmin": dict(handle=(0.46, 0.65), axis_yz=(0.0, -0.007), head=(0.11, 0.0, -0.007), butt=(0.65, 0.0, -0.007),
                   head_x_max=0.24, grip_center=0.56),
}
STRIDE = 3


def gm(x2, cap):
    return x2 / (1.0 + x2 / cap)


def ry_np(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def object_states(frames, labels, lab_frames, R, thr_deg=1.5, reach=90):
    """Contact and rest at the 10 Hz keyframes from the labels at 1 Hz and the object rotation.

    static: the object does not move. A labelled rest period is extended in both directions as long as the rotation stays
            within thr_deg of its resting value, so it also covers the time when a hand already holds the still object.
    held  : the label of the nearest labelled frame; between a resting and a held label the hand counts as holding from the
            onset of motion on (or, without a visible motion, next to the held label only).
    Returns held, static and the id of the rest period (-1 outside)."""
    T = len(R)
    ang = lambda f, f0: np.degrees(np.arccos(np.clip((np.einsum("tij,ij->t", R[f], R[f0]) - 1) / 2, -1, 1)))
    h = [labels[int(f)]["held"] for f in lab_frames]
    sid = np.full(len(frames), -1)
    i, n = 0, 0
    while i < len(h):
        if h[i] is not False:
            i += 1
            continue
        j = i
        while j + 1 < len(h) and h[j + 1] is False and ang(np.array([lab_frames[j + 1]]), lab_frames[j])[0] < 3 * thr_deg:
            j += 1
        a, b = int(lab_frames[i]), int(lab_frames[j])
        back, fwd = np.arange(a, max(a - reach, 0) - 1, -1), np.arange(b, min(b + reach, T - 1) + 1)
        off = ang(back, a) > thr_deg
        a = int(back[off.argmax() - 1]) if off.any() else int(back[-1])
        off = ang(fwd, b) > thr_deg
        b = int(fwd[off.argmax() - 1]) if off.any() else int(fwd[-1])
        sid[(frames >= a) & (frames <= b) & (sid < 0)] = n
        n += 1
        i = j + 1
    near = np.abs(lab_frames[None] - frames[:, None]).argmin(1)
    held = np.array([h[k] is True for k in near])
    for i in range(len(h) - 1):
        if h[i] is None or h[i + 1] is None or h[i] == h[i + 1]:
            continue
        a, b = lab_frames[i], lab_frames[i + 1]
        k = (frames > a) & (frames < b)
        moving = k & (sid < 0)
        close = np.abs(frames - (b if h[i + 1] else a)) <= 3
        held[k] = moving[k] | close[k]
    return held, sid >= 0, sid


def solve(query: str, holdout: float, seed: int, iters: int, rotfit: dict, device: torch.device) -> dict:
    take = resolve_take(query)
    cls = take.obj_cls
    g = GEOM[cls]
    inputs, audit = load_strict_visual_inputs_with_audit(take.pt_path, allow_tb100_rot=True)
    T = int(inputs["num_frames"])
    R_tb = inputs["obj_rot"].numpy().astype(np.float64)
    corr = None
    if rotfit is not None:
        from rotfix import retime
        from scipy.spatial.transform import Rotation as SRot
        corr = rotfit["takes"][take.seq_name]
        R_tb = np.einsum("ij,tjk,kl->til", ry_np(np.radians(corr["psi_deg"])), retime(R_tb, corr["a0"], corr["rel"]),
                         SRot.from_rotvec(np.radians(rotfit["mount_rotvec_deg"])).as_matrix())
    joints = inputs["position_global_full_gt_world"].numpy().astype(np.float64)
    calib = CameraCalibration.from_json(OUT_ROOT / ".cache" / take.stem / "camera_calib.json")
    labels = {r["frame"]: r for r in vlm_labels.load(take.stem, cls)}
    lab_frames = np.array(sorted(labels))
    frames = np.arange(0, T, STRIDE)
    K = len(frames)
    near = lab_frames[np.abs(lab_frames[None] - frames[:, None]).argmin(1)]
    state = [labels[int(f)] for f in near]
    held, rest, static_id = object_states(frames, labels, lab_frames, R_tb)
    # Keyframes of one still run share one node, i.e. one position in the room; every other keyframe has its own node.
    still = still_runs(R_tb, PoseOptConfig())
    run_of = np.full(K, -1)
    for n, (a, b) in enumerate(still):
        run_of[(frames >= a) & (frames < b)] = n
    first = {}
    node_np = np.array([first.setdefault(int(run_of[k]) if run_of[k] >= 0 else -1 - k, len(first)) for k in range(K)])
    hmap = {"held_right": ["R"], "held_left": ["L"], "held_both": ["L", "R"]}
    hands = np.zeros((K, 2), bool)
    for k, s in enumerate(state):
        hs = set(s["hands"]) or (set(hmap.get(s["gpt_state"], [])) | set(hmap.get(s["claude_state"], [])))
        hands[k] = ["L" in hs and held[k], "R" in hs and held[k]]
    floor = np.array([bool(s["head_on_floor"]) for s in state]) if cls == "mob" else np.zeros(K, bool)

    rng = np.random.default_rng(seed)
    kp = []
    for f in lab_frames:
        k = int(np.searchsorted(frames, f))
        if k >= K or frames[k] != f:
            continue
        r = labels[int(f)]
        ho = bool(rng.random() < holdout)
        for name in ("head", "butt"):
            q = r["pts"].get(name)
            if q is not None:       # n = image normal of the object axis; sp / sa = sigma across / along the axis (px)
                kp.append((k, name, q["uv"], q["n"], q["sp"], q["sa"], ho))

    mesh = trimesh.load(str(resolve_mesh_path(inputs["obj_mesh_path"])), process=False, force="mesh")
    verts = np.asarray(mesh.vertices, np.float64) * float(inputs["obj_mesh_scale"])
    v_all = verts[verts[:, 0] > g["head_x_max"]] if g.get("rigid_only") else verts
    v_all = v_all[np.linspace(0, len(v_all) - 1, min(3000, len(v_all))).astype(int)]
    if "head_point_floor" in g:
        v_head = np.array([g["head"]])
    else:
        v_head = verts[verts[:, 0] < g["head_x_max"]]
        v_head = v_head[np.linspace(0, len(v_head) - 1, min(1500, len(v_head))).astype(int)]
    floor_y = float(g.get("head_point_floor", 0.0))
    fpx, cxy = float(calib.K[0, 0]), calib.K[:2, 2]

    # ---- per-frame linear translation from two 2D points for a given rotation
    def lsq_t(k, Rk, use):
        rows, ys = [], []
        A = calib.R_cw
        for (kk, name, uv, n, sp, sa, ho) in use:
            b = A @ (Rk @ np.array(g[name]) + calib.world_offset[frames[kk]]) + calib.t_cw
            un, vn = (uv[0] - cxy[0]) / fpx, (uv[1] - cxy[1]) / fpx
            m = np.array([un * A[2] - A[0], vn * A[2] - A[1]])
            z = np.array([-(un * b[2] - b[0]), -(vn * b[2] - b[1])])
            for d, sg in ((n, sp), (np.array([-n[1], n[0]]), sa)):
                rows.append(d @ m / sg)
                ys.append(d @ z / sg)
        return np.linalg.lstsq(np.stack(rows), np.array(ys), rcond=None)[0]

    per_k = {}                    # training points per keyframe
    for e in kp:
        if not e[-1]:
            per_k.setdefault(e[0], []).append(e)

    to = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    Rtb = to(R_tb[frames]); palms = to(joints[frames][:, 22:24]); w = to(calib.world_offset[frames])
    R_cw, t_cw, c = to(calib.R_cw), to(calib.t_cw), to(cxy)
    pts = {"head": to(g["head"]), "butt": to(g["butt"])}
    A0, A1 = to([g["handle"][0], *g["axis_yz"]]), to([g["handle"][1], *g["axis_yz"]])
    V_all, V_head = to(v_all), to(v_head)
    tk = to(frames / 30.0)

    # translation init: palm grasp for held frames, keypoint LSQ otherwise, interpolate
    R0 = R_tb[frames]
    t0 = np.full((K, 3), np.nan)
    for k in range(K):
        if held[k] and hands[k].any():
            t0[k] = joints[frames[k]][22:24][hands[k]].mean(0) - R0[k] @ np.array([g["grip_center"], *g["axis_yz"]])
    for k, use in per_k.items():
        if len(use) >= 2 and not np.isfinite(t0[k]).all():
            t0[k] = lsq_t(k, R0[k], use)
    ok = np.isfinite(t0).all(1)
    for d in range(3):
        t0[:, d] = np.interp(np.arange(K), np.flatnonzero(ok), t0[ok, d])

    node = torch.as_tensor(node_np, device=device)
    N = int(node_np.max()) + 1
    room0 = t0 + calib.world_offset[frames]                     # room position = Xsens-world position + world offset w(t)
    seen_kp = np.array([len(per_k.get(k, [])) >= 2 for k in range(K)])
    q0 = np.stack([np.median(room0[(node_np == n) & seen_kp] if ((node_np == n) & seen_kp).any() else room0[node_np == n], axis=0) for n in range(N)])
    q = to(q0).clone().requires_grad_(True)
    position = lambda q: q[node] - w                            # node positions in the room -> keyframe positions in the Xsens world
    kp_k = torch.as_tensor([e[0] for e in kp], device=device)
    kp_P = torch.stack([pts[e[1]] for e in kp]) if kp else torch.zeros(0, 3, device=device)
    kp_uv = to(np.array([e[2] for e in kp])); kp_n = to(np.array([e[3] for e in kp]))
    kp_sp, kp_sa = to([e[4] for e in kp]), to([e[5] for e in kp])
    kp_train = torch.as_tensor([not e[-1] for e in kp], device=device)
    rest_t, floor_t, hands_t = (torch.as_tensor(x, device=device) for x in (rest, floor, hands))
    sid = torch.as_tensor(static_id, device=device)
    rest_pair = rest_t[1:] & (sid[1:] == sid[:-1]) & (node[1:] != node[:-1])

    def project(k_idx, P):
        cam = (P + w[k_idx]) @ R_cw.T + t_cw
        return cam[..., :2] / cam[..., 2:].clamp(min=0.2) * fpx + c

    def energy(t, kp_scale=1.0):
        R = Rtb
        terms = {}
        A = torch.einsum("kij,j->ki", R, A0) + t
        B = torch.einsum("kij,j->ki", R, A1) + t
        ab = B - A
        u = (((palms - A[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(-1, keepdim=True)).clamp(0, 1)
        d = (palms - (A[:, None] + u[..., None] * ab[:, None])).norm(dim=-1)
        # palm joint to pole axis: ~4 cm, sigma 5 cm covers palm-joint offset and Xsens-to-video registration
        terms["grip"] = (gm(((d - 0.04).clamp(min=0) / 0.05) ** 2, 25.0) * hands_t).sum()
        P = torch.einsum("nij,nj->ni", R[kp_k], kp_P) + t[kp_k]
        d2 = project(kp_k, P) - kp_uv
        across, along = (d2 * kp_n).sum(-1) / kp_sp, (d2[:, 1] * kp_n[:, 0] - d2[:, 0] * kp_n[:, 1]) / kp_sa
        terms["kp"] = (gm((across ** 2 + along ** 2) / kp_scale ** 2, 25.0) * kp_train).sum()
        y_all = torch.einsum("kij,vj->kvi", R, V_all)[..., 1] + t[:, 1:2]
        low_all = y_all.min(dim=1).values
        terms["floor_pen"] = ((-low_all).clamp(min=0) / 0.01).pow(2).sum()
        if floor.any():
            y_h = torch.einsum("kij,vj->kvi", R, V_head)[..., 1] + t[:, 1:2]
            low_h = y_h.min(dim=1).values
            terms["floor_contact"] = (gm(((low_h - floor_y) / 0.03) ** 2, 25.0) * floor_t).sum()
        room = t + w
        dv = room[1:] - room[:-1]
        terms["rest"] = ((dv.pow(2).sum(-1) / 0.003 ** 2) * rest_pair).sum()
        acc = room[2:] - 2 * room[1:-1] + room[:-2]
        terms["smooth"] = gm(acc.pow(2).sum(-1) / 0.03 ** 2, 9.0).sum()
        return sum(terms.values()), terms

    params = [q]
    for scale, n in ((4.0, iters // 3), (1.0, iters - iters // 3)):
        opt = torch.optim.Adam([{"params": [q], "lr": 0.01}])
        for i in range(n):
            opt.zero_grad()
            e, _ = energy(position(q), scale)
            e.backward()
            opt.step()
    lb = torch.optim.LBFGS(params, lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        e, _ = energy(position(q))
        e.backward()
        return e
    lb.step(closure)

    with torch.no_grad():
        t = position(q)
        e, terms = energy(t)
        R = Rtb
        P = torch.einsum("nij,nj->ni", R[kp_k], kp_P) + t[kp_k]
        err_px = (project(kp_k, P) - kp_uv).norm(dim=-1).cpu().numpy()
        A = torch.einsum("kij,j->ki", R, A0) + t
        B = torch.einsum("kij,j->ki", R, A1) + t
        ab = B - A
        u = (((palms - A[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(-1, keepdim=True)).clamp(0, 1)
        dgrip = (palms - (A[:, None] + u[..., None] * ab[:, None])).norm(dim=-1).cpu().numpy()
        low_h = (torch.einsum("kij,vj->kvi", R, V_head)[..., 1] + t[:, 1:2]).min(1).values.cpu().numpy()
    t_key = t.detach().cpu().numpy().astype(np.float64)
    room_key = t_key + calib.world_offset[frames]
    t_full = np.stack([np.interp(np.arange(T), frames, room_key[:, d]) for d in range(3)], 1) - calib.world_offset[:T]
    R_full = R_tb

    is_tr = np.array([not e[-1] for e in kp])
    kinds = np.where(rest, 2, np.where(held, 1, 0))
    rest_id = static_id

    src = torch.load(str(take.pt_path), map_location="cpu")         # independent check only, after solving
    anchor = src["obj_trans_init"].numpy().astype(np.float64)
    t0_off = float(np.linalg.norm(t_full[0] - anchor) * 100.0)
    report = dict(
        take=take.stem, corrected=corr is not None, frames=K, held_kf=int(held.sum()), rest_kf=int(rest.sum()), held_and_still_kf=int((held & rest).sum()), rest_periods=int(static_id.max() + 1),
        still_runs=[list(r) for r in still], uncertain_kf=int((~held & ~rest).sum()), keypoints=len(kp), holdout_points=int((~is_tr).sum()),
        kp_err_train_px_med=float(np.median(err_px[is_tr])),
        kp_err_holdout_px_med=float(np.median(err_px[~is_tr])) if (~is_tr).any() else None,
        kp_err_holdout_px_p90=float(np.percentile(err_px[~is_tr], 90)) if (~is_tr).any() else None,
        grip_dist_cm_med=float(np.median(dgrip[hands]) * 100), grip_dist_cm_p90=float(np.percentile(dgrip[hands], 90) * 100),
        head_floor_cm_med=float(np.median(np.abs(low_h[floor] - floor_y)) * 100) if floor.any() else None,
        rotation_correction=None if corr is None else dict(
            heading_offset_deg=corr["psi_deg"], heading_offset_imu_only_deg=corr["psi_imu"],
            mount_rotvec_deg=rotfit["mount_rotvec_deg"], clock_rate_error_ms_per_s=1000.0 * corr["rel"],
            tb100_lag_ms_start=1000.0 * corr["a0"], tb100_lag_ms_end=1000.0 * (corr["a0"] + corr["rel"] * T / 30.0)),
        t0_offset_vs_physical_anchor_cm=t0_off,
        energy={k: round(float(v), 2) for k, v in terms.items()})
    return dict(report=report, take=take, inputs=inputs, audit=audit, calib=calib, T=T, R_full=R_full, t_full=t_full,
                frames=frames, kinds=kinds, rest_id=rest_id)


def save(res: dict) -> Path:
    from pytorch3d.transforms import matrix_to_rotation_6d
    take, inputs, calib, T, frames = res["take"], res["inputs"], res["calib"], res["T"], res["frames"]
    R = torch.from_numpy(res["R_full"].astype(np.float32))
    f32 = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32))
    payload = dict(
        obj_rot=R, obj_trans=f32(res["t_full"]), obj_rot_6d=matrix_to_rotation_6d(R),
        camera_K=f32(calib.K), camera_R_cw=f32(calib.R_cw), camera_t_cw=f32(calib.t_cw), camera_dist=f32(calib.dist),
        camera_world_offset=f32(calib.world_offset), camera_time_offset_s=float(calib.time_offset_s),
        per_frame_iou=torch.full((T,), float("nan")), per_frame_depth_err_m=torch.full((T,), float("nan")),
        keyframe_indices=torch.from_numpy(frames.astype(np.int64)), mask_conf=torch.ones(len(frames)),
        kind=torch.from_numpy(res["kinds"].astype(np.int64)), rest_id=torch.from_numpy(res["rest_id"].astype(np.int64)),
        obj_name=str(inputs["obj_name"]), obj_mesh_path=str(inputs["obj_mesh_path"]), obj_mesh_scale=float(inputs["obj_mesh_scale"]),
        seq_name=take.seq_name, take_id=take.take_id, num_frames=T, fps=float(inputs["fps"]),
        strict_imu_free=False, strict_translation_free=True, pose_mode="tb100_rot_clock_heading_mount_corrected_vlm_physics",
        rotation_source="Ry(psi) R_tb100(t + a0 + rel t) Exp(m): device clocks, hand/object IMU heading, VLM 2D points",
        translation_source="vlm_consensus_2d_points + xsens_palm_grasp + floor_contact",
        pipeline_version=PIPELINE_VERSION + "+vlmphys-0.4.1", strict_load_audit=dataclasses.asdict(res["audit"]),
        diagnostics=dict(pose=dict(keyframe_iou=[float("nan")] * len(frames)), vlm_physics=res["report"]))
    path = OUT_ROOT / take.obj_cls / f"{take.stem}_vlmphys_visual_gt.pt"
    torch.save(payload, str(path))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", nargs="+", required=True)
    ap.add_argument("--rot-train", required=True, help="rot_fit.py result without the held-out frames")
    ap.add_argument("--rot-all", required=True, help="rot_fit.py result with all labelled frames")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train, final = json.loads(Path(a.rot_train).read_text()), json.loads(Path(a.rot_all).read_text())
    log = {}
    for q in a.takes:
        base = solve(q, a.holdout, 0, a.iters, None, dev)["report"]
        ho = solve(q, a.holdout, 0, a.iters, train, dev)["report"]
        full = solve(q, 0.0, 0, a.iters, final, dev)
        r = full["report"]
        r["holdout_check"] = {k: ho[k] for k in ("kp_err_holdout_px_med", "kp_err_holdout_px_p90", "holdout_points")}
        r["holdout_check_uncorrected"] = {k: base[k] for k in ("kp_err_holdout_px_med", "kp_err_holdout_px_p90")}
        log[q] = r
        Path(a.out).write_text(json.dumps(log, indent=1))
        where = "" if a.no_save else save(full).name
        print("%-11s held-out px %5.1f / p90 %6.1f (export rotation %6.1f / %6.1f) | grip %4.1f / %4.1f cm | head-floor %s | t0 offset %5.1f cm | %s"
              % (q, ho["kp_err_holdout_px_med"], ho["kp_err_holdout_px_p90"], base["kp_err_holdout_px_med"], base["kp_err_holdout_px_p90"],
                 r["grip_dist_cm_med"], r["grip_dist_cm_p90"], "-" if r["head_floor_cm_med"] is None else "%.1f cm" % r["head_floor_cm_med"],
                 r["t0_offset_vs_physical_anchor_cm"], where), flush=True)
