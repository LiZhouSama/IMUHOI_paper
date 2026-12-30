"""Any real capture of demo/captures_corrected: predictions of both methods, calibrated camera, video frames and shading.

Generalises overlay_lib.py (bag_003 only). Camera: x_cam = R_cw (X + w(t)) + t_cw from the visual-GT session's camera_calib.json.
Both methods live in their own inertial world; `shift` moves a method by one translation per frame that puts its root on the Xsens root
(display alignment only, the hand-object geometry is untouched), plus an optional fitted offset `reg`.
"""
import json, os, subprocess, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
from pathlib import Path
import cv2, numpy as np, torch, trimesh
from scipy.spatial.transform import Rotation
ROOT_DIR = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR/"demo")]
from backend.inference.imuhoi_runner import _torch_load_compat as L
from human_body_prior.body_model.body_model import BodyModel
CAP = ROOT_DIR/"demo/captures_corrected"; VIS = ROOT_DIR/"demo/captures/visual_gt_poses"; VID = ROOT_DIR/"demo/captures/videos/capture_trimmed"
MESH = ROOT_DIR/"demo/profiles/meshes"; OUT = ROOT_DIR/"outputs/intro_fig_20261223"
BM = BodyModel(bm_fname=str(ROOT_DIR/"datasets/smpl_models/smplh/neutral/model.npz"), num_betas=16); FACES = BM.f.numpy()
NAMES = {}                                                                  # take name -> (class, take id), from the video files
for p in sorted(VID.glob("*/*__*.mp4")): n, i = p.stem.split("__"); NAMES[n] = (p.parent.name, i)
_mesh = {}
def mesh(n):
    if n not in _mesh: _mesh[n] = trimesh.load(MESH/f"{n}.obj", force="mesh", process=False)
    return _mesh[n]
def body_verts(root, pose63, trans):
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    root, pose63, trans = t(root).reshape(-1,3), t(pose63).reshape(-1,63), t(trans).reshape(-1,3)
    return BM(root_orient=root, pose_body=pose63, pose_hand=torch.zeros(len(root),90), trans=trans).v.detach().numpy()

class Take:
    def __init__(s, name, gt=True):
        s.name = name; s.cls, s.id = NAMES[name]; suf = "_center" if s.cls == "badmin" else ""; ex = CAP/s.id
        s.ours, s.src = L(ex/f"exports/{name}{suf}_infer.pt", "cpu"), L(ex/f"exports/{name}{suf}.pt", "cpu"); p = sorted((ex/"imuhoi").glob("*_infer.pt")); s.ih = L(p[0], "cpu") if p else None
        s.mesh = mesh(s.cls+suf); c = json.loads((VIS/".cache"/f"{name}__{s.id}"/"camera_calib.json").read_text()); s.cal = c
        s.K, s.dist, s.Rc, s.tc, s.w, s.toff = (np.array(c[k], float) for k in ("K","dist","R_cw","t_cw","world_offset","time_offset_s"))
        s.xroot = s.src["trans"].numpy(); s.J = s.src["position_global_full_gt_world"].numpy(); s.T = len(s.xroot); s.reg = {}; s._f = {}
        P = {"ours": s.ours, "ih": s.ih}; s.obj = {k: v["pred_obj_trans"].numpy() for k, v in P.items() if v}; s.rot = {k: v["pred_obj_rot"].numpy() for k, v in P.items() if v}
        s.palm = {k: v["pred_palms"].numpy().reshape(-1,2,3) for k, v in P.items() if v}; s.con = {k: v["pred_contact"].numpy() for k, v in P.items() if v}
        s.root = {k: (v["root_trans"] if "root_trans" in v else v["pred_trans"]).numpy() for k, v in P.items() if v}
        s.gt = None
        if gt:
            g = sorted((VIS/s.cls).glob(f"{name}__{s.id}_*visual_gt.pt")); g = [p for p in g if "tb100rotfix" in p.name] or [p for p in g if "vlmphys" in p.name] or g; s.gtname = g[-1].name; s.gt = L(g[-1], "cpu")
    def wo(s, f): return s.w[f] if s.w.ndim == 2 else s.w
    def cam(s, X, f): return (np.asarray(X, float)+s.wo(f))@s.Rc.T+s.tc
    def uv(s, X, f): c = s.cam(X, f); return c[...,:2]/c[...,2:]*s.K[0,0]+s.K[:2,2]
    def shift(s, m, f): return s.xroot[f]-s.root[m][f]+s.reg.get(m, {}).get(f, 0.)
    def body(s, m, f):
        """World vertices of the body of method m ('ours', 'ih' or the measured 'xsens') in the Xsens world."""
        if m == "xsens" or (m == "ours" and "local_quats_xyzw" in s.ours):
            q = (s.src if m == "xsens" else s.ours)["local_quats_xyzw"].numpy()[f]; a = Rotation.from_quat(q).as_rotvec(); r = s.xroot[f] if m == "xsens" else s.root[m][f]; v = body_verts(a[0], a[1:22], r)[0]
        else: v = body_verts(s.ih["pred_root_orient"][f], s.ih["pred_pose_body"][f], s.root[m][f])[0]
        return v if m == "xsens" else v+s.shift(m, f)
    def object(s, m, f, at=None): return s.mesh.vertices@s.rot[m][f].T+s.obj[m][f]+s.shift(m, f if at is None else at)
    def frame(s, f):
        """Undistorted RGB video frame of capture frame f; the trimmed videos run at 60 Hz."""
        if f not in s._f:
            n = max(int(round((f/30+float(s.toff))*60)), 0); t = n/60; a = max(t-1.5, 0); p = VID/s.cls/f"{s.name}__{s.id}.mp4"
            raw = subprocess.check_output(["ffmpeg","-v","error","-ss",f"{a:.5f}","-i",str(p),"-ss",f"{t-a+1e-4:.5f}","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"])
            s._f[f] = cv2.undistort(np.frombuffer(raw, np.uint8).reshape(1080,1920,3), s.K, s.dist, None, s.K)
        return s._f[f]
