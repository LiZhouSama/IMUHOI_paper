"""Overlay of IMU-HOI / IMU-HOI++ predictions on the third-person video of bag_003 with the calibrated tripod camera.

Camera: x_cam = R_cw (X + w(t)) + t_cw, frozen copy of demo/visual_gt's camera_calib.json. Predictions live in each method's own
inertial world, so every method is shifted by one translation per frame that puts its root on the Xsens root (display alignment only).
"""
import json, os, subprocess
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2, numpy as np, pyrender, torch, trimesh
from render_intro import BAG, BM, FACES, D, OBJ, ROOT, PALM, ROT, OUT, EX, VID, human
from backend.inference.imuhoi_runner import _torch_load_compat as L
from scipy.spatial.transform import Rotation
V5 = OUT/"v5"; V5.mkdir(exist_ok=True)
_c = json.loads((V5/"camera_calib_bag003_20261223.json").read_text())
K, DIST, R_CW, T_CW, W_OFF, T_OFF = (np.array(_c[k]) for k in ("K","dist","R_cw","t_cw","world_offset","time_offset_s"))
GT = L(EX/"bag_003.pt", "cpu"); XROOT = GT["trans"].numpy(); XQ = GT["local_quats_xyzw"].numpy()
C = {"ours": D["ours"]["pred_contact"].numpy(), "ih": D["ih"]["contact_prob"].numpy()}
S0 = trimesh.sample.sample_surface(BAG, 20000, seed=0)[0]
_cache = {}
REGFILE = (OUT/"v8" if os.environ.get("INTRO_DATA") == "corrected" else V5)/"registration.json"
REG = {m: {int(k): np.array(v) for k, v in d.items()} for m, d in json.loads(REGFILE.read_text()).items()} if REGFILE.exists() else {}   # world shift per method and frame, see register_frames.py

def frame(f):
    """Undistorted RGB frame (1920 x 1080) that shows capture frame f; the trimmed video runs at 60 Hz."""
    if f not in _cache:
        n = max(int(round((f/30 + float(T_OFF))*60)), 0); t = n/60; a = max(t-1.5, 0)
        raw = subprocess.check_output(["ffmpeg","-v","error","-ss",f"{a:.5f}","-i",str(VID),"-ss",f"{t-a+1e-4:.5f}","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"])
        _cache[f] = cv2.undistort(np.frombuffer(raw, np.uint8).reshape(1080,1920,3), K, DIST, None, K)
    return _cache[f]

def shift(m, f): return XROOT[f] - ROOT[m][f] + REG.get(m, {}).get(f, 0.)
def xsens_body(f):
    aa = torch.tensor(Rotation.from_quat(XQ[f]).as_rotvec(), dtype=torch.float32)
    return BM(root_orient=aa[:1], pose_body=aa[1:22].reshape(1,63), pose_hand=aa[22:].reshape(1,90), trans=torch.tensor(XROOT[f:f+1], dtype=torch.float32)).v[0].detach().numpy()
def body_v(m, f): return xsens_body(f) if m == "xsens" else human(m, f) + shift(m, f)
def bag_v(m, f, at=None):
    """Bag vertices at frame f, registered with the display shift of frame `at` (default f)."""
    return BAG.vertices @ ROT[f].T + OBJ[m][f] + shift(m, f if at is None else at)

def to_cam(X, f): return (np.asarray(X, float) + W_OFF[f]) @ R_CW.T + T_CW 
def project(X, f, box=None, s=1.0):
    c = to_cam(X, f); u = c[..., :2]/c[..., 2:]*K[0,0] + K[:2,2]
    return u if box is None else (u - np.array(box[:2]))*s

def crop(img, box, s):
    x0,y0,x1,y1 = box; W,H = int(round((x1-x0)*s)), int(round((y1-y0)*s))
    M = np.array([[s,0,-x0*s],[0,s,-y0*s]], float); return cv2.warpAffine(img, M, (W,H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def layer(items, f, box, s, ss=2, rough=.55, amb=.34, lights=(2.5,.9,1.0)):
    """Shaded RGB, alpha and depth of `items` = [(vertices, faces, rgb)] in the crop, supersampled by ss."""
    x0,y0,x1,y1 = box; W,H = int(round((x1-x0)*s)), int(round((y1-y0)*s)); k = s*ss
    cam = pyrender.IntrinsicsCamera(K[0,0]*k, K[1,1]*k, (K[0,2]-x0)*k, (K[1,2]-y0)*k, znear=.1, zfar=30)
    sc = pyrender.Scene(bg_color=(0,0,0,0), ambient_light=[amb]*3); flip = np.diag([1.,-1,-1,1]); sc.add(cam, pose=np.eye(4))
    for d,i in zip(((-1.2,2.6,1.6),(1.8,.9,1.2),(0,2.0,-2.0)), lights):      # key from the upper left, fill, rim (camera frame, Y up)
        z = np.array(d,float); z /= np.linalg.norm(z); x = np.cross([0,1,0],z); x /= np.linalg.norm(x); P = np.eye(4); P[:3,:3] = np.stack([x,np.cross(z,x),z],1); sc.add(pyrender.DirectionalLight(intensity=i), pose=P)
    for v,fc,c in items:
        m = pyrender.MetallicRoughnessMaterial(baseColorFactor=(*c,1), metallicFactor=0., roughnessFactor=rough, doubleSided=True)
        sc.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(to_cam(v,f)@flip[:3,:3], fc, process=False), material=m, smooth=True))
    r = pyrender.OffscreenRenderer(W*ss, H*ss); im,dp = r.render(sc, flags=pyrender.RenderFlags.RGBA); r.delete()
    dp = np.where(dp > 0, dp, 1e3); return im[...,:3].astype(np.float32)/255, (im[...,3] > 0).astype(np.float32), dp

def down(x, ss): h,w = x.shape[:2]; return cv2.resize(x, (w//ss, h//ss), interpolation=cv2.INTER_AREA)
def gap(m, f, s): return float(np.linalg.norm(S0@ROT[f].T + OBJ[m][f] - PALM[m][f][s], axis=1).min()*100)
