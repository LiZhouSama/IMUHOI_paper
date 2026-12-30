"""Render intro-figure panels for bag_003: light floor, soft planar shadows, real-camera azimuth.

usage: render_intro.py sheet f1 f2 ...   |  render_intro.py final
"""
import json, math, os, subprocess, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
from pathlib import Path
import numpy as np, pyrender, torch, trimesh
from PIL import Image, ImageDraw, ImageFilter
from pytorch3d.transforms import axis_angle_to_matrix
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"demo")]
from backend.inference.imuhoi_runner import _torch_load_compat as L
from human_body_prior.body_model.body_model import BodyModel
from scipy.spatial.transform import Rotation
OUT = R/"outputs/intro_fig_20261223"; EX = R/"demo/captures/20261222_234444_277464f4/exports"
VID = R/"demo/captures/videos/capture_trimmed/bag/bag_003__20261222_234444_277464f4.mp4"
YAW = 20.52
COL = {"ih": ((.93,.70,.26), (.72,.42,.02)), "ours": ((.33,.60,.90), (.05,.27,.62))}
IH = OUT/"imuhoi/bag_003.pt"
if os.environ.get("INTRO_DATA") == "corrected":                             # v8: object IMU with the clock and heading correction, see README
    EX = OUT/"v8/exports"; IH = OUT/"v8/imuhoi_bag_003.pt"
D = {"ours": L(EX/"bag_003_infer.pt","cpu"), "ih": L(IH,"cpu")}
OBJ = {"ours": D["ours"]["pred_obj_trans"].numpy(), "ih": D["ih"]["obj_trans_pub"].numpy()}
ROOT = {k: D[k]["root_trans"].numpy() for k in D}
PALM = {"ours": D["ours"]["pred_palms"].numpy().reshape(-1,2,3), "ih": D["ih"]["palms"].numpy().reshape(-1,2,3)}
ROT = D["ours"]["pred_obj_rot"].numpy()
BAG = trimesh.load(R/"demo/profiles/meshes/bag.obj", force="mesh", process=False)
BM = BodyModel(bm_fname=str(R/"datasets/smpl_models/smplh/neutral/model.npz"), num_betas=16); FACES = BM.f.numpy()
th = math.radians(YAW); RIGHT = np.array([math.cos(th),0,math.sin(th)]); BACK = np.array([-math.sin(th),0,math.cos(th)]); UP = np.array([0.,1,0])

def human(m, f):
    if m == "ours":
        aa = torch.tensor(Rotation.from_quat(D[m]["local_quats_xyzw"][f].numpy()).as_rotvec(), dtype=torch.float32)
        ro, pb = aa[:1], aa[1:22].reshape(1,63)
    else: ro, pb = D[m]["root_orient"][f:f+1], D[m]["pose_body"][f:f+1]
    # slightly curled fingers are not estimated; flat hands are kept as predicted
    return BM(root_orient=ro, pose_body=pb, pose_hand=torch.zeros(1,90), trans=torch.tensor(ROOT[m][f:f+1])).v[0].detach().numpy()

def bag(m, f): return BAG.vertices @ ROT[f].T + OBJ[m][f]

def cam_pose(center, dist, h):
    eye = center + BACK*dist + UP*h; z = eye-center; z /= np.linalg.norm(z); x = np.cross(UP,z); x /= np.linalg.norm(x)
    P = np.eye(4); P[:3,0],P[:3,1],P[:3,2],P[:3,3] = x, np.cross(z,x), z, eye; return P

def floor(c, half=9, t=.5):
    v,fc,cl=[],[],[]; x0=math.floor((c[0]-half)/t)*t; z0=math.floor((c[2]-half)/t)*t; n=int(2*half/t)
    for i in range(n):
        for j in range(n):
            a,b=x0+i*t,z0+j*t; k=len(v); v+=[[a,0,b],[a+t,0,b],[a+t,0,b+t],[a,0,b+t]]; fc+=[[k,k+2,k+1],[k,k+3,k+2]]
            g=[255]*3 if (i+j)%2 else [233,237,243]; cl+=[g+[255]]*4
    return trimesh.Trimesh(v,fc,vertex_colors=np.array(cl,np.uint8),process=False)

def scene(items, P, yfov, asp, bg=(1,1,1,0), light=True):
    s = pyrender.Scene(bg_color=bg, ambient_light=[.30]*3 if light else [1.]*3)
    s.add(pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=asp, znear=.1, zfar=40), pose=P)
    if light:
        for d,i in ((RIGHT*-1.6+UP*3+BACK*2.2,2.3),(RIGHT*2.5+UP*1.2+BACK*1.5,.8),(BACK*-2+UP*2.5,.9)):
            Q=np.eye(4); z=d/np.linalg.norm(d); x=np.cross(UP,z); x/=np.linalg.norm(x); Q[:3,:3]=np.stack([x,np.cross(z,x),z],1); s.add(pyrender.DirectionalLight(intensity=i),pose=Q)
    for v,fc,c in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=(*c,1), metallicFactor=.0, roughnessFactor=.62, doubleSided=True)
        s.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(v,fc,process=False), material=mat, smooth=True))
    return s

LD = np.array(-RIGHT*.35+UP*1.0+BACK*.30)
def flat(v): q = v - LD*(v[:,1:2]/LD[1]); q[:,1] = .004; return q

def render(m, f, W, H, center=None, dist=4.2, h=.75, yfov=30, ghosts=(), ss=2, fade=(.42,.35), plain=None):
    """Return RGB image and a projector from world points to pixels."""
    c = np.array(center if center is not None else [ROOT[m][f][0], .92, ROOT[m][f][2]], float)
    P = cam_pose(c, dist, h); fy = math.radians(yfov); w,hh = W*ss,H*ss
    r = pyrender.OffscreenRenderer(w,hh); hc,oc = COL[m]
    body = [(human(m,f),FACES,hc),(bag(m,f),BAG.faces,oc)]
    s = pyrender.Scene(bg_color=(1,1,1,1), ambient_light=[1.]*3); s.add(pyrender.PerspectiveCamera(yfov=fy,aspectRatio=w/hh,znear=.1,zfar=40),pose=P)
    s.add(pyrender.Mesh.from_trimesh(floor(c),smooth=False)); base = r.render(s, flags=pyrender.RenderFlags.FLAT)[0].astype(float)/255
    # fade the floor to white with distance
    yy = np.linspace(0,1,hh)[:,None,None]; base = 1-(1-base)*np.clip((yy-fade[0])/fade[1],0,1)
    if plain is not None: base = np.ones_like(base)*np.array(plain)
    F = pyrender.RenderFlags.RGBA
    def layer(items): 
        im,dp = r.render(scene(items,P,fy,w/hh),flags=F); im=im.astype(float)/255; return im[...,:3], im[...,3:], dp
    sh = pyrender.Scene(bg_color=(0,0,0,1), ambient_light=[1.]*3); sh.add(pyrender.PerspectiveCamera(yfov=fy,aspectRatio=w/hh,znear=.1,zfar=40),pose=P)
    for v,fc,_ in body:
        t = trimesh.Trimesh(flat(v.copy()), np.r_[fc, fc[:, ::-1]], process=False); t.visual.vertex_colors = [255]*4; sh.add(pyrender.Mesh.from_trimesh(t, smooth=False))
    a = r.render(sh, flags=pyrender.RenderFlags.FLAT)[0][...,:1].astype(float)/255
    a = np.asarray(Image.fromarray((a[...,0]*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(w/130)),float)[...,None]/255
    img = base*(1-.30*a)
    for gf,al,gm in ghosts:
        rgb,a,_ = layer([(bag(gm,gf),BAG.faces,COL[m][1])]); img = img*(1-al*a)+rgb*al*a
    rgb,a,_ = layer(body); img = img*(1-a)+rgb*a
    r.delete()
    out = Image.fromarray((img.clip(0,1)*255).astype(np.uint8)).resize((W,H),Image.LANCZOS)
    def proj(p):
        q = np.linalg.inv(P) @ np.r_[p,1]; s_ = 1/math.tan(fy/2); return [float((q[0]*s_/(W/H)/-q[2]+1)/2*W), float((1-q[1]*s_/-q[2])/2*H)]
    return out, proj

def video(f, box=None):
    t=f/30; raw=subprocess.check_output(["ffmpeg","-v","error","-ss",f"{max(t-2,0):.4f}","-i",str(VID),"-ss",f"{min(t,2):.4f}","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"])
    im=Image.fromarray(np.frombuffer(raw,np.uint8).reshape(1080,1920,3)); return im.crop(box) if box else im

if __name__ == "__main__" and sys.argv[1]=="sheet":
    fs=[int(x) for x in sys.argv[2:]]; w,h=300,330; S=Image.new("RGB",(w*len(fs),h*3))
    for k,f in enumerate(fs):
        S.paste(video(f,(620,120,1920,1080)).resize((w,222)),(k*w,50))
        for j,m in enumerate(("ih","ours")): S.paste(render(m,f,w,h,ss=1)[0],(k*w,h*(j+1)))
        ImageDraw.Draw(S).text((k*w+5,5),f"{f}",fill="yellow")
    S.save(OUT/"sheet.png")
if __name__ == "__main__" and sys.argv[1]=="rest":
    w,h=420,400; S=Image.new("RGB",(w*2*4,h))
    for k,f in enumerate((1330,1380,1416,1440)):
        gh=[(g,.16,"ih") for g in range(1300,f-5,max(6,(f-1300)//9))]
        c=[ROOT["ours"][f][0]+.15,.92,ROOT["ours"][f][2]]
        S.paste(render("ih",f,w,h,center=c,ghosts=gh,ss=1)[0],(k*2*w,0)); S.paste(render("ours",f,w,h,center=c,ss=1)[0],(k*2*w+w,0))
    S.save(OUT/"rest.png")
if __name__ == "__main__" and sys.argv[1]=="final":
    from scipy.spatial import cKDTree
    F=OUT/"final"; F.mkdir(exist_ok=True); w,h=993,672; meta={}
    pick={"b":(510,(370,265,1400,825),0.,()),"c":(1599,(880,262,1910,822),.12,()),
          "d":(1416,(880,262,1910,822),.18,[(g,.17) for g in range(1300,1412,14)])}
    for k,(f,box,dx,gh) in pick.items():
        video(f,box).save(F/f"{k}_video.png")
        for m in ("ih","ours"):
            c=np.array([ROOT["ours" if k=="d" else m][f][0],.86,ROOT["ours" if k=="d" else m][f][2]])+RIGHT*dx
            im,pr=render(m,f,w,h,center=c,dist=4.6,h=.62,yfov=23.5,ghosts=[(*g,"ih") for g in gh] if m=="ih" else ())
            im.save(F/f"{k}_{m}.png"); n=lambda p:[round(a/6,1) for a in pr(p)]
            vs=trimesh.sample.sample_surface(trimesh.Trimesh(bag(m,f),BAG.faces,process=False),20000,seed=0)[0]; t=cKDTree(vs)
            e={"L":n(PALM[m][f][0]),"R":n(PALM[m][f][1]),"obj":n(OBJ[m][f])}
            for s,q in zip("LR",PALM[m][f]): d_,j=t.query(q); e["near"+s]=n(vs[j]); e["gap"+s]=round(float(d_)*100,1)
            bb=np.array([n(v) for v in bag(m,f)[::10]]); e["bbox"]=[*bb.min(0).tolist(),*bb.max(0).tolist()]
            if k=="d": e["rel"]=n(OBJ[m][1300]); e["disp"]=round(float(np.linalg.norm(OBJ[m][f]-OBJ[m][1300])*100),1)
            meta[f"{k}_{m}"]=e
    json.dump(meta,open(F/"meta.json","w"),indent=1); print(json.dumps(meta))
    # contact probabilities, one path per hand, x in [0,1] of the take
    a=Image.new("RGB",(1488,942),"white")
    for i,k in enumerate("bcd"):
        a.paste(Image.open(F/f"{k}_video.png").resize((496,270)),(i*496,0))
        for j,m in enumerate(("ih","ours")): a.paste(Image.open(F/f"{k}_{m}.png").resize((496,336)),(i*496,270+j*336))
    a.save(F/"preview.png")
