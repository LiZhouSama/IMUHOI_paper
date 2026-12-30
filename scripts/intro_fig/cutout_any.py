"""SAM cut-outs (person, real object) for any capture and frame, CPU, plus the empty-room plate of the static camera.

cutout_any.py take:frame ...   -> outputs/intro_fig_20261223/v9/masks/<take>_<frame>.npz  (m: H x W x 2 uint8, person / object)
Prompts come from the measured body (joints, projected box) and from the recovered object pose. Raw SAM probabilities are stored; the
clean-up (distance to the measured body, small parts, plate difference) happens in `matte`.
"""
import sys
from cap_lib import *
from scipy import ndimage as ndi
V9=OUT/"v9"; MK=V9/"masks"; MK.mkdir(parents=True,exist_ok=True); NAME="facebook/sam-vit-base"; _sam=None
def smooth(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def sil(t,v,faces,f):
    u=t.uv(v,f); im=np.zeros((1080,1920),np.uint8)
    for q in (u[faces]*16).round().clip(-60000,60000).astype(np.int32): cv2.fillConvexPoly(im,q,1,shift=4)
    return im>0
def gt_object(t,f): return t.mesh.vertices@t.gt["obj_rot"].numpy()[f].T+t.gt["obj_trans"].numpy()[f]
def plate(t,n=48):
    """Empty room: per-pixel median over the take (undistorted)."""
    p=V9/f"plate_{t.name}.png"
    if not p.exists():
        fs=np.linspace(20,t.T-20,n).astype(int); X=np.stack([t.frame(int(f))[::1,::1] for f in fs]); t._f.clear(); M=np.empty(X.shape[1:],np.uint8)
        for y in range(0,1080,60): M[y:y+60]=np.median(X[:,y:y+60],0).astype(np.uint8)
        cv2.imwrite(str(p),M[...,::-1])
    return cv2.imread(str(p))[...,::-1]
def sam():
    global _sam
    if _sam is None:
        from transformers import SamModel,SamProcessor
        _sam=(SamModel.from_pretrained(NAME,local_files_only=True).eval(),SamProcessor.from_pretrained(NAME,local_files_only=True))
    return _sam
def segment(t,f,gamma=1.):
    M,P=sam(); I=t.frame(f); u=t.uv(t.body("xsens",f),f); q=t.uv(gt_object(t,f),f); a=np.concatenate([u,q]); x0,y0=np.maximum(a.min(0)-60,0).astype(int); x1,y1=np.minimum(a.max(0)+60,(1920,1080)).astype(int); C=I[y0:y1,x0:x1]; Q=(255*(C/255.)**gamma).astype(np.uint8); off=np.array([x0,y0])
    p=P(images=Q,return_tensors="pt")
    with torch.no_grad(): e=M.get_image_embeddings(p["pixel_values"])
    def run(pts,box):
        g=P(images=Q,input_points=[[list(map(float,z)) for z in pts]],input_labels=[[1]*len(pts)],input_boxes=[[list(map(float,box))]],return_tensors="pt")
        with torch.no_grad(): o=M(image_embeddings=e,input_points=g["input_points"],input_labels=g["input_labels"],input_boxes=g["input_boxes"],multimask_output=True)
        m=torch.nn.functional.interpolate(o.pred_masks[0],(1024,1024),mode="bilinear",align_corners=False)[0]; H,W=Q.shape[:2]; k=1024/max(H,W); m=m[:,:int(round(H*k)),:int(round(W*k))]
        m=torch.nn.functional.interpolate(m[None],(H,W),mode="bilinear",align_corners=False)[0].sigmoid().numpy(); s=o.iou_scores[0,0].numpy(); return m[int(s.argmax())],float(s.max())
    J=t.uv(t.J[f][[15,9,3,0,4,5,18,19,7,8,16,17]],f)-off; b=np.r_[u.min(0)-off-8,u.max(0)-off+14]; b[1]-=26; m,s=run(J,b)
    inside=sil(t,gt_object(t,f),t.mesh.faces,f); ys,xs=np.where(inside); c=np.array([[xs.mean(),ys.mean()]]); k=np.linalg.norm(np.c_[xs,ys]-c,axis=1).argmin(); n,r=run([np.array([xs[k],ys[k]])-off],np.r_[q.min(0)-off-10,q.max(0)-off+10])
    O=np.zeros((1080,1920,2),np.float32); O[y0:y1,x0:x1,0]=m; O[y0:y1,x0:x1,1]=n; np.savez_compressed(MK/f"{t.name}_{f}.npz",m=(O*255).astype(np.uint8)); print(t.name,f,"person %.3f object %.3f"%(s,r),flush=True); return O
if __name__=="__main__":
    from PIL import Image
    torch.set_num_threads(10); T={}
    for a in sys.argv[1:]:
        n,f=a.split(":")[:2]; g=float(a.split(":")[2]) if a.count(":")>1 else 1.; f=int(f); t=T.setdefault(n,Take(n)); O=segment(t,f,g); al=np.clip(O.max(-1),0,1); ys,xs=np.where(al>.5); b=(max(xs.min()-30,0),max(ys.min()-30,0),xs.max()+30,ys.max()+30)
        C=t.frame(f)[b[1]:b[3],b[0]:b[2]]; A=al[b[1]:b[3],b[0]:b[2],None]; Image.fromarray((C*A+np.array([255,0,255])*(1-A)).astype(np.uint8)).save(MK/f"check_{n}_{f}.png")
