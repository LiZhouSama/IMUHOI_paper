"""SAM cut-outs of the person and the real bag in full-resolution undistorted frames (CPU, local Hugging Face cache).

Arguments: frame[:gamma[:x,y;x,y...]] with an optional gamma for the segmenter input and optional background points in video pixels.
"""
import sys; A=[a.split(":") for a in sys.argv[1:]]; fs=[int(a[0]) for a in A]; GM={int(a[0]):float(a[1]) if len(a)>1 and a[1] else 1. for a in A}; NEG={int(a[0]):[tuple(map(float,q.split(","))) for q in a[2].split(";")] if len(a)>2 else [] for a in A}; sys.argv=["x","none"]
from overlay_lib import *
from transformers import SamModel, SamProcessor
from PIL import Image
torch.set_num_threads(12)
NAME="facebook/sam-vit-base"; model=SamModel.from_pretrained(NAME,local_files_only=True).eval(); proc=SamProcessor.from_pretrained(NAME,local_files_only=True)
JX=GT["position_global_full_gt_world"].numpy()
vg=torch.load("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/bag/bag_003__20261222_234444_277464f4_visual_gt.pt",map_location="cpu"); VT,VR=vg["obj_trans"].numpy(),vg["obj_rot"].numpy()
def sam(img,emb,inp,pts,labs,box):
    p=proc(images=img,input_points=[[list(map(float,q)) for q in pts]],input_labels=[labs],input_boxes=[[list(map(float,box))]] if box is not None else None,return_tensors="pt")
    with torch.no_grad(): o=model(image_embeddings=emb,input_points=p["input_points"],input_labels=p["input_labels"],input_boxes=p.get("input_boxes"),multimask_output=True)
    m=torch.nn.functional.interpolate(o.pred_masks[0],(1024,1024),mode="bilinear",align_corners=False)[0]; H,W=img.shape[:2]; k=1024/max(H,W); m=m[:,:int(round(H*k)),:int(round(W*k))]
    m=torch.nn.functional.interpolate(m[None],(H,W),mode="bilinear",align_corners=False)[0].sigmoid().numpy(); return m,o.iou_scores[0,0].numpy()
for f in fs:
    I=frame(f); u=project(xsens_body(f),f); q=project(BAG.vertices@VR[f].T+VT[f],f); a=np.concatenate([u,q]); x0,y0=a.min(0)-60; x1,y1=a.max(0)+60; x0,y0=max(int(x0),0),max(int(y0),0); x1,y1=min(int(x1),1920),min(int(y1),1080); C0=I[y0:y1,x0:x1]; Q=(255*(C0/255.)**GM[f]).astype(np.uint8); off=np.array([x0,y0])
    p=proc(images=Q,return_tensors="pt"); emb=model.get_image_embeddings(p["pixel_values"])
    J=project(JX[f][[15,9,3,0,4,5,18,19,7,8,16,17]],f)-off; b=np.r_[u.min(0)-off-8,u.max(0)-off+14]; b[1]-=26
    bc=q.mean(0)-off; bb=np.r_[q.min(0)-off-10,q.max(0)-off+10]
    n=[np.array(q)-off for q in NEG[f]]; M,s=sam(Q,emb,p,list(J)+n,[1]*len(J)+[0]*len(n),b); i=int(np.argmax(s)); B,t=sam(Q,emb,p,[bc],[1],bb); k=int(np.argmax(t))
    out=np.zeros((1080,1920,2),np.float32); out[y0:y1,x0:x1,0]=M[i]; out[y0:y1,x0:x1,1]=B[k]; np.savez_compressed(V5/f"mask_{f}.npz",m=(out*255).astype(np.uint8)); print(f,"person",s.round(3),i,"bag",t.round(3),k,(x0,y0,x1,y1))
    al=np.clip(out.max(-1),0,1)[y0:y1,x0:x1,None]; v=(C0*al+np.array([255,0,255])*(1-al)).astype(np.uint8); Image.fromarray(v).save(V5/f"cutcheck_{f}.png")
