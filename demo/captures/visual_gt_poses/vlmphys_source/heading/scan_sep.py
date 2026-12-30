"""Frames in which the two estimates can be told apart in the image: silhouettes of both bags, gap to the carrying hand, hand label."""
import sys; sys.argv=["x","none"]; sys.path.insert(0,'/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/scripts/intro_fig')
from overlay_lib import *
SEG=[(103,347,1),(347,600,0),(600,897,1),(897,1272,0),(1509,1636,0)]; k=.25; rows=[]
def sil(m,f):
    im=np.zeros((270,480),np.uint8); v=project(bag_v(m,f),f)*k
    for t in (v[BAG.faces]*16).round().astype(np.int32): cv2.fillConvexPoly(im,t,1,shift=4)
    return im>0,v/k
for a,b,s in SEG:
    for f in range(a+8,b-8,2):
        A,va=sil("ih",f); B,vb=sil("ours",f); u=project(xsens_body(f)[::20],f); iou=(A&B).sum()/max((A|B).sum(),1); c=C["ih"][f]; rows.append((f,s,u[:,0].min(),u[:,0].max(),va[:,0].min(),va[:,0].max(),vb[:,0].min(),vb[:,0].max(),iou,gap("ih",f,s),gap("ours",f,s),c[s],c[1-s]))
np.save('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source/heading/scan_sep.npy',np.array(rows))
