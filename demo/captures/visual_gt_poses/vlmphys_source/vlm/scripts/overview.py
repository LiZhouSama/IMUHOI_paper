"""One overview image per vlmphys take: 24 overlay tiles spread over the take, cut from the QA contact sheets (12 tiles of 480 px each)."""
import json
from pathlib import Path
import cv2, numpy as np
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); G=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses')
for p in sorted(G.glob('*/*_vlmphys_visual_gt.pt')):
    stem=p.name[:-len('_visual_gt.pt')]; q=stem.split('__')[0]; tiles=[]
    for s in sorted((S/'vlm/qa'/f'{q}_vlmphys').glob('sheet_*.jpg')):
        im=cv2.imread(str(s)); tiles+=[im[y:y+480,x:x+480] for y in range(0,im.shape[0],480) for x in range(0,im.shape[1],480)]
    tiles=[t for t in tiles if t.shape[:2]==(480,480) and t.std()>3]; n=min(24,len(tiles)//6*6); k=np.linspace(0,len(tiles)-1,n).round().astype(int)
    o=p.with_name(stem+'_visual_audit.jpg'); cv2.imwrite(str(o),np.vstack([np.hstack([tiles[i] for i in k[r:r+6]]) for r in range(0,n,6)]),[cv2.IMWRITE_JPEG_QUALITY,88]); print(o.name,len(tiles),'tiles ->',n,o.stat().st_size//1024,'KB')
