import cv2, shutil, re
from pathlib import Path
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source')
for d in sorted((S/'label_gpt').iterdir()):
    o=S/'label_gpt2'/d.name; (o/'images').mkdir(parents=True,exist_ok=True)
    for p in sorted((d/'images').glob('*.jpg')):
        im=cv2.copyMakeBorder(cv2.imread(str(p)),0,44,0,0,cv2.BORDER_CONSTANT,value=(0,0,0)); cv2.putText(im,'FILE '+p.name,(330,1032),cv2.FONT_HERSHEY_SIMPLEX,1.0,(255,255,255),2,cv2.LINE_AA); cv2.imwrite(str(o/'images'/p.name),im,[cv2.IMWRITE_JPEG_QUALITY,92])
    t=(d/'TASK.md').read_text()
    t=t.replace('Look at every image yourself, one after the other. Do not label by interpolation or by a script.',
      'Every image has its own file name printed in the black strip below the picture ("FILE f00330.jpg"). The picture itself is the upper 1000 x 1000 px, so the\npixel coordinates are not affected by the strip. Always use the PRINTED name as the key of the entry.\nOpen exactly ONE image per message (one Read call, wait for the image, note its label, then open the next). Never open several images in\nparallel: parallel results can come back in a different order and the labels would end up on the wrong frames.\nLook at every image yourself. Do not label by interpolation or by a script.')
    assert 'PRINTED' in t; (o/'TASK.md').write_text(t); shutil.copy(d/'check.py',o/'check.py')
print(sorted(x.name for x in (S/'label_gpt2').iterdir()))
