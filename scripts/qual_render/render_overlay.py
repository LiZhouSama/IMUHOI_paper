#!/usr/bin/env python3
"""Static time-overlay panels from FINAL saved predictions (no inference/verification).

Usage:
 python scripts/qual_render/render_overlay.py --export_png
 python scripts/qual_render/render_overlay.py --interactive --datasets omomo --ranks 1
 python scripts/qual_render/render_overlay.py --compose-only --picks omomo:2 behave:1 imhd:2 pahoi:1 hodome:3

Each method uses identical anchoring, time spacing and GT-facing camera direction.
Default panel auto-fit changes only camera distance/target to fit its own content.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse,json,math
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from common import candidates,gpu_gate,OUT
from render_qualitative import geometry,LABELS
DEST=OUT/'overlay'
ORDER=['dip18','tip','transpose','globalpose','imuhoi','ours','gt']
# Reference RGB/alpha from EgoIMU vis_METHODS_noTrans and vis_IMUHOI_noTrans.
PALETTE={
 'dip18':{'human':[215/255,122/255,244/255,180/255],'object':[215/255,35/255,246/255,.6]},
 'tip':{'human':[.70,.95,.68,.6],'object':[.50,.85,.45,.6]},
 'transpose':{'human':[.45,.72,.95,.6],'object':[.20,.52,.90,.6]},
 'globalpose':{'human':[.95,.88,.18,.6],'object':[.86,.70,.05,.6]},
 'imuhoi':{'human':[246/255,153/255,19/255,.6],'object':[1,82/255,0,.6]},
 'ours':{'human':[.02,.68,.65,.78],'object':[0,.34,.32,.85]},
 'gt':{'human':[160/255,63/255,238/255,.6],'object':[61/255,3/255,126/255,.6]}}


def font(size):
 return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size)


def compose(rows,methods,name,width=500,height=360):
 gap=4;left=170;bottom=62
 image=Image.new('RGB',(left+len(methods)*(width+gap),len(rows)*(height+gap)+bottom),'white')
 draw=ImageDraw.Draw(image)
 for ri,row in enumerate(rows):
  folder=DEST/row['dataset']/f"{row['rank']}_{row['seq_name']}"
  y=ri*(height+gap)
  draw.text((8,y+height/2-25),row['dataset'].upper(),font=font(20),fill='black')
  draw.text((8,y+height/2+5),'Rank '+row['rank'],font=font(18),fill='black')
  for ci,m in enumerate(methods):
   panel=Image.open(folder/f'{m}.png').convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
   image.paste(panel,(left+ci*(width+gap),y))
   if m=='gt':
    x=left+ci*(width+gap);yy=y+height-16
    draw.line((x+30,yy,x+width-30,yy),fill='black',width=2)
    draw.polygon([(x+width-30,yy),(x+width-40,yy-4),(x+width-40,yy+4)],fill='black')
    draw.text((x+30,yy-23),'earlier',font=font(16),fill='black')
    draw.text((x+width-75,yy-23),'later',font=font(16),fill='black')
 for ci,m in enumerate(methods):
  text=LABELS[m];x=left+ci*(width+gap)+width/2
  draw.text((x,len(rows)*(height+gap)+20),text,font=font(22),fill='black',anchor='mt')
 destination=DEST/name;destination.parent.mkdir(parents=True,exist_ok=True)
 image.save(str(destination)+'.png');image.save(str(destination)+'.pdf','PDF',resolution=180)
 return image


def facing(gt,frames,yaw):
 # SMPL template +Z is the anatomical anterior axis; root maps it to world.
 front=gt['local_rot'][frames,0,:,2].numpy().mean(0);front[1]=0
 if np.linalg.norm(front)<1e-5:
  front=gt['local_rot'][frames[0],0,:,2].numpy();front[1]=0
 front=front/np.linalg.norm(front)
 a=math.radians(yaw);x,z=front[0],front[2]
 front=np.array([math.cos(a)*x+math.sin(a)*z,0,-math.sin(a)*x+math.cos(a)*z])
 right=np.array([front[2],0,-front[0]])
 return front,right


def anchored(geo,payload,gt,frames,right,args):
 body,obj=geo[0].copy(),geo[2].copy()
 for i,f in enumerate(frames):
  root=(payload if args.anchor=='own_root' else gt)['root_trans'][f].numpy().copy() if args.anchor!='world' else np.zeros(3)
  root[1]=0
  shift=right*args.spacing*i-root
  body[i]+=shift;obj[i]+=shift
 return body,geo[1],obj,geo[3]


def camera_for(geo,front,args):
 vertices=np.concatenate([geo[0].reshape(-1,3),geo[2].reshape(-1,3)])
 low,high=vertices.min(0),vertices.max(0)
 target=(low+high)/2
 el=math.radians(args.elevation);outward=front*math.cos(el)+np.array([0,math.sin(el),0])
 right=np.array([front[2],0,-front[0]]);up=np.cross(outward,right)
 delta=vertices-target;tangent=math.tan(math.radians(args.fov/2))
 extent=np.maximum(abs(delta@right)/(tangent*args.width/args.height),abs(delta@up)/tangent)
 distance=float(np.max(delta@outward+extent*1.16))+.15
 return target,outward,max(distance,1.5)


def style(viewer,floor_y):
 viewer.auto_set_floor=False;viewer.auto_set_camera_target=False;viewer.run_animations=False
 viewer.shadows_enabled=True;viewer.scene.origin.enabled=False
 viewer.scene.background_color=(.5,.5,.5,1)
 floor=viewer.scene.floor;floor.enabled=True;floor.tiling=False
 floor.material.color=(132/255,150/255,183/255,1);floor.material.ambient=.30;floor.material.diffuse=.1
 floor.position=np.array([0.,floor_y,0.],dtype=np.float32)
 viewer.scene.lights[1].strength=1.32


def add_overlay(viewer,geo,method,frames,offset=None):
 from vis_IMUHOI import StableMeshes
 from aitviewer.scene.node import Node
 group=Node(name=LABELS[method]);shift=np.zeros(3) if offset is None else offset
 for i,f in enumerate(frames):
  for kind,verts,faces,ambient in [('human',geo[0],geo[1],.26),('object',geo[2],geo[3],.24)]:
   node=StableMeshes(verts[i:i+1]+shift,faces,name=f'{kind} frame {f}',color=tuple(PALETTE[method][kind]))
   node.material.ambient=ambient
   if kind=='human':node.material.diffuse=.41
   group.add(node)
 viewer.scene.add(group);return group


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--export_png',action='store_true');p.add_argument('--interactive',action='store_true');p.add_argument('--compose-only',action='store_true')
 p.add_argument('--datasets',nargs='+');p.add_argument('--ranks',type=int,nargs='+');p.add_argument('--seq')
 p.add_argument('--methods',nargs='+',choices=ORDER,default=ORDER)
 p.add_argument('--keyframes',type=int,nargs='+');p.add_argument('--num_keyframes',type=int,default=4)
 p.add_argument('--anchor',choices=['own_root','gt_root','world'],default='own_root')
 p.add_argument('--spacing',type=float,default=.85);p.add_argument('--elevation',type=float,default=18)
 p.add_argument('--yaw',type=float,default=15,help='Same front-oblique offset from GT facing for every method')
 p.add_argument('--fov',type=float,default=35);p.add_argument('--width',type=int,default=600);p.add_argument('--height',type=int,default=440)
 p.add_argument('--shared_camera',action='store_true');p.add_argument('--palette-json')
 p.add_argument('--picks',nargs='+',help='dataset:rank, to compose visually selected rows')
 args=p.parse_args()
 rows=[r for r in candidates() if (not args.datasets or r['dataset'] in args.datasets) and (not args.ranks or int(r['rank']) in args.ranks) and (not args.seq or r['seq_name']==args.seq)]
 if not rows:p.error('No rows selected')
 if args.palette_json:PALETTE.update(json.loads(Path(args.palette_json).read_text()))
 DEST.mkdir(parents=True,exist_ok=True)
 if args.compose_only:
  picks=dict(x.split(':') for x in args.picks)
  chosen=[r for r in rows if picks.get(r['dataset'])==r['rank']]
  compose(chosen,args.methods,'figure_best_per_dataset');return
 if not(args.export_png or args.interactive):p.error('Choose a mode')
 gpu_gate();torch.set_num_threads(4)
 from aitviewer.configuration import CONFIG as C
 C.update_conf({'z_up':False})
 from aitviewer.headless import HeadlessRenderer
 from aitviewer.viewer import Viewer
 viewer=None;models={}
 for row in rows:
  payloads={m:torch.load(OUT/'predictions'/row['dataset']/row['seq_name']/f'{m}.pt',map_location='cpu') for m in set(args.methods+['gt'])}
  frames=args.keyframes or [int(x) for x in row['keyframes'].split(';')]
  if args.num_keyframes and len(frames)>args.num_keyframes:frames=[frames[i] for i in np.linspace(0,len(frames)-1,args.num_keyframes).round().astype(int)]
  if min(frames)<0 or max(frames)>=min(v['num_frames'] for v in payloads.values()):raise ValueError('Keyframe outside prediction range')
  front,right=facing(payloads['gt'],frames,args.yaw)
  geos={m:anchored(geometry(payloads[m],frames,models),payloads[m],payloads['gt'],frames,right,args) for m in args.methods}
  cameras={m:camera_for(g,front,args) for m,g in geos.items()}
  if args.shared_camera:
   union=(np.concatenate([g[0] for g in geos.values()]),None,np.concatenate([g[2].reshape(1,-1,3) for g in geos.values()],axis=1),None)
   shared=camera_for(union,front,args);cameras={m:shared for m in geos}
  # Same floor per row, lowered only enough to reveal all predicted content.
  floor_y=min(0.,min(float(min(g[0][...,1].min(),g[2][...,1].min())) for g in geos.values()))-.025
  if args.interactive:
   viewer=Viewer(title=f"Static overlay {row['dataset']} {row['seq_name']} | {args.anchor}",size=(1800,850))
   for i,m in enumerate(args.methods):add_overlay(viewer,geos[m],m,frames,right*i*(args.spacing*len(frames)+2))
   style(viewer,floor_y);target=right*((len(args.methods)-1)*(args.spacing*len(frames)+2)+args.spacing*(len(frames)-1))/2+np.array([0,.8,0])
   viewer.scene.camera.target=target;viewer.scene.camera.position=target+cameras[args.methods[0]][1]*len(args.methods)*4
   print('OVERLAY_INTERACTIVE_READY',flush=True);viewer.run();return
  if viewer is None:viewer=HeadlessRenderer(size=(args.width,args.height))
  style(viewer,floor_y);viewer.scene.camera.fov=args.fov
  folder=DEST/row['dataset']/f"{row['rank']}_{row['seq_name']}";folder.mkdir(parents=True,exist_ok=True)
  metadata={'candidate':row,'frames':frames,'settings':vars(args),'palette':PALETTE,'front':front.tolist(),'shift_axis':right.tolist(),'floor_y':floor_y,'cameras':{}}
  for m in args.methods:
   group=add_overlay(viewer,geos[m],m,frames);target,direction,distance=cameras[m]
   viewer.scene.camera.target=target;viewer.scene.camera.position=target+direction*distance
   viewer.get_frame().convert('RGB').save(folder/f'{m}.png')
   viewer.scene.remove(group)
   metadata['cameras'][m]={'target':target.tolist(),'distance':distance,'direction':direction.tolist()}
  (folder/'overlay.json').write_text(json.dumps(metadata,indent=2)+'\n')
  compose([row],args.methods,str(folder.relative_to(DEST)/'row'))
  print('OVERLAY_RENDERED',row['dataset'],row['rank'],row['seq_name'],flush=True)
 if viewer:viewer.window.close()
 compose(rows,args.methods,'figure_all_candidates')
 first=[next(r for r in rows if r['dataset']==ds) for ds in dict.fromkeys(r['dataset'] for r in rows)]
 compose(first,args.methods,'figure_first_per_dataset')


if __name__=='__main__':main()
