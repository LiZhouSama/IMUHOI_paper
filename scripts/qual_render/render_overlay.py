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


def tight_camera(points,front,args,reserve_bottom=0.,origin=None):
 """Closest camera along the fixed view direction that keeps every point inside the frame (2026-11-29).

 The view direction is the one of camera_for(); the camera may pan in the image plane, so the answer
 is the exact optimum of a small linear program: margin is the free fraction of the half-frame on
 each side, reserve_bottom an extra free fraction at the bottom. The returned distance is measured
 from the plane through origin, so cameras fitted with one origin can be compared.
 """
 el=math.radians(args.elevation);outward=front*math.cos(el)+np.array([0,math.sin(el),0])
 right=np.array([front[2],0,-front[0]]);up=np.cross(outward,right)
 origin=points.mean(0) if origin is None else origin;delta=points-origin
 x,y,z=delta@right,delta@up,delta@outward
 ty=math.tan(math.radians(args.fov/2));tx=ty*args.width/args.height
 free=1-args.margin
 kr=kl=tx*free;kt=ty*free;kb=ty*max(free-2*reserve_bottom,.05)
 a_hi,a_lo=float(np.max(z+x/kr)),float(np.max(z-x/kl))
 b_hi,b_lo=float(np.max(z+y/kt)),float(np.max(z-y/kb))
 pan_x=(a_hi-a_lo)/(1/kr+1/kl);pan_y=(b_hi-b_lo)/(1/kt+1/kb)
 distance=max(a_hi-pan_x/kr,b_hi-pan_y/kt,1.5)
 # Centre the content along the axis that has room to spare at this distance.
 pan_x=(kr*(a_hi-distance)+kl*(distance-a_lo))/2
 pan_y=(kt*(b_hi-distance)+kb*(distance-b_lo))/2
 return origin+pan_x*right+pan_y*up,outward,float(distance)


def tight_cameras(geos,front,args,reserve_bottom=0.):
 """Per-panel tight cameras; panels whose content fits a frame close to the ground-truth one share that frame."""
 points={m:np.concatenate([g[0].reshape(-1,3),g[2].reshape(-1,3)]) for m,g in geos.items()}
 # One reference plane for the row (through the centre of the ground-truth bodies), so that distances compare.
 origin=(geos['gt'][0] if 'gt' in geos else np.concatenate([g[0] for g in geos.values()])).reshape(-1,3).mean(0)
 cameras={m:tight_camera(p,front,args,reserve_bottom,origin) for m,p in points.items()}
 shared=[]
 if args.share_ratio>0 and 'gt' in geos:
  # Grow the shared frame from the ground truth: IMUHOI++ and IMUHOI first (the columns compared with it),
  # then the baselines from the closest fit on, as long as the frame stays within the ratio.
  limit=args.share_ratio*cameras['gt'][2];union=points['gt'];shared=['gt']
  for m in sorted((m for m in geos if m!='gt'),key=lambda m:(m not in ('ours','imuhoi'),m!='ours',cameras[m][2])):
   trial=np.concatenate([union,points[m]])
   if tight_camera(trial,front,args,reserve_bottom,origin)[2]<=limit:union=trial;shared.append(m)
  common=tight_camera(union,front,args,reserve_bottom,origin)
  for m in shared:cameras[m]=common
 return cameras,shared


def enlarge_floor(viewer,side,zfar):
 """Replace the 100 m floor quad by a larger one so that its far edge leaves the frame (uniform panel background)."""
 floor=viewer.scene.floor
 v1=np.array([1,0,0],dtype=np.float32);v2=np.array([0,0,1],dtype=np.float32)
 floor.vertices,floor.normals,floor.uvs=floor._get_renderable_data(v1,v2,side)
 floor.side_length=side
 # A quad that is already on the GPU needs its vertex buffer rewritten (a node scale would break the shadow lookup).
 if hasattr(floor,'vbo_vertices'):floor.vbo_vertices.write(floor.vertices.astype('f4').tobytes())
 viewer.scene.camera.far=zfar


def review_sheet(folder,methods,title,width=500):
 """Two-line sheet with large panels for visual inspection (not a paper figure)."""
 from compose_paper_figure import LABELS as PAPER
 first=Image.open(folder/f'{methods[0]}.png');height=round(width*first.height/first.width)
 columns=4;lines=math.ceil(len(methods)/columns);band=30
 sheet=Image.new('RGB',(columns*width,lines*(height+band)+band),'white');draw=ImageDraw.Draw(sheet)
 draw.text((6,4),title,font=font(18),fill='black')
 for i,m in enumerate(methods):
  x=(i%columns)*width;y=band+(i//columns)*(height+band)
  sheet.paste(Image.open(folder/f'{m}.png').convert('RGB').resize((width,height),Image.Resampling.LANCZOS),(x,y))
  draw.text((x+width/2,y+height+4),PAPER[m],font=font(18),fill='black',anchor='mt')
 sheet.save(folder/'review.png')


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
 # Options of the 2026-11-29 publication rebuild; the defaults reproduce the 2026-11-17 panels.
 p.add_argument('--fit',choices=['bbox','tight'],default='bbox',help='tight: closest camera that keeps all content of the panel in the frame')
 p.add_argument('--margin',type=float,default=.06,help='tight fit: free fraction of the half-frame on each side')
 p.add_argument('--share-ratio',type=float,default=0,help='tight fit: panels that fit a frame within this ratio of the ground-truth distance share one camera (0: every panel its own)')
 p.add_argument('--reserve-bottom',type=float,default=0,help='tight fit: extra free fraction of the frame height at the bottom (room for the time arrow)')
 p.add_argument('--floor',choices=['per_row','per_panel'],default='per_row',help='per_panel: each panel lowers the floor only for its own content')
 p.add_argument('--floor-size',type=float,default=0,help='side length in m of a larger floor quad whose far edge stays outside the frame (0: keep the 100 m floor)')
 p.add_argument('--zfar',type=float,default=0,help='far clipping distance in m to go with --floor-size')
 p.add_argument('--paper-style',action='store_true',help='row files and review sheets with the labels of the paper instead of the 2026-11-17 row/overview sheets')
 p.add_argument('--dest',default='overlay',help='panel directory below the output root')
 p.add_argument('--verified-only',action='store_true',help='leave out panels whose export failed verify_predictions.json')
 args=p.parse_args()
 global DEST
 DEST=OUT/args.dest
 rows=[r for r in candidates() if (not args.datasets or r['dataset'] in args.datasets) and (not args.ranks or int(r['rank']) in args.ranks) and (not args.seq or r['seq_name']==args.seq)]
 if not rows:p.error('No rows selected')
 if args.palette_json:PALETTE.update(json.loads(Path(args.palette_json).read_text()))
 DEST.mkdir(parents=True,exist_ok=True)
 failed=set()
 if args.verified_only:
  failed={(v['dataset'],v['seq_name'],v['method']) for v in json.loads((OUT/'verify_predictions.json').read_text())['results'] if not v['passed']}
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
  skipped=[m for m in args.methods if (row['dataset'],row['seq_name'],m) in failed]
  geos={m:anchored(geometry(payloads[m],frames,models),payloads[m],payloads['gt'],frames,right,args) for m in args.methods if m not in skipped}
  cameras={m:camera_for(g,front,args) for m,g in geos.items()}
  shared_frame=[]
  if args.shared_camera:
   union=(np.concatenate([g[0] for g in geos.values()]),None,np.concatenate([g[2].reshape(1,-1,3) for g in geos.values()],axis=1),None)
   shared=camera_for(union,front,args);cameras={m:shared for m in geos}
  elif args.fit=='tight':
   cameras,shared_frame=tight_cameras(geos,front,args,args.reserve_bottom)
  # Same floor per row, lowered only enough to reveal all predicted content.
  lowest={m:float(min(g[0][...,1].min(),g[2][...,1].min())) for m,g in geos.items()}
  floor_y=min(0.,min(lowest.values()))-.025
  floors={m:(min(0.,lowest[m])-.025 if args.floor=='per_panel' else floor_y) for m in geos}
  if args.interactive:
   viewer=Viewer(title=f"Static overlay {row['dataset']} {row['seq_name']} | {args.anchor}",size=(1800,850))
   for i,m in enumerate(args.methods):add_overlay(viewer,geos[m],m,frames,right*i*(args.spacing*len(frames)+2))
   style(viewer,floor_y);target=right*((len(args.methods)-1)*(args.spacing*len(frames)+2)+args.spacing*(len(frames)-1))/2+np.array([0,.8,0])
   viewer.scene.camera.target=target;viewer.scene.camera.position=target+cameras[args.methods[0]][1]*len(args.methods)*4
   print('OVERLAY_INTERACTIVE_READY',flush=True);viewer.run();return
  if viewer is None:
   viewer=HeadlessRenderer(size=(args.width,args.height))
   if args.floor_size>0:enlarge_floor(viewer,args.floor_size,args.zfar or 2*args.floor_size)
  style(viewer,floor_y);viewer.scene.camera.fov=args.fov
  folder=DEST/row['dataset']/f"{row['rank']}_{row['seq_name']}";folder.mkdir(parents=True,exist_ok=True)
  metadata={'candidate':row,'frames':frames,'settings':vars(args),'palette':PALETTE,'front':front.tolist(),'shift_axis':right.tolist(),'floor_y':floor_y,'cameras':{}}
  if args.fit=='tight' or args.floor=='per_panel' or skipped:
   metadata.update(floors=floors,shared_frame=shared_frame,skipped_failed_verification=skipped)
  for m in args.methods:
   if m in skipped:
    # A failed export is never drawn; the panel says so instead of showing unverified geometry.
    blank=Image.new('RGB',(args.width,args.height),'white')
    ImageDraw.Draw(blank).text((args.width/2,args.height/2),'excluded: export failed verification',font=font(max(12,args.width//30)),fill='black',anchor='mm')
    blank.save(folder/f'{m}.png');continue
   if floors[m]!=floor_y:style(viewer,floors[m])
   group=add_overlay(viewer,geos[m],m,frames);target,direction,distance=cameras[m]
   viewer.scene.camera.target=target;viewer.scene.camera.position=target+direction*distance
   viewer.get_frame().convert('RGB').save(folder/f'{m}.png')
   viewer.scene.remove(group)
   if floors[m]!=floor_y:style(viewer,floor_y)
   metadata['cameras'][m]={'target':target.tolist(),'distance':distance,'direction':direction.tolist()}
  (folder/'overlay.json').write_text(json.dumps(metadata,indent=2,default=str)+'\n')
  if args.paper_style:
   from compose_paper_figure import compose as compose_paper
   compose_paper([{'dataset':row['dataset'],'folder':folder}],folder/'row',methods=args.methods,arrow=False)
   review_sheet(folder,args.methods,f"{row['dataset'].upper()} rank {row['rank']}  {row['seq_name']}  ({row['obj_name']})  frames {' '.join(map(str,frames))}")
  else:
   compose([row],args.methods,str(folder.relative_to(DEST)/'row'))
  print('OVERLAY_RENDERED',row['dataset'],row['rank'],row['seq_name'],flush=True)
 if viewer:viewer.window.close()
 if args.paper_style:return
 compose(rows,args.methods,'figure_all_candidates')
 first=[next(r for r in rows if r['dataset']==ds) for ds in dict.fromkeys(r['dataset'] for r in rows)]
 compose(first,args.methods,'figure_first_per_dataset')


if __name__=='__main__':main()
