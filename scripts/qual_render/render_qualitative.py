#!/usr/bin/env python3
"""Offline mesh viewing and paper keyframe grids; never runs model inference.

Usage:
 python scripts/qual_render/render_qualitative.py --export_png
 python scripts/qual_render/render_qualitative.py --interactive --datasets omomo --ranks 1

Interactive: scene tree toggles each named lane; keys 1..5 jump to keyframes,
W/E jump to candidate window start/end; normal aitviewer playback is synchronized.
PNG cameras share GT-window target across all methods, preserving world drift.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json
import math
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from common import OUT, METHODS, candidates, gpu_gate

LABELS={'gt':'GT','ours':'IMUHOI++','imuhoi':'IMUHOI','dip18':'DIP (GT root trans.)','tip':'TIP','transpose':'TransPose','globalpose':'GlobalPose'}
COLORS={'gt':'#999999','ours':'#3366cc','imuhoi':'#eda100','dip18':'#8f3caa','tip':'#138a35','transpose':'#df5598','globalpose':'#974414'}


def rgba(hex_value,alpha=1):
    return tuple(int(hex_value.lstrip('#')[i:i+2],16)/255 for i in (0,2,4))+(alpha,)


def geometry(payload, frames, body_models):
    from utils.human_pose import load_body_model
    from utils.rotation_conversions import matrix_to_axis_angle
    from vis_IMUHOI import _smpl_forward_chunked, load_object_geometry
    path=payload['body_model_path']
    if path not in body_models:
        body_models[path]=load_body_model(str(ROOT/path) if not Path(path).is_absolute() else path).eval()
    body=body_models[path]
    local=payload['local_rot'][frames,:22]
    axis=matrix_to_axis_angle(local.double()).float().reshape(len(frames),22,3)
    with torch.inference_mode():
        verts,_=_smpl_forward_chunked(body,axis[:,1:].reshape(-1,63),axis[:,0],payload['root_trans'][frames],chunk=32)
    obj,faces=load_object_geometry(payload['obj_name'],payload['obj_rot'][frames],payload['obj_trans'][frames],
        payload['obj_scale'][frames],obj_geo_root=str(ROOT/payload['object_geo_root']),device='cpu',max_faces=6000)
    if obj is None or len(faces)==0:
        raise RuntimeError(f"Missing object mesh: {payload['dataset']} {payload['obj_name']}")
    return verts.numpy(),body.f.cpu().numpy(),obj.numpy(),faces


def setup_camera(viewer,target,args,distance=None):
    viewer.auto_set_camera_target=False
    viewer.auto_set_floor=False
    az=math.radians(args.azimuth);el=math.radians(args.elevation)
    d=distance or args.distance
    viewer.scene.camera.target=np.array(target,dtype=np.float32)
    viewer.scene.camera.position=np.array(target)+d*np.array([math.sin(az)*math.cos(el),math.sin(el),math.cos(az)*math.cos(el)])


def nodes(viewer,geo,label,color,offset=None,alpha=1):
    from vis_IMUHOI import StableMeshes
    from aitviewer.scene.node import Node
    group=Node(name=label,n_frames=len(geo[0]))
    shift=np.zeros(3) if offset is None else np.asarray(offset)
    human=StableMeshes(geo[0]+shift,geo[1],name='Human',color=rgba(color,alpha))
    obj=StableMeshes(geo[2]+shift,geo[3],name='Object',color=(0.32,0.36,0.40,alpha))
    group.add(human,obj);viewer.scene.add(group)
    return group


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--interactive',action='store_true');p.add_argument('--export_png',action='store_true')
    p.add_argument('--datasets',nargs='+');p.add_argument('--ranks',nargs='+',type=int);p.add_argument('--seq')
    p.add_argument('--methods',nargs='+',choices=['gt']+METHODS,default=['gt']+METHODS)
    p.add_argument('--width',type=int,default=480);p.add_argument('--height',type=int,default=480)
    p.add_argument('--distance',type=float,default=4.5);p.add_argument('--elevation',type=float,default=12)
    p.add_argument('--azimuth',type=float,default=35);p.add_argument('--lane-offset',type=float,default=3)
    p.add_argument('--center-own-root',action='store_true');p.add_argument('--ghost',action='store_true')
    p.add_argument('--fixed-distance',action='store_true',help='Disable shared fit-to-all adjustment; may crop drifted predictions')
    p.add_argument('--colors-json',help='JSON mapping method ID to hex color')
    args=p.parse_args()
    if not(args.interactive or args.export_png):p.error('Choose --interactive or --export_png')
    verification=json.loads((OUT/'verify_predictions.json').read_text())
    if not verification.get('rendering_permitted'):raise RuntimeError('Full prediction verification has not passed')
    if args.colors_json:COLORS.update(json.loads(Path(args.colors_json).read_text()))
    selected=[r for r in candidates() if (not args.datasets or r['dataset'] in args.datasets) and
        (not args.ranks or int(r['rank']) in args.ranks) and (not args.seq or r['seq_name']==args.seq)]
    if not selected:p.error('No matching candidates')
    gpu_gate();torch.set_num_threads(4)
    from aitviewer.configuration import CONFIG as C
    C.update_conf({'z_up':False})
    from aitviewer.viewer import Viewer
    from aitviewer.headless import HeadlessRenderer
    body_models={}
    viewer=None
    for row in selected:
        folder=OUT/'predictions'/row['dataset']/row['seq_name']
        passed_methods={v['method'] for v in verification['results'] if v['dataset']==row['dataset'] and v['seq_name']==row['seq_name'] and v['passed']}
        methods=[m for m in args.methods if m=='gt' or m in passed_methods]
        skipped=[m for m in args.methods if m not in methods]
        payloads={m:torch.load(folder/f'{m}.pt',map_location='cpu') for m in set(methods+['gt'])}
        keys=[int(x) for x in row['keyframes'].split(';')]
        start,end=int(row['window_start']),int(row['window_end'])
        target=payloads['gt']['root_trans'][start:end+1].mean(0).numpy()
        target[1]=0.85
        frames=list(range(start,end+1)) if args.interactive else keys
        geos={m:geometry(payloads[m],frames,body_models) for m in payloads}
        # Keep the target GT-anchored while fitting every method into one camera.
        shared_distance=args.distance
        if not args.fixed_distance and not args.center_own_root:
            az,el=math.radians(args.azimuth),math.radians(args.elevation)
            outward=np.array([math.sin(az)*math.cos(el),math.sin(el),math.cos(az)*math.cos(el)])
            right=np.array([math.cos(az),0,-math.sin(az)])
            up=np.cross(outward,right)
            tangent=math.tan(math.radians(45/2))
            for geo in geos.values():
                for vertices in (geo[0],geo[2]):
                    delta=vertices.reshape(-1,3)-target
                    depths=delta@outward
                    required=np.maximum(np.abs(delta@right)/(tangent*args.width/args.height),np.abs(delta@up)/tangent)
                    shared_distance=max(shared_distance,float(np.max(depths+1.10*required))+0.15)
        if args.interactive:
            class QualViewer(Viewer):
                def key_event(self,key,action,modifiers):
                    super().key_event(key,action,modifiers)
                    if action != self.wnd.keys.ACTION_PRESS:return
                    for i,f in enumerate(keys):
                        if key==getattr(self.wnd.keys,f'NUMBER_{i+1}',-999):self.scene.current_frame_id=f-start
                    if key==self.wnd.keys.W:self.scene.current_frame_id=0
                    if key==self.wnd.keys.E:self.scene.current_frame_id=end-start
            viewer=QualViewer(title=f"{row['dataset']} {row['seq_name']} frames {start}-{end}; 1..5 keyframes, W/E window bounds",size=(1600,900))
            for i,m in enumerate(methods):nodes(viewer,geos[m],LABELS[m],COLORS[m],[i*args.lane_offset,0,0])
            centre=target.copy();centre[0]+=(len(methods)-1)*args.lane_offset/2
            setup_camera(viewer,centre,args,max(args.distance,len(methods)*args.lane_offset*0.8))
            viewer.scene.floor.enabled=False
            viewer.run_animations=False;viewer.playback_fps=30
            print('INTERACTIVE_READY',flush=True);viewer.run();return 0
        if viewer is None:viewer=HeadlessRenderer(size=(args.width,args.height))
        viewer.run_animations=False
        viewer.scene.floor.position[1]=0
        # An opaque floor would hide below-ground prediction errors.
        viewer.scene.floor.enabled=False
        destination=OUT/'renders'/row['dataset']/f"{row['rank']}_{row['seq_name']}"
        destination.mkdir(parents=True,exist_ok=True)
        grid=Image.new('RGB',(len(keys)*args.width+210,len(methods)*(args.height+30)+40),'white')
        draw=ImageDraw.Draw(grid)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
        for k,frame in enumerate(keys):draw.text((210+k*args.width+12,10),f'Frame {frame}',fill='#222222',font=font)
        for i,m in enumerate(methods):
            group=nodes(viewer,geos[m],LABELS[m],COLORS[m])
            ghost=nodes(viewer,geos['gt'],'GT ghost',COLORS['gt'],alpha=0.18) if args.ghost and m!='gt' else None
            cam_target=target.copy()
            if args.center_own_root:
                cam_target=payloads[m]['root_trans'][start:end+1].mean(0).numpy();cam_target[1]=0.85
            setup_camera(viewer,cam_target,args,shared_distance)
            draw.text((12,40+i*(args.height+30)+20),LABELS[m],fill='#222222',font=font)
            draw.rectangle((12,40+i*(args.height+30)+50,38,40+i*(args.height+30)+58),fill=COLORS[m])
            for k,frame in enumerate(keys):
                viewer.scene.current_frame_id=k
                image=viewer.get_frame().convert('RGB')
                individual=Image.new('RGB',(args.width,args.height+30),'white')
                individual.paste(image,(0,0))
                ImageDraw.Draw(individual).text((8,args.height+5),f'{LABELS[m]} | frame {frame}',font=font,fill='#222222')
                individual.save(destination/f'{m}_{frame:06d}.png')
                grid.paste(image,(210+k*args.width,40+i*(args.height+30)))
            viewer.scene.remove(group)
            if ghost is not None:viewer.scene.remove(ghost)
        grid.save(destination/'grid.png')
        (destination/'render.json').write_text(json.dumps(dict(candidate=row,settings=vars(args),camera_target=target.tolist(),
            rendered_methods=methods,skipped_failed_methods=skipped,labels=LABELS,colors=COLORS,shared_camera_distance=shared_distance,world_coordinates_preserved=True),indent=2)+'\n')
        print(f'RENDERED {destination}',flush=True)
    if viewer is not None:viewer.window.close()
    return 0


if __name__=='__main__':raise SystemExit(main())
