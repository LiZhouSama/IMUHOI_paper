"""IMU-HOI prediction on the corrected bag_003 (demo/captures_corrected) in the key layout that render_intro.py reads.  prepare_v8.py <*_infer.pt of IMU-HOI>"""
import sys; from pathlib import Path; import torch
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R),str(R/"demo")]
from backend.inference.imuhoi_runner import _torch_load_compat as L
KEYS=dict(obj_trans_pub="pred_obj_trans",obj_trans_raw="pred_obj_trans_raw",obj_rot="pred_obj_rot",contact_prob="pred_contact",joints24="pred_joints_24",palms="pred_palms",root_trans="pred_trans",root_orient="pred_root_orient",pose_body="pred_pose_body",obj_vel="pred_obj_vel",gating_weights="pred_gating_weights")
p=L(sys.argv[1],"cpu"); o={k:p[v] for k,v in KEYS.items()}; o.update(source=str(sys.argv[1]),model=p["model_name"]); O=R/"outputs/intro_fig_20261223/v8"; O.mkdir(exist_ok=True); torch.save(o,str(O/"imuhoi_bag_003.pt")); print({k:tuple(v.shape) for k,v in o.items() if hasattr(v,"shape")})
