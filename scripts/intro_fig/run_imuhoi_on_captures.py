"""Run the unified 5-dataset IMU-HOI baseline online on every real capture (same input dict as IMU-HOI++)."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
for p in (R, R / "demo", R / "scripts/badminton_eval_20261217"):
    sys.path.insert(0, str(p))
import numpy as np, torch
from run_compare_imuhoi_and_render import load_unified_imuhoi_frozen_hp_model, run_imuhoi_inference
from backend.inference.imuhoi_runner import build_inference_data_dict, _pad_tail_for_lookahead, _torch_load_compat

OUT = R / "outputs/intro_fig_20261223/imuhoi"
dev = torch.device("cuda:0")
model, _ = load_unified_imuhoi_frozen_hp_model(dev)

def switches(c):
    b = c[:, :2] > 0.5
    return int((b[1:] != b[:-1]).sum())

for t in json.load(open(R / "demo/captures/online_inference_summary.json"))["takes"]:
    ex = R / "demo/captures" / t["take_id"] / "exports"
    seq = _torch_load_compat(ex / t["pt_file"], "cpu")
    dd, _ = build_inference_data_dict(seq, device=dev)
    T = dd["human_imu"].shape[1]
    r = run_imuhoi_inference(model, _pad_tail_for_lookahead(dd, 10))
    r = {k: (v[:T] if isinstance(v, torch.Tensor) else v) for k, v in r.items()}
    r["take_id"], r["pt_file"] = t["take_id"], t["pt_file"]
    torch.save(r, OUT / t["pt_file"])
    o = _torch_load_compat(ex / t["infer_file"], "cpu")
    ci, co = r["contact_prob"].numpy(), o["pred_contact"].numpy()
    gt = seq["trans"].numpy()
    ei = np.linalg.norm(r["root_trans"].numpy() - gt[:T], axis=-1)
    dobj = np.linalg.norm(r["obj_trans_pub"].numpy() - o["pred_obj_trans"].numpy()[:T], axis=-1)
    print(f"{t['pt_file']:20s} T={T} sw IH={switches(ci)} ours={switches(co)} | root IH={ei.mean()*100:.0f} ours={t['root_err_cm']:.0f} | "
          f"obj IH-ours mean={dobj.mean()*100:.0f} end={dobj[-30:].mean()*100:.0f} cm", flush=True)
