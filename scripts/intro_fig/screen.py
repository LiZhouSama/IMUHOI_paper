"""Screen captures: contact switches, hand-object distance, rest drift for IMU-HOI vs IMU-HOI++; plot curves."""
import json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
from backend.inference.imuhoi_runner import _torch_load_compat as L
R = Path(__file__).resolve().parents[2]; O = R / "outputs/intro_fig_20261223"
man = {t["take_id"]: t for t in json.load(open(R/"demo/captures/online_inference_summary.json"))["takes"]}
(O/"curves").mkdir(exist_ok=True)
for t in man.values():
    f = O/"imuhoi"/t["pt_file"]
    if not f.exists(): continue
    ex = R/"demo/captures"/t["take_id"]/"exports"
    s, o, i = L(ex/t["pt_file"], "cpu"), L(ex/t["infer_file"], "cpu"), L(f, "cpu")
    n = min(len(o["pred_contact"]), len(i["contact_prob"]))
    if t is list(man.values())[0]: print(sorted(o.keys())); print(sorted(s.keys()))
    co, ci = o["pred_contact"][:n].numpy(), i["contact_prob"][:n].numpy()
    po, pi = o["pred_obj_trans"][:n].numpy(), i["obj_trans_pub"][:n].numpy()
    sw = lambda c: int(((c[1:, :2] > .5) != (c[:-1, :2] > .5)).sum())
    both = lambda c: ((c[:, 0] > .5) & (c[:, 1] > .5)).mean()*100
    # rest frames: object IMU quasi-static, judged from measured orientation and acceleration
    acc = i["obj_rot"][:n].numpy(); still = np.linalg.norm(acc[5:] - acc[:-5], axis=(1, 2)) < .02
    still = np.r_[still, np.zeros(5, bool)]
    v = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1)*30
    print(f"{t['pt_file'][:-3]:12s} sw IH {sw(ci):3d} ours {sw(co):3d} | both% IH {both(ci):3.0f} ours {both(co):3.0f} | still {still.mean()*100:3.0f}% speed@still cm/s IH {v(pi)[still[:-1]].mean()*100:5.1f} ours {v(po)[still[:-1]].mean()*100:5.1f} | y range IH {pi[:,1].min():.2f}..{pi[:,1].max():.2f} ours {po[:,1].min():.2f}..{po[:,1].max():.2f}")
    fig, ax = plt.subplots(5, 1, figsize=(16, 9), sharex=True); x = np.arange(n)
    for k, nm in enumerate(["L", "R"]):
        ax[k].plot(x, ci[:, k], "r", lw=1, label="IMU-HOI"); ax[k].plot(x, co[:, k], "b", lw=1, label="ours"); ax[k].set_ylabel(nm)
    ax[2].plot(x, ci[:, 2], "r", x, co[:, 2], "b"); ax[2].fill_between(x, 0, still, color="gray", alpha=.3); ax[2].set_ylabel("move")
    ax[3].plot(x, pi[:, 1], "r", x, po[:, 1], "b"); ax[3].set_ylabel("obj y")
    ax[4].plot(x, np.linalg.norm(pi-po, axis=1), "k"); ax[4].set_ylabel("|IH-ours|"); ax[0].legend()
    ax[4].set_xticks(range(0, n, 100)); [a.grid(alpha=.3) for a in ax]
    fig.tight_layout(); fig.savefig(O/"curves"/(t["pt_file"][:-3]+".png"), dpi=60); plt.close(fig)
