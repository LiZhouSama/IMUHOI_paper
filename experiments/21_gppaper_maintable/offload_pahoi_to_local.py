#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Hot-offload `pahoi_ot_full` + `pahoi_eval_full` from `gp1` (`c3`, L4) to idle `local` (RTX 4080S).

Steps:
1. Remove `pahoi_ot_full` + `pahoi_eval_full` from `jobs_c3.json` (10 -> 8 jobs) and upload to `gp1` FIRST
   so `campaign_runner.py --lane c3` will not respawn `pahoi_ot_full`.
2. Kill ONLY the `pahoi_ot_full` child process group on `gp1` (`imhd_ot_full` continues solo on L4),
   wait 25s for `c3` runner to reap it, and remove any `.attempt1`/`.failed` marker for `pahoi_ot_full`.
3. Archive `train/pahoi/hp/*/best.pt`, `train/pahoi/vc_ours/*/best.pt`, and `train/pahoi/ot_full/*/{best.pt,last.pt}`
   (excluding `config.yaml` and `*.tmp` so local `merge_config` uses `configs/local/pahoi_ot_full.yaml`)
   into `/content/pahoi_offload.tar.zst` and download to local WSL.
4. Extract checkpoints into local workspace, clean `/tmp/pahoi_offload.tar.zst` + remote tar, and append
   `pahoi_ot_full` + `pahoi_eval_full` to `jobs_local.json` (14 -> 16 jobs; total remains 55 unique jobs).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WS = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import colab_xfer  # noqa: E402

CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
REMOTE_WS = "/content/IMUHOI_gppaper"
QDIR = WS / CAMP_REL / "queue"
OFFLOAD_IDS = {"pahoi_ot_full", "pahoi_eval_full"}


def main() -> int:
    jobs_c3_path = QDIR / "jobs_c3.json"
    jobs_local_path = QDIR / "jobs_local.json"
    c3_jobs = json.loads(jobs_c3_path.read_text())
    local_jobs = json.loads(jobs_local_path.read_text())

    moving = [j for j in c3_jobs if j["id"] in OFFLOAD_IDS]
    if not moving:
        already_local = [j["id"] for j in local_jobs if j["id"] in OFFLOAD_IDS]
        print(f"Already moved to local: {already_local}", flush=True)
        return 0

    for jid in OFFLOAD_IDS:
        assert not (QDIR / "state" / f"{jid}.done").exists(), f"{jid} already .done!"

    new_c3 = [j for j in c3_jobs if j["id"] not in OFFLOAD_IDS]
    existing_local_ids = {j["id"] for j in local_jobs}
    new_local = local_jobs + [j for j in moving if j["id"] not in existing_local_ids]

    print(f"[1/4] Updating gp1 jobs_c3.json ({len(c3_jobs)} -> {len(new_c3)} jobs)...", flush=True)
    new_c3_bytes = json.dumps(new_c3, indent=1).encode("utf-8")
    colab_xfer._put_bytes("gp1", f"{REMOTE_WS}/{CAMP_REL}/queue/jobs_c3.json", new_c3_bytes)
    jobs_c3_path.write_bytes(new_c3_bytes)

    print("[2/4] Stopping pahoi_ot_full on gp1 (leaving imhd_ot_full solo) & packing checkpoints...", flush=True)
    remote_code = f"""
import glob, json, os, signal, subprocess, time, torch

ws = {REMOTE_WS!r}
camp = ws + "/" + {CAMP_REL!r}
state_dir = camp + "/queue/state"

# Find pahoi_ot_full process(es)
ps_out = subprocess.check_output(["ps", "-eo", "pid=,pgid=,args="], text=True).splitlines()
killed = []
imhd_alive = []
for line in ps_out:
    parts = line.strip().split(None, 2)
    if len(parts) < 3:
        continue
    pid, pgid, cmd = int(parts[0]), int(parts[1]), parts[2]
    if "imhd_ot_full" in cmd and "python" in cmd:
        imhd_alive.append(pid)
    if "pahoi_ot_full" in cmd and "campaign_runner" not in cmd:
        try:
            os.killpg(pgid, signal.SIGTERM)
            killed.append((pid, pgid))
        except ProcessLookupError:
            pass

print("SENT_SIGTERM:", killed, "IMHD_PIDS:", imhd_alive, flush=True)
time.sleep(24)

for tag in ("attempt1", "failed"):
    p = f"{{state_dir}}/pahoi_ot_full.{{tag}}"
    if os.path.exists(p):
        os.remove(p)
        print("REMOVED_MARKER:", p, flush=True)

# Verify imhd_ot_full still alive
ps_after = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
assert "imhd_ot_full" in ps_after, "ERROR: imhd_ot_full not found after stop!"
assert "pahoi_ot_full" not in ps_after, "ERROR: pahoi_ot_full still running!"

# Inspect checkpoint epochs
ot_dirs = sorted(glob.glob(f"{{camp}}/train/pahoi/ot_full/object_trans_v2_*_pahoi_ot_full_gppaper"))
assert len(ot_dirs) == 1, f"Expected 1 ot_full dir, got {{ot_dirs}}"
ot_dir = ot_dirs[0]
last_pt = os.path.join(ot_dir, "last.pt")
best_pt = os.path.join(ot_dir, "best.pt")
ckpt_last = torch.load(last_pt, map_location="cpu", weights_only=False)
ckpt_best = torch.load(best_pt, map_location="cpu", weights_only=False) if os.path.isfile(best_pt) else {{}}
print("CKPT_EPOCHS:", json.dumps({{
    "ot_dir": os.path.relpath(ot_dir, ws),
    "last_epoch": ckpt_last.get("epoch"),
    "best_epoch": ckpt_best.get("epoch"),
    "best_loss": ckpt_last.get("best_loss"),
}}), flush=True)

# Pack hp best.pt, vc_ours best.pt, and ot_full best.pt + last.pt (excluding config.yaml and *.tmp)
rel_files = []
for pat in (
    f"{CAMP_REL}/train/pahoi/hp/human_pose_*_pahoi_hp_gppaper/best.pt",
    f"{CAMP_REL}/train/pahoi/vc_ours/velocity_contact_v5_*_pahoi_vc_v5_gppaper/best.pt",
    f"{CAMP_REL}/train/pahoi/vc_ours/velocity_contact_v5_*_pahoi_vc_v5_gppaper/final.pt",
    f"{CAMP_REL}/train/pahoi/ot_full/object_trans_v2_*_pahoi_ot_full_gppaper/best.pt",
    f"{CAMP_REL}/train/pahoi/ot_full/object_trans_v2_*_pahoi_ot_full_gppaper/last.pt",
):
    hits = sorted(glob.glob(os.path.join(ws, pat)))
    for h in hits:
        rel_files.append(os.path.relpath(h, ws))

assert len(rel_files) >= 4, f"Missing expected checkpoint files: {{rel_files}}"
tar_out = "/content/pahoi_offload.tar.zst"
if os.path.exists(tar_out):
    os.remove(tar_out)
cmd = ["bash", "-lc", "tar -C " + ws + " -cf - " + " ".join(repr(r) for r in rel_files) + " | zstd -1 -T0 -o " + tar_out]
subprocess.check_call(cmd)
print("PACKED_BYTES:", os.path.getsize(tar_out), "FILES:", len(rel_files), flush=True)
"""
    out = colab_xfer._exec_py("gp1", remote_code, timeout=240)
    print(out, flush=True)

    local_tar = "/tmp/pahoi_offload.tar.zst"
    print("[3/4] Downloading /content/pahoi_offload.tar.zst from gp1 -> WSL...", flush=True)
    colab_xfer.cmd_download("gp1", "/content/pahoi_offload.tar.zst", local_tar, workers=4)
    colab_xfer._exec_py("gp1", "import os; os.path.exists('/content/pahoi_offload.tar.zst') and os.remove('/content/pahoi_offload.tar.zst'); print('CLEAN_REMOTE')", timeout=60)

    print(f"[4/4] Extracting {local_tar} into {WS} and updating jobs_local.json...", flush=True)
    # Remove any pre-existing config.yaml in local pahoi/ot_full run dir just in case
    subprocess.check_call(["bash", "-lc", f"zstd -dc {local_tar!r} | tar -C {str(WS)!r} -xf -"])
    os.remove(local_tar)
    for tag in ("attempt1", "failed"):
        st = QDIR / "state" / f"pahoi_ot_full.{tag}"
        if st.exists():
            st.unlink()

    for cfg_snap in (WS / CAMP_REL / "train/pahoi/ot_full").glob("object_trans_v2_*_pahoi_ot_full_gppaper/config.yaml"):
        cfg_snap.unlink()

    jobs_local_path.write_text(json.dumps(new_local, indent=1))
    print(f"SUCCESS: jobs_c3={len(new_c3)}, jobs_local={len(new_local)} (sum={len(new_c3)+len(new_local)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
