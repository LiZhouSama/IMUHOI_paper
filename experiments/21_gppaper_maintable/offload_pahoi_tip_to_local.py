#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Hot-offload `pahoi_baseline_tip` from `gp3` (`c1`, A100) to idle `local` (RTX 4080S).

Resumes cleanly from `comparisons/pahoi/tip/last.pt` via `run_comparison_chain.sh` (`--resume`).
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
OFFLOAD_ID = "pahoi_baseline_tip"


def main() -> int:
    sbp_files = list((WS / "Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_PAHOI_full/train").glob("*.pt"))
    assert len(sbp_files) > 100, f"Missing local PAHOI SBP cache: found {len(sbp_files)}"

    jobs_c1_path = QDIR / "jobs_c1.json"
    jobs_local_path = QDIR / "jobs_local.json"
    c1_jobs = json.loads(jobs_c1_path.read_text())
    local_jobs = json.loads(jobs_local_path.read_text())

    moving = [j for j in c1_jobs if j["id"] == OFFLOAD_ID]
    if not moving:
        print("pahoi_baseline_tip already moved from c1", flush=True)
        return 0
    assert not (QDIR / "state" / f"{OFFLOAD_ID}.done").exists(), "pahoi_baseline_tip already .done!"

    new_c1 = [j for j in c1_jobs if j["id"] != OFFLOAD_ID]
    existing_local_ids = {j["id"] for j in local_jobs}
    new_local = local_jobs + [j for j in moving if j["id"] not in existing_local_ids]

    print(f"[1/4] Updating gp3 jobs_c1.json ({len(c1_jobs)} -> {len(new_c1)} jobs)...", flush=True)
    new_c1_bytes = json.dumps(new_c1, indent=1).encode("utf-8")
    colab_xfer._put_bytes("gp3", f"{REMOTE_WS}/{CAMP_REL}/queue/jobs_c1.json", new_c1_bytes)
    jobs_c1_path.write_bytes(new_c1_bytes)

    print("[2/4] Stopping pahoi_baseline_tip on gp3 & packing last.pt...", flush=True)
    remote_code = f"""
import glob, json, os, signal, subprocess, time, torch

ws = {REMOTE_WS!r}
camp = ws + "/" + {CAMP_REL!r}
state_dir = camp + "/queue/state"

ps_out = subprocess.check_output(["ps", "-eo", "pid=,pgid=,args="], text=True).splitlines()
killed = []
imhd_alive = []
for line in ps_out:
    parts = line.strip().split(None, 2)
    if len(parts) < 3:
        continue
    pid, pgid, cmd = int(parts[0]), int(parts[1]), parts[2]
    if "comparisons/imhd" in cmd and "tip" in cmd:
        imhd_alive.append(pid)
    if ("comparisons/pahoi" in cmd or "--dataset pahoi" in cmd) and "tip" in cmd and "campaign_runner" not in cmd:
        try:
            os.killpg(pgid, signal.SIGTERM)
            killed.append((pid, pgid))
        except ProcessLookupError:
            pass

print("SENT_SIGTERM:", killed, "IMHD_TIP_PIDS:", imhd_alive, flush=True)
time.sleep(24)

for tag in ("attempt1", "failed"):
    p = f"{{state_dir}}/pahoi_baseline_tip.{{tag}}"
    if os.path.exists(p):
        os.remove(p)
        print("REMOVED_MARKER:", p, flush=True)

ps_after = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
assert "--dataset imhd" in ps_after, "ERROR: imhd_baseline_tip not found after stop!"
assert "--dataset pahoi" not in ps_after, "ERROR: pahoi_baseline_tip still running!"

run_dir = f"{{camp}}/comparisons/pahoi/tip"
last_pt = os.path.join(run_dir, "last.pt")
ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
print("LAST_EPOCH:", ckpt.get("epoch"), "BEST_EVAL:", ckpt.get("best_eval"), flush=True)

rel_files = []
for fn in ("last.pt", "best.pt", "history.jsonl", "chain.log"):
    fp = os.path.join(run_dir, fn)
    if os.path.isfile(fp):
        rel_files.append(os.path.relpath(fp, ws))

tar_out = "/content/pahoi_tip_offload.tar.zst"
if os.path.exists(tar_out):
    os.remove(tar_out)
cmd = ["bash", "-lc", "tar -C " + ws + " -cf - " + " ".join(repr(r) for r in rel_files) + " | zstd -1 -T0 -o " + tar_out]
subprocess.check_call(cmd)
print("PACKED_BYTES:", os.path.getsize(tar_out), "FILES:", rel_files, flush=True)
"""
    out = colab_xfer._exec_py("gp3", remote_code, timeout=240)
    print(out, flush=True)

    local_tar = "/tmp/pahoi_tip_offload.tar.zst"
    print("[3/4] Downloading /content/pahoi_tip_offload.tar.zst from gp3 -> WSL...", flush=True)
    colab_xfer.cmd_download("gp3", "/content/pahoi_tip_offload.tar.zst", local_tar, workers=4)
    colab_xfer._exec_py("gp3", "import os; os.path.exists('/content/pahoi_tip_offload.tar.zst') and os.remove('/content/pahoi_tip_offload.tar.zst'); print('CLEAN_REMOTE')", timeout=60)

    print(f"[4/4] Extracting {local_tar} into {WS} and updating jobs_local.json...", flush=True)
    subprocess.check_call(["bash", "-lc", f"zstd -dc {local_tar!r} | tar -C {str(WS)!r} -xf -"])
    os.remove(local_tar)
    for tag in ("attempt1", "failed"):
        st = QDIR / "state" / f"{OFFLOAD_ID}.{tag}"
        if st.exists():
            st.unlink()

    jobs_local_path.write_text(json.dumps(new_local, indent=1))
    print(f"SUCCESS: jobs_c1={len(new_c1)}, jobs_local={len(new_local)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
