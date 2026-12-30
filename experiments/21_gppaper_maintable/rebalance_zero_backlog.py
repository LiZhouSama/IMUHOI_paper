#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Zero-backlog final rebalance:
1. Pull imhd_hp/best.pt and pahoi_hp/best.pt from gp1 (c3) to local workspace via REST.
2. Shrink gp1 (jobs_c3.json: 16 -> 10, removing imhd_*_imuhoi and pahoi_*_imuhoi so gp1 has 0 training backlog!).
3. Shrink gp3 (jobs_c1.json: 18 -> 17, removing unstarted pahoi_baseline_dip18 so gp3 has 0 backlog!).
4. Append pahoi_baseline_dip18 + imhd_vc_imuhoi + imhd_ot_imuhoi3b + imhd_eval_imuhoi to jobs_local.json
   so local RTX 4080S seamlessly runs them right after behave_baseline_tip!
5. Upload bundle_imhd_pahoi.tar.zst + pahoi_hp/best.pt + pahoi_hp.done to gp2 (L4, which has 2 free slots now!)
   and append pahoi_vc_imuhoi + pahoi_ot_imuhoi3b + pahoi_eval_imuhoi to jobs_c2.json!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import colab_xfer  # noqa: E402

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
CAMP = WS / CAMP_REL
QDIR = CAMP / "queue"
RQ = f"/content/IMUHOI_gppaper/{CAMP_REL}/queue"

IMHD_IMUHOI_IDS = ["imhd_vc_imuhoi", "imhd_ot_imuhoi3b", "imhd_eval_imuhoi"]
PAHOI_IMUHOI_IDS = ["pahoi_vc_imuhoi", "pahoi_ot_imuhoi3b", "pahoi_eval_imuhoi"]


def write_local_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> int:
    # 1. Discover exact remote paths of imhd_hp/best.pt and pahoi_hp/best.pt on gp1
    probe = colab_xfer._exec_py(
        "gp1",
        f"""
import glob, json, os
os.chdir('/content/IMUHOI_gppaper')
imhd_p = sorted(glob.glob('{CAMP_REL}/train/imhd/hp/human_pose_*_imhd_hp_gppaper/best.pt'))
pahoi_p = sorted(glob.glob('{CAMP_REL}/train/pahoi/hp/human_pose_*_pahoi_hp_gppaper/best.pt'))
print('HP_PATHS:' + json.dumps({{'imhd': imhd_p[-1], 'pahoi': pahoi_p[-1]}}))
""",
        timeout=60,
    )
    hp_paths = None
    for line in probe.splitlines():
        if line.startswith("HP_PATHS:"):
            hp_paths = json.loads(line[len("HP_PATHS:"):])
    assert hp_paths is not None, probe
    print("Found HP best.pt paths on gp1:", hp_paths, flush=True)

    for ds, rel_pt in hp_paths.items():
        local_pt = WS / rel_pt
        local_pt.parent.mkdir(parents=True, exist_ok=True)
        if not local_pt.is_file():
            data = colab_xfer._get_bytes("gp1", f"/content/IMUHOI_gppaper/{rel_pt}")
            local_pt.write_bytes(data)
            print(f"[local] Downloaded {rel_pt} ({len(data)/1e6:.2f} MB)", flush=True)

    # 2. Load current queue files & extract job definitions
    jobs_c3 = json.loads((QDIR / "jobs_c3.json").read_text())
    jobs_c1 = json.loads((QDIR / "jobs_c1.json").read_text())
    jobs_c2 = json.loads((QDIR / "jobs_c2.json").read_text())
    jobs_local = json.loads((QDIR / "jobs_local.json").read_text())

    imhd_jobs = [j for j in jobs_c3 if j["id"] in IMHD_IMUHOI_IDS]
    pahoi_jobs = [j for j in jobs_c3 if j["id"] in PAHOI_IMUHOI_IDS]
    pahoi_dip = next(j for j in jobs_c1 if j["id"] == "pahoi_baseline_dip18")
    assert len(imhd_jobs) == 3 and len(pahoi_jobs) == 3

    # Verify none of these 7 jobs have started yet
    done_set = {p.stem for p in (QDIR / "state").glob("*.done")}
    assert not (done_set & set(IMHD_IMUHOI_IDS + PAHOI_IMUHOI_IDS + ["pahoi_baseline_dip18"]))

    # 3. Shrink jobs_c3.json (16 -> 10) on gp1 and jobs_c1.json (18 -> 17) on gp3
    new_c3 = [j for j in jobs_c3 if j["id"] not in set(IMHD_IMUHOI_IDS + PAHOI_IMUHOI_IDS)]
    new_c1 = [j for j in jobs_c1 if j["id"] != "pahoi_baseline_dip18"]
    assert len(new_c3) == 10 and len(new_c1) == 17

    c3_bytes = (json.dumps(new_c3, indent=1) + "\n").encode("utf-8")
    c1_bytes = (json.dumps(new_c1, indent=1) + "\n").encode("utf-8")
    colab_xfer._put_bytes("gp1", f"{RQ}/jobs_c3.json", c3_bytes)
    write_local_atomic(QDIR / "jobs_c3.json", c3_bytes.decode("utf-8"))
    colab_xfer._put_bytes("gp3", f"{RQ}/jobs_c1.json", c1_bytes)
    write_local_atomic(QDIR / "jobs_c1.json", c1_bytes.decode("utf-8"))
    print("[gp1 & gp3] Removed 7 backlog jobs -> 0 unstarted training backlog on gp1 and gp3!", flush=True)

    # 4. Append pahoi_baseline_dip18 + imhd_imuhoi chain to jobs_local.json (10 -> 14)
    local_ids = {j["id"] for j in jobs_local}
    for j in [pahoi_dip, *imhd_jobs]:
        if j["id"] not in local_ids:
            jobs_local.append(j)
    assert len(jobs_local) == 14
    write_local_atomic(QDIR / "jobs_local.json", json.dumps(jobs_local, indent=1) + "\n")
    print("[local] Appended pahoi_baseline_dip18 + imhd_imuhoi chain (14 total jobs on local)!", flush=True)

    # 5. Stage bundle_imhd_pahoi.tar.zst + pahoi_hp/best.pt + pahoi_hp.done onto gp2 (c2) BEFORE exposing jobs_c2.json!
    bundle = "/tmp/gppaper_bundles/bundle_imhd_pahoi.tar.zst"
    print("[gp2] Streaming & unpacking bundle_imhd_pahoi.tar.zst (1.6 GB) onto gp2 (L4)...", flush=True)
    colab_xfer.cmd_upload_tar(
        "gp2",
        bundle,
        "/content/IMUHOI_gppaper",
        "/content/IMUHOI_gppaper/.bundle_imhd_pahoi_done",
        workers=4,
    )
    pahoi_rel = hp_paths["pahoi"]
    colab_xfer._exec_py(
        "gp2",
        f"import os; os.makedirs('/content/IMUHOI_gppaper/{os.path.dirname(pahoi_rel)}', exist_ok=True); print('DIR_OK')",
        timeout=30,
    )
    colab_xfer._put_bytes("gp2", f"/content/IMUHOI_gppaper/{pahoi_rel}", (WS / pahoi_rel).read_bytes())
    colab_xfer._put_bytes("gp2", f"{RQ}/state/pahoi_hp.done", (QDIR / "state" / "pahoi_hp.done").read_bytes())

    c2_ids = {j["id"] for j in jobs_c2}
    for j in pahoi_jobs:
        if j["id"] not in c2_ids:
            jobs_c2.append(j)
    assert len(jobs_c2) == 14
    c2_bytes = (json.dumps(jobs_c2, indent=1) + "\n").encode("utf-8")
    colab_xfer._put_bytes("gp2", f"{RQ}/jobs_c2.json", c2_bytes)
    write_local_atomic(QDIR / "jobs_c2.json", c2_bytes.decode("utf-8"))
    print("[gp2] Pushed pahoi_hp/best.pt + jobs_c2.json (11 -> 14)! Total unique jobs: 14+17+14+10 = 55!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
