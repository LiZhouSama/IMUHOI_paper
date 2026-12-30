#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Finish staging pahoi_hp/best.pt (via chunked tar.zst) + jobs_c2.json onto gp2."""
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
QDIR = WS / CAMP_REL / "queue"
RQ = f"/content/IMUHOI_gppaper/{CAMP_REL}/queue"
PAHOI_IMUHOI_IDS = ["pahoi_vc_imuhoi", "pahoi_ot_imuhoi3b", "pahoi_eval_imuhoi"]


def main() -> int:
    # Ensure bundle_imhd_pahoi is unpacked (no-op if marker exists)
    colab_xfer.cmd_upload_tar(
        "gp2",
        "/tmp/gppaper_bundles/bundle_imhd_pahoi.tar.zst",
        "/content/IMUHOI_gppaper",
        "/content/IMUHOI_gppaper/.bundle_imhd_pahoi_done",
        workers=4,
    )
    # Upload 71 MB pahoi_hp_ckpt.tar.zst via 4 chunks
    colab_xfer.cmd_upload_tar(
        "gp2",
        "/tmp/pahoi_hp_ckpt.tar.zst",
        "/content/IMUHOI_gppaper",
        "/content/IMUHOI_gppaper/.pahoi_hp_ckpt_done",
        workers=4,
    )
    all_jobs = json.loads((QDIR / "jobs_all.json").read_text())
    pahoi_jobs = [j for j in all_jobs if j["id"] in PAHOI_IMUHOI_IDS]
    jobs_c2 = json.loads((QDIR / "jobs_c2.json").read_text())
    c2_ids = {j["id"] for j in jobs_c2}
    for j in pahoi_jobs:
        if j["id"] not in c2_ids:
            jobs_c2.append(j)
    assert len(jobs_c2) == 14, f"Expected 14 jobs in c2, got {len(jobs_c2)}"
    c2_bytes = (json.dumps(jobs_c2, indent=1) + "\n").encode("utf-8")
    colab_xfer._put_bytes("gp2", f"{RQ}/jobs_c2.json", c2_bytes)
    tmp = QDIR / "jobs_c2.json.tmp"
    tmp.write_text(c2_bytes.decode("utf-8"))
    os.replace(tmp, QDIR / "jobs_c2.json")
    print("[gp2] Done! pahoi_hp/best.pt unpacked and jobs_c2.json updated to 14 jobs!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
