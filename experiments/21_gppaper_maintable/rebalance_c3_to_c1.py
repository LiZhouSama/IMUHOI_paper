#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Hot-rebalance 6 unstarted IMHD+PAHOI baselines from gp1 (L4, c3) to gp3 (A100, c1),
and bump slots_c3=4 on gp1 + slots_c1=6 on gp3 without interrupting any running job.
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
QDIR = WS / CAMP_REL / "queue"
REMOTE_QDIR = f"/content/IMUHOI_gppaper/{CAMP_REL}/queue"

MOVE_IDS = [
    "imhd_baseline_tip",
    "pahoi_baseline_tip",
    "imhd_baseline_transpose",
    "pahoi_baseline_transpose",
    "imhd_baseline_dip18",
    "pahoi_baseline_dip18",
]


def write_local_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> int:
    jobs_c3 = json.loads((QDIR / "jobs_c3.json").read_text())
    jobs_c1 = json.loads((QDIR / "jobs_c1.json").read_text())

    move_map = {j["id"]: j for j in jobs_c3 if j["id"] in MOVE_IDS}
    assert len(move_map) == 6, f"Expected 6 jobs to move, found {list(move_map)}"

    done_local = {p.stem for p in (QDIR / "state").glob("*.done")}
    assert not (done_local & set(MOVE_IDS)), f"Already done: {done_local & set(MOVE_IDS)}"

    # 1. Shrink c3 queue to 16 jobs and bump slots_c3 -> 4 on gp1 immediately
    new_c3 = [j for j in jobs_c3 if j["id"] not in move_map]
    assert len(new_c3) == 16, f"Expected 16 remaining jobs in c3, got {len(new_c3)}"
    c3_bytes = (json.dumps(new_c3, indent=1) + "\n").encode("utf-8")

    print("[1/3] Updating gp1 (c3): shrinking jobs_c3.json (22 -> 16) and setting slots_c3=4 ...", flush=True)
    colab_xfer._put_bytes("gp1", f"{REMOTE_QDIR}/jobs_c3.json", c3_bytes)
    colab_xfer._put_bytes("gp1", f"{REMOTE_QDIR}/slots_c3", b"4\n")
    write_local_atomic(QDIR / "jobs_c3.json", c3_bytes.decode("utf-8"))
    write_local_atomic(QDIR / "slots_c3", "4\n")
    print("[1/3] gp1 (c3) updated!", flush=True)

    # 2. Upload & unpack bundle_imhd_pahoi.tar.zst (1.6 GB) onto gp3 (A100) BEFORE exposing jobs in jobs_c1.json
    bundle = "/tmp/gppaper_bundles/bundle_imhd_pahoi.tar.zst"
    assert os.path.isfile(bundle), f"Missing {bundle}"
    print("[2/3] Streaming & unpacking bundle_imhd_pahoi.tar.zst (1.6 GB) onto gp3 (A100)...", flush=True)
    colab_xfer.cmd_upload_tar(
        "gp3",
        bundle,
        "/content/IMUHOI_gppaper",
        "/content/IMUHOI_gppaper/.bundle_imhd_pahoi_done",
        workers=4,
    )

    # 3. Build new jobs_c1.json with imhd_baseline_tip & pahoi_baseline_tip prioritized right after hodome_eval_full
    existing_c1_ids = {j["id"] for j in jobs_c1}
    new_c1 = []
    inserted_tips = False
    for j in jobs_c1:
        new_c1.append(j)
        if j["id"] == "hodome_eval_full" and not inserted_tips:
            for tid in ("imhd_baseline_tip", "pahoi_baseline_tip"):
                if tid not in existing_c1_ids:
                    new_c1.append(move_map[tid])
            inserted_tips = True
    for oid in ("imhd_baseline_transpose", "pahoi_baseline_transpose", "imhd_baseline_dip18", "pahoi_baseline_dip18"):
        if oid not in existing_c1_ids:
            new_c1.append(move_map[oid])

    assert len(new_c1) == 17, f"Expected 17 jobs in c1, got {len(new_c1)}"
    c1_bytes = (json.dumps(new_c1, indent=1) + "\n").encode("utf-8")

    print("[3/3] Updating gp3 (c1): pushing jobs_c1.json (11 -> 17) and setting slots_c1=6 ...", flush=True)
    colab_xfer._put_bytes("gp3", f"{REMOTE_QDIR}/jobs_c1.json", c1_bytes)
    colab_xfer._put_bytes("gp3", f"{REMOTE_QDIR}/slots_c1", b"6\n")
    write_local_atomic(QDIR / "jobs_c1.json", c1_bytes.decode("utf-8"))
    write_local_atomic(QDIR / "slots_c1", "6\n")
    print("[3/3] Rebalance complete! gp3 (A100) now has 17 jobs at slots=6, gp1 (L4) has 16 jobs at slots=4.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
