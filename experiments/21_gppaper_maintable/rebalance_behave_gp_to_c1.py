#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""1. Trim jobs_local.json to strictly BEHAVE jobs (minus behave_baseline_globalpose) so local
      RTX 4080S finishes BEHAVE ~2h faster and never launches duplicate copies of in-flight Colab jobs.
   2. Verify >= 25 GB free disk on gp3 (A100), stream & unpack bundle_behave_baselines.tar.zst,
      and insert behave_baseline_globalpose into jobs_c1.json on gp3 (A100).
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


def write_local_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> int:
    # Check free disk on gp3 first!
    disk_out = colab_xfer._exec_py(
        "gp3",
        "import json, shutil; u=shutil.disk_usage('/content'); print('DISK:' + json.dumps({'free_gb': round(u.free/1e9, 2), 'total_gb': round(u.total/1e9, 2)}))",
        timeout=45,
    )
    disk = None
    for line in disk_out.splitlines():
        if line.startswith("DISK:"):
            disk = json.loads(line[len("DISK:"):])
    assert disk is not None, disk_out
    print(f"[gp3] Disk usage: {disk}", flush=True)
    if disk["free_gb"] < 25.0:
        raise RuntimeError(f"Insufficient disk on gp3 ({disk['free_gb']} GB < 25 GB); aborting BEHAVE bundle upload")

    jobs_local = json.loads((QDIR / "jobs_local.json").read_text())
    behave_gp = next(j for j in jobs_local if j["id"] == "behave_baseline_globalpose")

    # Verify behave_baseline_globalpose has not started locally
    assert not (QDIR / "state" / "behave_baseline_globalpose.done").exists()
    assert not (WS / CAMP_REL / "comparisons/behave/globalpose/history.jsonl").exists()

    # 1. Trim jobs_local.json to strictly the 10 remaining BEHAVE jobs (excluding behave_baseline_globalpose
    #    and excluding blind fallback duplicates of jobs already running on Colab!)
    new_local = [
        j for j in jobs_local
        if j["dataset"] == "behave" and j["id"] != "behave_baseline_globalpose"
    ]
    assert len(new_local) == 10, f"Expected 10 BEHAVE jobs on local, got {len(new_local)}"
    write_local_atomic(QDIR / "jobs_local.json", json.dumps(new_local, indent=1) + "\n")
    print("[1/3] Updated local jobs_local.json -> 10 BEHAVE jobs (behave_baseline_transpose -> behave_baseline_tip)!", flush=True)

    # 2. Stream & unpack bundle_behave_baselines.tar.zst (5.2 GB) onto gp3 (A100)
    bundle = "/tmp/gppaper_bundles/bundle_behave_baselines.tar.zst"
    assert os.path.isfile(bundle), f"Missing {bundle}"
    print("[2/3] Streaming & unpacking bundle_behave_baselines.tar.zst (5.2 GB) onto gp3 (A100)...", flush=True)
    colab_xfer.cmd_upload_tar(
        "gp3",
        bundle,
        "/content/IMUHOI_gppaper",
        "/content/IMUHOI_gppaper/.bundle_behave_baselines_done",
        workers=4,
    )

    # 3. Insert behave_baseline_globalpose right after pahoi_baseline_tip in jobs_c1.json (priority on A100!)
    jobs_c1 = json.loads((QDIR / "jobs_c1.json").read_text())
    existing_ids = {j["id"] for j in jobs_c1}
    if "behave_baseline_globalpose" not in existing_ids:
        new_c1 = []
        inserted = False
        for j in jobs_c1:
            new_c1.append(j)
            if j["id"] == "pahoi_baseline_tip" and not inserted:
                new_c1.append(behave_gp)
                inserted = True
        if not inserted:
            new_c1.append(behave_gp)
    else:
        new_c1 = jobs_c1

    assert len(new_c1) == 18, f"Expected 18 jobs in c1, got {len(new_c1)}"
    c1_bytes = (json.dumps(new_c1, indent=1) + "\n").encode("utf-8")
    print("[3/3] Pushing updated jobs_c1.json (17 -> 18, adding behave_baseline_globalpose) to gp3 (A100)...", flush=True)
    colab_xfer._put_bytes("gp3", f"{REMOTE_QDIR}/jobs_c1.json", c1_bytes)
    write_local_atomic(QDIR / "jobs_c1.json", c1_bytes.decode("utf-8"))
    print("[3/3] Done! behave_baseline_globalpose queued on gp3 (A100)!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
