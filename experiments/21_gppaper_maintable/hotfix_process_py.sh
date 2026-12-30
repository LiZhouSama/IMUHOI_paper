#!/usr/bin/env bash
set -euo pipefail
WS="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
CAMP="outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
XFER="$WS/experiments/21_gppaper_maintable/colab_xfer.py"
OUT="/tmp/gppaper_bundles"
source "$WS/scripts/colab/colab_env.sh"

# 1. Clean false failed/attempt1 markers from gp1's missing process/imu_noise.py import
rm -f "$WS/$CAMP/queue/state"/imhd_*.failed "$WS/$CAMP/queue/state"/imhd_*.attempt1
rm -f "$WS/$CAMP/queue/state"/pahoi_*.failed "$WS/$CAMP/queue/state"/pahoi_*.attempt1

# 2. Build tiny patch archive with process/*.py + refreshed jobs_c1/c2/c3.json
tar -C "$WS" -cf - process/*.py "$CAMP/queue/jobs_c1.json" "$CAMP/queue/jobs_c2.json" "$CAMP/queue/jobs_c3.json" \
    | zstd -T0 -3 > "$OUT/patch_process_py.tar.zst"

# 3. Rebuild base.tar.zst for any future VM (gp3)
rm -f "$OUT/base.tar.zst"
bash "$WS/experiments/21_gppaper_maintable/build_bundles.sh"

# 4. Patch gp1 immediately, clear remote failed markers, and restart c3 runner
"$XFER" upload-tar gp1 "$OUT/patch_process_py.tar.zst" "/content/IMUHOI_gppaper" "/content/IMUHOI_gppaper/.patch_process_py_v1" --workers 2
colab exec --timeout 90 -s gp1 << 'PYEOF'
import glob, os, subprocess, time
os.chdir("/content/IMUHOI_gppaper")
camp = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
for pat in (f"{camp}/queue/state/*.failed", f"{camp}/queue/state/*.attempt1"):
    for p in glob.glob(pat):
        os.remove(p)
# Smoke-check import of both patched dataset modules!
env = dict(os.environ, PYTHONPATH="/content/IMUHOI_gppaper/experiments/21_gppaper_maintable/pyhook:/content/IMUHOI_gppaper:/content/pydeps", IMUHOI_NOISE_MODEL="gp_paper")
subprocess.run(["python3", "-c", "import dataset.dataset_IMUHOI as m, Comparisons.common.dataset as c; assert m._gppaper_patched and c._gppaper_patched; print('IMPORT_SMOKE_OK')"], env=env, check=True)
subprocess.run(["pkill", "-f", "campaign_runner.py --lane c3"], check=False)
time.sleep(1)
cmd = f"nohup setsid python3 -u experiments/21_gppaper_maintable/campaign_runner.py --lane c3 --ws /content/IMUHOI_gppaper --py python3 >> {camp}/queue/runner_c3_boot.log 2>&1 < /dev/null &"
subprocess.run(["bash", "-lc", cmd], check=True)
time.sleep(4)
print(open(f"{camp}/queue/runner_c3.log").read()[-500:])
PYEOF

# 5. Also patch gp2 right now so OMOMO has process/*.py ready before its unpack finishes!
"$XFER" upload-tar gp2 "$OUT/patch_process_py.tar.zst" "/content/IMUHOI_gppaper" "/content/IMUHOI_gppaper/.patch_process_py_v1" --workers 2 || true
echo "HOTFIX_DONE"
