#!/usr/bin/env python3
"""Check gp2 OMOMO unpack completion and ensure c2 campaign_runner is running."""
from __future__ import annotations

import subprocess
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
XFER = WS / "experiments/21_gppaper_maintable/colab_xfer.py"


def colab_env() -> dict[str, str]:
    out = subprocess.check_output(["bash", "-c", f"source {WS}/scripts/colab/colab_env.sh && env -0"])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    return env


def main() -> None:
    env = colab_env()
    # Ensure patch_process_py is unpacked on gp2
    subprocess.run(
        [str(XFER), "upload-tar", "gp2", "/tmp/gppaper_bundles/patch_process_py.tar.zst",
         "/content/IMUHOI_gppaper", "/content/IMUHOI_gppaper/.patch_process_py_v1", "--workers", "2"],
        env=env,
        check=True,
    )
    code = """
import glob, os, shutil, subprocess, time
os.chdir('/content/IMUHOI_gppaper')
tr = len(glob.glob('process/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt'))
te = len(glob.glob('process/IMUHOI++cano/processed_split_data_OMOMO_full/test/*.pt'))
sbp = len(glob.glob('Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt'))
print(f'OMOMO counts: train={tr}, test={te}, sbp={sbp}')
if tr < 4705 or te < 1173 or sbp < 4705:
    cdir = '/content/_xfer_bundle_omomo_tar_zst'
    if os.path.isdir(cdir):
        print('Unpacking remaining OMOMO chunks...', flush=True)
        p = subprocess.Popen(['bash', '-lc', f'cat {cdir}/part_* | zstd -dc | tar -C /content/IMUHOI_gppaper -xf -'])
        while p.poll() is None:
            time.sleep(5)
            print('omomo_tick', flush=True)
        assert p.returncode == 0, p.returncode
        shutil.rmtree(cdir, ignore_errors=True)
        tr = len(glob.glob('process/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt'))
        te = len(glob.glob('process/IMUHOI++cano/processed_split_data_OMOMO_full/test/*.pt'))
        sbp = len(glob.glob('Comparisons/tip/sbp_cache/IMUHOI++cano/processed_split_data_OMOMO_full/train/*.pt'))
        print(f'After unpack: train={tr}, test={te}, sbp={sbp}')
assert tr == 4705 and te == 1173 and sbp == 4705, (tr, te, sbp)
open('/content/IMUHOI_gppaper/.bundle_omomo_unpacked_ok', 'w').close()
open('/content/IMUHOI_gppaper/.deploy_done', 'w').close()

camp = 'outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204'
os.makedirs(f'{camp}/queue/state', exist_ok=True)
os.makedirs(f'{camp}/queue/logs', exist_ok=True)
open(f'{camp}/queue/slots_c2', 'w').write('2\\n')
env = dict(os.environ, PYTHONPATH='/content/IMUHOI_gppaper/experiments/21_gppaper_maintable/pyhook:/content/IMUHOI_gppaper:/content/pydeps', IMUHOI_NOISE_MODEL='gp_paper')
subprocess.run(['python3', '-c', 'import dataset.dataset_IMUHOI as m, Comparisons.common.dataset as c; assert m._gppaper_patched and c._gppaper_patched; print("GP2_IMPORT_OK")'], env=env, check=True)
chk = subprocess.run(['pgrep', '-af', 'campaign_runner.py --lane c2'], capture_output=True, text=True)
if chk.returncode != 0 or not chk.stdout.strip():
    cmd = f'nohup setsid python3 -u experiments/21_gppaper_maintable/campaign_runner.py --lane c2 --ws /content/IMUHOI_gppaper --py python3 >> {camp}/queue/runner_c2_boot.log 2>&1 < /dev/null &'
    subprocess.run(['bash', '-lc', cmd], check=True)
    time.sleep(3)
print(open(f'{camp}/queue/runner_c2.log').read()[-500:])
"""
    for attempt in range(1, 5):
        r = subprocess.run(["colab", "exec", "--timeout", "45", "-s", "gp2"], input=code, env=env, capture_output=True, text=True, timeout=180, check=False)
        if r.returncode == 0:
            print(r.stdout)
            return
        print(f"attempt {attempt} rc={r.returncode}: {r.stderr[-200:]}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
