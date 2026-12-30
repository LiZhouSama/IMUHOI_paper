#!/usr/bin/env bash
# Deploy code + SMPL models + dataset bundle(s) to one Colab VM using parallel
# 18-MiB chunked REST transfers (`colab_xfer.py`) + `colab exec`.
#
# Usage: bash deploy_vm.sh <vm_name> <lane> <slots> <primary_bundle> [<extra_bundle>]
set -euo pipefail

VM="$1"
LANE="$2"
SLOTS="$3"
PRIMARY_BUNDLE="$4"
EXTRA_BUNDLE="${5:-}"

WS="/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"
XFER="$WS/experiments/21_gppaper_maintable/colab_xfer.py"
BDIR="/tmp/gppaper_bundles"
CAMP="outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
source "$WS/scripts/colab/colab_env.sh"

colab_py() {
    local code="$1"
    local attempt
    for attempt in 1 2 3 4; do
        if out=$(printf '%s\n' "$code" | timeout 120 colab exec --timeout 90 -s "$VM" 2>&1); then
            echo "$out"
            return 0
        fi
        echo "[$VM] colab exec retry $attempt after 6s: $(echo "$out" | tail -n 2 | tr '\n' ' ')" >&2
        sleep 6
    done
    return 1
}

echo "=== Deploying $VM (lane=$LANE, slots=$SLOTS) via parallel chunked REST ==="

# 0. Ensure zstd is installed on VM
colab_py "
import shutil, subprocess
if not shutil.which('zstd'):
    subprocess.run('apt-get update -qq && apt-get install -y -qq zstd', shell=True, check=True)
print('ZSTD_READY')
"

# 1. Upload & unpack pydeps, base code/models, and primary dataset bundle
"$XFER" upload-tar "$VM" "$BDIR/pydeps.tar.zst" "/content/pydeps" "/content/pydeps/.unpacked_ok" --workers 4
"$XFER" upload-tar "$VM" "$BDIR/base.tar.zst" "/content/IMUHOI_gppaper" "/content/IMUHOI_gppaper/.base_unpacked_ok" --workers 4
PRIMARY_NAME="$(basename "$PRIMARY_BUNDLE" .tar.zst)"
"$XFER" upload-tar "$VM" "$PRIMARY_BUNDLE" "/content/IMUHOI_gppaper" "/content/IMUHOI_gppaper/.${PRIMARY_NAME}_unpacked_ok" --workers 4

# 2. Configure slots and start campaign_runner.py immediately so GPU starts training now!
colab_py "
import os, subprocess, time
os.chdir('/content/IMUHOI_gppaper')
camp = '$CAMP'
lane = '$LANE'
slots = '$SLOTS'
os.makedirs(f'{camp}/queue/state', exist_ok=True)
os.makedirs(f'{camp}/queue/logs', exist_ok=True)
open(f'{camp}/queue/slots_{lane}', 'w').write(str(slots) + '\n')
stop_p = f'{camp}/queue/STOP_{lane}'
if os.path.exists(stop_p):
    os.remove(stop_p)
chk = subprocess.run(['pgrep', '-f', f'campaign_runner.py --lane {lane}'], capture_output=True, text=True)
if chk.returncode == 0 and chk.stdout.strip():
    print('RUNNER_ALREADY_ALIVE', chk.stdout.strip())
else:
    cmd = (f'nohup setsid python3 -u experiments/21_gppaper_maintable/campaign_runner.py '
           f'--lane {lane} --ws /content/IMUHOI_gppaper --py python3 '
           f'>> {camp}/queue/runner_{lane}_boot.log 2>&1 < /dev/null &')
    subprocess.run(['bash', '-lc', cmd], check=True)
    time.sleep(3)
    chk2 = subprocess.run(['pgrep', '-af', f'campaign_runner.py --lane {lane}'], capture_output=True, text=True)
    print('RUNNER_STARTED', chk2.stdout.strip())
open('/content/IMUHOI_gppaper/.deploy_done', 'w').close()
log_p = f'{camp}/queue/runner_{lane}.log'
if os.path.isfile(log_p):
    print(open(log_p).read()[-600:])
"

echo "=== $VM ($LANE) deployment complete ==="
