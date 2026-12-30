#!/usr/bin/env python3
"""Keepalive, incremental state/eval/checkpoint sync, and auto-shutdown daemon
using native `colab exec` + `colab download` (no /colab/ssh required).
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
CAMP = WS / CAMP_REL
QDIR = CAMP / "queue"
REMOTE_WS = "/content/IMUHOI_gppaper"


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now()}] [sync] {msg}"
    with open(QDIR / "keepalive_sync.log", "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def colab_env() -> dict[str, str]:
    cmd = f"source {WS}/scripts/colab/colab_env.sh && env -0"
    out = subprocess.check_output(["bash", "-c", cmd])
    env = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    return env


def active_colab_sessions(env: dict[str, str]) -> set[str]:
    for attempt in range(4):
        res = subprocess.run(["colab", "sessions"], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            names = set()
            for line in res.stdout.splitlines():
                parts = line.split()
                if parts and parts[0].startswith("[gp") and parts[0].endswith("]"):
                    names.add(parts[0][1:-1])
                elif parts and parts[0].startswith("gp"):
                    names.add(parts[0])
            return names
        time.sleep(4 * (attempt + 1))
    return set()


def local_exists(pattern: str) -> bool:
    pat = pattern if os.path.isabs(pattern) else str(WS / pattern)
    return bool(glob.glob(pat))


def job_locally_verified(j: dict) -> bool:
    jid = j["id"]
    if not (QDIR / "state" / f"{jid}.done").is_file():
        return False
    json_targets = [s for s in j.get("success", []) if s.endswith(".json")]
    return all(local_exists(s) for s in json_targets)


def lane_all_synced_done(lane: str) -> tuple[bool, int, int]:
    jobs_file = QDIR / f"jobs_{lane}.json"
    if not jobs_file.is_file():
        return False, 0, 0
    jobs = json.loads(jobs_file.read_text())
    done_cnt = sum(1 for j in jobs if job_locally_verified(j))
    return (done_cnt == len(jobs) and len(jobs) > 0), done_cnt, len(jobs)


def sync_one_vm(vm: str, lane: str, env: dict[str, str]) -> dict:
    info: dict = {"vm": vm, "lane": lane, "ts": now()}

    remote_script = f"""
import base64, glob, json, os, re, subprocess
gpu = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
    text=True
).strip()
if not os.path.isfile('{REMOTE_WS}/.deploy_done'):
    print('SYNC_META_JSON:' + json.dumps({{
        'gpu': gpu,
        'deploying': True,
        'runner_alive': True,
        'remote_done_count': 0,
        'active_progress': {{}},
        'b64': '',
    }}))
else:
    os.chdir('{REMOTE_WS}')
    camp = '{CAMP_REL}'
    lane = '{lane}'
    pg = subprocess.run(['pgrep', '-af', f'campaign_runner.py --lane {{lane}}'], capture_output=True, text=True)
    runner_alive = (pg.returncode == 0 and bool(pg.stdout.strip()))
    done_files = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{{camp}}/queue/state/*.done'))
    done_set = set(done_files)

    active_progress = {{}}
    for hp in sorted(glob.glob(f'{{camp}}/comparisons/*/*/history.jsonl')):
        parts = hp.split('/')
        ds, m = parts[-3], parts[-2]
        jid = f'{{ds}}_baseline_{{m}}'
        if jid in done_set:
            continue
        try:
            with open(hp, 'rb') as fh:
                fh.seek(max(0, os.path.getsize(hp) - 4096))
                tail = fh.read().decode('utf-8', errors='ignore').splitlines()
            lines = [ln for ln in tail if ln.strip().startswith('{{')]
            ep = json.loads(lines[-1]).get('epoch', 0) if lines else 0
            ev = os.path.exists(f'{{camp}}/comparisons/{{ds}}/{{m}}/train.done')
            active_progress[jid] = f'ep={{ep}}' + (' (evaluating)' if ev else '')
        except Exception:
            pass
    for lp in sorted(glob.glob(f'{{camp}}/queue/logs/*.log')):
        jid = os.path.basename(lp)[:-4]
        if jid in done_set or jid in active_progress:
            continue
        try:
            sz = os.path.getsize(lp)
            if sz == 0:
                continue
            with open(lp, 'rb') as fh:
                fh.seek(max(0, sz - 8192))
                txt = fh.read().decode('utf-8', errors='ignore')
            eps = re.findall(r'Epoch\\s+(\\d+)/(\\d+)', txt)
            if eps:
                active_progress[jid] = f'{{eps[-1][0]}}/{{eps[-1][1]}}'
        except Exception:
            pass

    paths = []
    for rel in (f'{{camp}}/queue/state', f'{{camp}}/evals', f'{{camp}}/queue/runner_{{lane}}.log'):
        if os.path.exists(rel):
            paths.append(rel)
    for pat in (f'{{camp}}/comparisons/*/*/*.json', f'{{camp}}/comparisons/*/*/train.done'):
        paths.extend(glob.glob(pat))
    b64 = ''
    if paths:
        with open('/content/sync_list.txt', 'w') as fh:
            fh.write('\\n'.join(paths) + '\\n')
        raw = subprocess.check_output('tar --exclude=\"*.tmp\" -cf - -T /content/sync_list.txt | zstd -T0 -3', shell=True)
        b64 = base64.b64encode(raw).decode('ascii')

    print('SYNC_META_JSON:' + json.dumps({{
        'gpu': gpu,
        'deploying': False,
        'runner_alive': runner_alive,
        'remote_done_count': len(done_files),
        'active_progress': active_progress,
        'b64': b64,
    }}))
"""
    meta = None
    last_err = ""
    for attempt in range(1, 4):
        try:
            hb = subprocess.run(
                ["colab", "exec", "--timeout", "90", "-s", vm],
                input=remote_script,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            info["exec_rc"] = hb.returncode
            for line in hb.stdout.splitlines():
                if line.startswith("SYNC_META_JSON:"):
                    meta = json.loads(line[len("SYNC_META_JSON:"):])
            if meta is not None:
                break
            last_err = (hb.stdout + "\n" + hb.stderr)[-250:]
        except subprocess.TimeoutExpired:
            last_err = "colab exec timeout"
        subprocess.run(["colab", "status", "-s", vm], stdin=subprocess.DEVNULL, env=env, capture_output=True, timeout=30, check=False)
        time.sleep(4 * attempt)
    if meta is None:
        info["error"] = last_err
        return info

    b64_payload = meta.pop("b64", "")
    info.update(meta)

    if b64_payload:
        import base64 as _b64
        with tempfile.TemporaryDirectory() as tmpd:
            local_tar = os.path.join(tmpd, f"sync_{lane}.tar.zst")
            with open(local_tar, "wb") as fh:
                fh.write(_b64.b64decode(b64_payload))
            subprocess.run(
                ["bash", "-c", f"zstd -dc '{local_tar}' | tar -C '{WS}' -xf -"],
                check=False,
            )

    all_done, done_cnt, total_cnt = lane_all_synced_done(lane)
    info["done_cnt"] = done_cnt
    info["total_cnt"] = total_cnt

    if all_done:
        # Pull final selected/best/final checkpoints before stopping VM!
        log(f"Lane {lane} ({vm}) completed all {total_cnt}/{total_cnt} jobs! Pulling final checkpoints before stopping...")
        pack_ckpt_py = f"""
import glob, os, subprocess
os.chdir('{REMOTE_WS}')
camp = '{CAMP_REL}'
ckpts = []
for pat in (
    f'{{camp}}/train/*/*/*/best*.pt',
    f'{{camp}}/train/*/*/*/final*.pt',
    f'{{camp}}/train/*/*/*/config.yaml',
    f'{{camp}}/comparisons/*/*/selected.pt',
):
    ckpts.extend(glob.glob(pat))
if ckpts:
    with open('/content/ckpt_list.txt', 'w') as fh:
        fh.write('\\n'.join(ckpts) + '\\n')
    subprocess.run('tar -cf - -T /content/ckpt_list.txt | zstd -T0 -3 > /content/final_ckpts.tar.zst', shell=True, check=True)
    print('CKPTS_PACKED', len(ckpts))
else:
    print('NO_CKPTS')
"""
        r_ck = subprocess.run(["colab", "exec", "-s", vm], input=pack_ckpt_py, env=env, capture_output=True, text=True, timeout=240, check=False)
        if "CKPTS_PACKED" in r_ck.stdout:
            with tempfile.TemporaryDirectory() as tmpd:
                local_ck = os.path.join(tmpd, "final_ckpts.tar.zst")
                dl2 = subprocess.run(
                    [str(WS / "experiments/21_gppaper_maintable/colab_xfer.py"),
                     "download", vm, "/content/final_ckpts.tar.zst", local_ck, "--workers", "4"],
                    stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, timeout=900, check=False,
                )
                if dl2.returncode == 0 and os.path.isfile(local_ck):
                    subprocess.run(["bash", "-c", f"zstd -dc '{local_ck}' | tar -C '{WS}' -xf -"], check=False)
        subprocess.run(["colab", "stop", "-s", vm], stdin=subprocess.DEVNULL, env=env, capture_output=True, text=True, check=False)
        info["stopped_completed"] = True
    elif not meta.get("runner_alive"):
        log(f"Runner not alive on {vm} ({lane}) with {done_cnt}/{total_cnt} done; restarting runner...")
        restart_py = f"""
import os, subprocess
os.chdir('{REMOTE_WS}')
if os.path.isdir('experiments/21_gppaper_maintable'):
    cmd = ('nohup setsid python3 -u experiments/21_gppaper_maintable/campaign_runner.py '
           '--lane {lane} --ws {REMOTE_WS} --py python3 >> {CAMP_REL}/queue/runner_{lane}_boot.log 2>&1 < /dev/null &')
    subprocess.run(['bash', '-lc', cmd], check=True)
    print('RESTARTED_OK')
"""
        subprocess.run(["colab", "exec", "-s", vm], input=restart_py, env=env, capture_output=True, text=True, check=False)
        info["restarted_runner"] = True

    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval_s", type=int, default=420)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    QDIR.mkdir(parents=True, exist_ok=True)
    vm_map_path = QDIR / "vm_map.json"

    log(f"keepalive_and_sync (colab-native) started pid={os.getpid()} interval={args.interval_s}s")
    while True:
        if (QDIR / "STOP_SYNC").exists():
            log("STOP_SYNC found; exiting")
            break
        env = colab_env()
        vm_map: dict[str, str] = json.loads(vm_map_path.read_text()) if vm_map_path.is_file() else {}
        live_sessions = active_colab_sessions(env)

        snapshot = {"updated_at": now(), "live_colab_sessions": sorted(live_sessions), "lanes": {}}
        all_done_local, d_loc, t_loc = lane_all_synced_done("local")
        snapshot["lanes"]["local"] = {"done": d_loc, "total": t_loc, "all_done": all_done_local}

        for vm, lane in list(vm_map.items()):
            all_done, d_cnt, t_cnt = lane_all_synced_done(lane)
            if all_done and vm not in live_sessions:
                snapshot["lanes"][lane] = {"vm": vm, "done": d_cnt, "total": t_cnt, "all_done": True, "stopped": True}
                continue
            if vm not in live_sessions:
                log(f"WARNING: {vm} (lane {lane}, {d_cnt}/{t_cnt} done) missing from colab sessions!")
                snapshot["lanes"][lane] = {"vm": vm, "done": d_cnt, "total": t_cnt, "evicted": True}
                continue
            try:
                res = sync_one_vm(vm, lane, env)
                snapshot["lanes"][lane] = res
                log(f"{vm}/{lane}: {res.get('done_cnt')}/{res.get('total_cnt')} done | gpu={res.get('gpu')} | active={res.get('active_progress')}")
            except Exception as exc:
                log(f"ERROR syncing {vm}/{lane}: {exc}")
                snapshot["lanes"][lane] = {"vm": vm, "error": str(exc)}
            time.sleep(2)

        all_jobs = json.loads((QDIR / "jobs_all.json").read_text())
        total_unique_done = sum(1 for j in all_jobs if job_locally_verified(j))
        snapshot["campaign_done"] = total_unique_done
        snapshot["campaign_total"] = len(all_jobs)
        (QDIR / "live_status.json").write_text(json.dumps(snapshot, indent=1) + "\n")
        log(f"Campaign overall progress: {total_unique_done}/{len(all_jobs)} unique jobs verified locally")

        if args.once:
            break
        if total_unique_done == len(all_jobs) and not live_sessions:
            log("All 55 campaign jobs verified locally and 0 active Colab sessions remain. Exiting sync daemon.")
            break
        time.sleep(args.interval_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
