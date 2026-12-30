#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Master Autonomous Orchestrator for Campaign 22 (Phase 1 + Phase 2).

Handles:
1. Fast multi-pool GPU acquisition (`COLAB_CLI_ASSIGN_RETRIES=0`, strict G4 > H100 > A100,
   refusing L4 unless 0 VMs active after 5 continuous hours of 503).
2. Zero-wait background VM deployment: streams code + C21 prereqs + IMHD/PAHOI first,
   runs Mamba-2 Triton GPU smoke test, starts `campaign_runner22.py` immediately, then
   streams HODome, BEHAVE, and OMOMO while the GPU is already training.
3. Dynamic rolling job leases + automatic work-stealing across `gp1`, `gp2`, `gp3`
   with seamless Phase 1 -> Phase 2 transition (never stops a VM between Phase 1 & 2).
4. Kernel keepalive heartbeats + incremental download of finished `.done`, `eval*.json`,
   `records*.json`, `frames.npz`, `probs/`, and trained checkpoints (`best*.pt`, `final*.pt`)
   to local WSL disk so zero progress is ever lost on preemption.
5. Safe auto-shutdown ONLY after 100% of all 73 jobs and their checkpoints are verified locally.
"""
from __future__ import annotations

import base64
import datetime
import glob
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(WS / "experiments/21_gppaper_maintable"))
import colab_xfer  # noqa: E402

CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204"
CAMP = WS / CAMP_REL
QDIR = CAMP / "queue"
STATE_DIR = QDIR / "state"
BDIR = Path("/tmp/c22_bundles")
REMOTE_WS = "/content/IMUHOI_c22"
XFER_BIN = str(WS / "experiments/21_gppaper_maintable/colab_xfer.py")

SESSION_NAMES = ("gp1", "gp2", "gp3")
LOCK = threading.Lock()


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    QDIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] [orch] {msg}"
    with open(QDIR / "orchestrator.log", "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def colab_env() -> dict[str, str]:
    cmd = f"source {WS}/scripts/colab/colab_env.sh && env -0"
    out = subprocess.check_output(["bash", "-c", cmd])
    env: dict[str, str] = {}
    for item in out.split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_RETRY_BACKOFF"] = "2"
    return env


def list_live_sessions(env: dict[str, str]) -> dict[str, str] | None:
    for attempt in range(3):
        try:
            res = subprocess.run(
                ["colab", "sessions"],
                stdin=subprocess.DEVNULL,
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
        except subprocess.TimeoutExpired:
            time.sleep(3 * (attempt + 1))
            continue
        if res.returncode == 0:
            found: dict[str, str] = {}
            for line in res.stdout.splitlines():
                parts = line.split()
                if not parts:
                    continue
                first = parts[0].strip("[]")
                if first.startswith("gp"):
                    gtype = "UNKNOWN"
                    for g in ("G4", "H100", "A100", "L4", "T4"):
                        if g in parts:
                            gtype = g
                            break
                    found[first] = gtype
            return found
        time.sleep(3 * (attempt + 1))
    return None


def slots_for_pool(pool: str, hw: str = "") -> int:
    if pool == "G4" or "6000" in hw:
        return 10
    if pool == "H100" or "H100" in hw:
        return 5
    if "80GB" in hw or "81920" in hw:
        return 4
    if pool == "A100" or "A100" in hw:
        return 3
    return 2


def colab_exec_retry(vm: str, code: str, env: dict[str, str], timeout_s: int = 90) -> tuple[int, str, str]:
    for att in range(1, 4):
        try:
            res = subprocess.run(
                ["colab", "exec", "--timeout", str(timeout_s), "-s", vm],
                input=code,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s + 30,
                check=False,
            )
            if res.returncode == 0:
                return 0, res.stdout, res.stderr
            err = (res.stdout + "\n" + res.stderr)[-240:]
        except subprocess.TimeoutExpired:
            err = "timeout"
        subprocess.run(["colab", "status", "-s", vm], stdin=subprocess.DEVNULL, env=env, capture_output=True, timeout=30, check=False)
        time.sleep(4 * att)
    return 1, "", err


def local_glob_ok(pattern: str) -> bool:
    pat = pattern if os.path.isabs(pattern) else str(WS / pattern)
    hits = glob.glob(pat)
    return any(os.path.isfile(h) and os.path.getsize(h) > 0 for h in hits)


def job_fully_synced_locally(job: dict) -> bool:
    jid = job["id"]
    if not (STATE_DIR / f"{jid}.done").is_file():
        return False
    for g in job.get("sync_globs") or []:
        if not local_glob_ok(g):
            return False
    return True


class OrchestratorState:
    def __init__(self) -> None:
        af_log = QDIR / "acquire_fleet.log"
        self.start_ts = af_log.stat().st_ctime if af_log.is_file() else time.time()
        self.master_jobs: list[dict] = json.loads((QDIR / "jobs_master.json").read_text())
        self.job_by_id: dict[str, dict] = {j["id"]: j for j in self.master_jobs}
        self.vms: dict[str, dict] = {}
        self.deploying: set[str] = set()
        self.zero_vm_since: float | None = None
        leases_file = QDIR / "leases.json"
        if leases_file.is_file():
            self.leases: dict[str, list[str]] = json.loads(leases_file.read_text())
        else:
            self.leases = {s: [] for s in SESSION_NAMES}
        self.remote_running: dict[str, set[str]] = {s: set() for s in SESSION_NAMES}
        self.remote_datasets: dict[str, set[str]] = {s: set() for s in SESSION_NAMES}
        self.synced_ckpt_jobs: set[str] = {
            j["id"] for j in self.master_jobs if job_fully_synced_locally(j)
        }

    def save_leases(self) -> None:
        atomic_write_json(QDIR / "leases.json", self.leases)

    def push_jobs_json(self, vm: str) -> None:
        done_ids = {p.stem for p in STATE_DIR.glob("*.done")}
        jids = [jid for jid in self.leases.get(vm, []) if jid not in done_ids]
        payload = [self.job_by_id[jid] for jid in jids if jid in self.job_by_id]
        raw = (json.dumps(payload, indent=1) + "\n").encode("utf-8")
        try:
            colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/queue/jobs_{vm}.json", raw)
            (QDIR / f"jobs_{vm}.json").write_bytes(raw)
        except Exception as exc:
            log(f"WARN push_jobs_json({vm}) failed: {exc}")


def upload_tar_checked(vm: str, archive: Path, dest_dir: str, marker: str, env: dict[str, str], workers: int = 3) -> None:
    assert archive.is_file(), f"Missing bundle archive: {archive}"
    cmd = [XFER_BIN, "upload-tar", vm, str(archive), dest_dir, marker, "--workers", str(workers)]
    for attempt in range(1, 25):
        try:
            r = subprocess.run(cmd, cwd=str(WS), env=env, timeout=480, check=False)
            if r.returncode == 0:
                return
            log(f"WARN upload-tar({vm}, {archive.name}) rc={r.returncode} (attempt {attempt}); retrying...")
        except subprocess.TimeoutExpired:
            log(f"WARN upload-tar({vm}, {archive.name}) hit 480s wall timeout (attempt {attempt}); resuming from saved chunks...")
        rc_hb, _, _ = colab_exec_retry(vm, "print('XFER_HB')", env, timeout_s=25)
        if rc_hb != 0:
            raise RuntimeError(f"VM {vm} unreachable during {archive.name} upload")
        time.sleep(3)
    raise RuntimeError(f"upload-tar exhausted retries for {vm} {archive.name}")


def ensure_prereq_ckpts_on_vm(vm: str, job: dict) -> None:
    """If a job depends on a locally synced checkpoint from another VM (e.g. u_*_hp/best.pt), push it."""
    c21_prefix = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204/"
    for req in job.get("requires") or []:
        if req.endswith(".done") or req.startswith("process/") or req.startswith(c21_prefix):
            continue
        hits = sorted(glob.glob(str(WS / req)))
        for h in hits:
            rel = str(Path(h).relative_to(WS))
            remote_p = f"{REMOTE_WS}/{rel}"
            # Check via REST head/get or upload if small/medium (<120MB)
            sz = os.path.getsize(h)
            if sz <= 15 * 1024 * 1024:
                colab_xfer._put_bytes(vm, remote_p, Path(h).read_bytes())
            else:
                # Stream via temporary single-file tar.zst
                with tempfile.TemporaryDirectory() as tmpd:
                    tpath = Path(tmpd) / "dep.tar.zst"
                    subprocess.run(
                        ["bash", "-c", f"tar -C '{WS}' -cf - '{rel}' | zstd -T0 -3 > '{tpath}'"],
                        check=True,
                    )
                    marker = f"{REMOTE_WS}/.dep_{Path(rel).parent.name}_{Path(rel).name}"
                    subprocess.run([XFER_BIN, "upload-tar", vm, str(tpath), REMOTE_WS, marker, "--workers", "3"], check=True)
    # Also ensure any prerequisite .done markers exist on target VM
    for req in job.get("requires") or []:
        if req.endswith(".done") and (WS / req).is_file():
            colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{req}", (WS / req).read_bytes())


def dispatch_jobs_locked(st: OrchestratorState) -> None:
    """Assign ready/eligible jobs to live deployed VMs and work-steal unstarted stragglers."""
    done_ids = {p.stem for p in STATE_DIR.glob("*.done")}
    failed_ids = {p.stem for p in STATE_DIR.glob("*.failed")}

    live_ready_vms = [
        vm for vm, info in st.vms.items()
        if info.get("core_deployed") and vm not in st.deploying
    ]
    if not live_ready_vms:
        return

    # Clean completed/failed from active lease consideration, keep history in file.
    # CRITICAL: include leases on ALL live VMs (including VMs currently in st.deploying)
    # so a faster-probing VM never double-dispatches jobs leased to another live VM!
    all_leased: set[str] = {
        jid for vm_k in st.vms for jid in st.leases.get(vm_k, [])
    }
    active_per_vm: dict[str, list[str]] = {}
    for vm in live_ready_vms:
        cur = [jid for jid in st.leases.get(vm, []) if jid not in done_ids and jid not in failed_ids]
        active_per_vm[vm] = cur

    # Also release any unstarted leases stuck on dead/missing VMs!
    rescued_any = False
    for vm in SESSION_NAMES:
        if vm not in st.vms and st.leases.get(vm):
            rescued = [jid for jid in st.leases[vm] if jid not in done_ids and jid not in failed_ids]
            if rescued:
                log(f"Releasing {len(rescued)} unfinished jobs from dead VM {vm}: {rescued[:5]}")
                rescued_any = True
            st.leases[vm] = [jid for jid in st.leases[vm] if jid in done_ids]
            all_leased = {jid for vm_k in st.vms for jid in st.leases.get(vm_k, [])}
    if rescued_any:
        st.save_leases()

    changed_vms: set[str] = set()

    def vm_has_dataset(vm: str, ds: str) -> bool:
        ds_set = st.remote_datasets.get(vm, set())
        if ds == "all5":
            return {"omomo", "imhd", "behave", "hodome", "pahoi"}.issubset(ds_set)
        return ds in ds_set

    def job_deps_satisfied_or_same_vm(job: dict, vm: str) -> bool:
        for r in job.get("requires") or []:
            if r.endswith(".done"):
                dep_id = Path(r).stem
                if dep_id in failed_ids:
                    return False
                # Either already done locally, or leased to THIS same VM!
                if dep_id not in done_ids and dep_id not in st.leases.get(vm, []):
                    return False
        return True

    has_fast_vm = any(st.vms[v]["slots"] >= 5 for v in st.vms)

    # Sort VMs by free capacity (G4 10-slot VMs first!)
    for vm in sorted(live_ready_vms, key=lambda v: -(st.vms[v]["slots"] - len(active_per_vm[v]))):
        slots = st.vms[vm]["slots"]
        is_a100_with_g4 = has_fast_vm and slots <= 4
        target_q = slots + (1 if is_a100_with_g4 else 2)
        ordered_candidates = (
            sorted(st.master_jobs, key=lambda j: (j["phase"], 1 if "_mamba2_" in j["id"] else 0))
            if is_a100_with_g4
            else st.master_jobs
        )
        while len(active_per_vm[vm]) < target_q:
            pick = None
            for job in ordered_candidates:
                jid = job["id"]
                if jid in done_ids or jid in failed_ids or jid in all_leased:
                    continue
                if not vm_has_dataset(vm, job["dataset"]):
                    continue
                if not job_deps_satisfied_or_same_vm(job, vm):
                    continue
                # Do not pre-buffer unstarted Mamba-2 jobs onto A100 while G4 is alive unless A100 has a free running slot!
                if is_a100_with_g4 and "_mamba2_" in jid and len(active_per_vm[vm]) >= slots:
                    continue
                pick = job
                break
            if pick is None:
                break
            jid = pick["id"]
            # If any dependency was completed on a DIFFERENT VM, push its checkpoint first
            try:
                ensure_prereq_ckpts_on_vm(vm, pick)
            except Exception as exc:
                log(f"WARN ensure_prereq_ckpts_on_vm({vm}, {jid}): {exc}")
                break
            st.leases.setdefault(vm, []).append(jid)
            active_per_vm[vm].append(jid)
            all_leased.add(jid)
            changed_vms.add(vm)
            log(f"DISPATCH {jid} (phase={pick['phase']}, group={pick['group']}) -> {vm} (active_q={len(active_per_vm[vm])}/{target_q})")

    # Work-stealing: if a VM has idle GPU slots (< slots) and another VM has unstarted queued jobs
    for dst_vm in sorted(live_ready_vms, key=lambda v: -st.vms[v]["slots"]):
        slots = st.vms[dst_vm]["slots"]
        while len(active_per_vm[dst_vm]) < slots:
            stolen = None
            donor_vm = None
            for src_vm in live_ready_vms:
                if src_vm == dst_vm:
                    continue
                running_src = st.remote_running.get(src_vm, set())
                # Steal from tail of src_vm's unstarted queue
                candidates = [
                    jid for jid in reversed(active_per_vm[src_vm])
                    if jid not in running_src
                ]
                # Keep at least src_slots jobs on src_vm unless src_vm has >1 extra
                if len(active_per_vm[src_vm]) <= st.vms[src_vm]["slots"] and len(running_src) == len(active_per_vm[src_vm]):
                    continue
                for cand_id in candidates:
                    if len(active_per_vm[src_vm]) <= len(running_src):
                        break
                    if has_fast_vm and slots <= 4 and "_mamba2_" in cand_id:
                        continue
                    cand_job = st.job_by_id[cand_id]
                    if not vm_has_dataset(dst_vm, cand_job["dataset"]):
                        continue
                    if not job_deps_satisfied_or_same_vm(cand_job, dst_vm):
                        continue
                    stolen = cand_job
                    donor_vm = src_vm
                    break
                if stolen is not None:
                    break
            if stolen is None or donor_vm is None:
                break
            sid = stolen["id"]
            try:
                ensure_prereq_ckpts_on_vm(dst_vm, stolen)
            except Exception as exc:
                log(f"WARN work-steal prereq sync failed ({sid} -> {dst_vm}): {exc}")
                break
            st.leases[donor_vm].remove(sid)
            active_per_vm[donor_vm].remove(sid)
            st.leases.setdefault(dst_vm, []).append(sid)
            active_per_vm[dst_vm].append(sid)
            changed_vms.update((donor_vm, dst_vm))
            log(f"WORK-STEAL {sid}: {donor_vm} -> {dst_vm} (dst_q={len(active_per_vm[dst_vm])}/{slots})")

    if changed_vms:
        st.save_leases()
        for vm in changed_vms:
            st.push_jobs_json(vm)


def deploy_vm_thread(vm: str, pool: str, slots: int, st: OrchestratorState, env: dict[str, str]) -> None:
    try:
        log(f"[{vm}] Starting zero-wait deployment (pool={pool}, slots={slots})...")
        rc, out, err = colab_exec_retry(
            vm,
            "import os, shutil, subprocess\n"
            "if not shutil.which('zstd'):\n"
            "    subprocess.run('apt-get update -qq && apt-get install -y -qq zstd', shell=True, check=True)\n"
            "g = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader']).decode().strip()\n"
            f"already = os.path.isfile('{REMOTE_WS}/.deploy_core_done') and os.path.isfile('{REMOTE_WS}/.data_omomo.tar.zst_ok')\n"
            "print('BOOT_HW:' + g + f' | cpus={os.cpu_count()} | already={already}')\n",
            env,
            timeout_s=120,
        )
        if rc != 0:
            raise RuntimeError(f"Boot probe failed on {vm}: {err}")
        hw = ""
        already_all = False
        for ln in out.splitlines():
            if ln.startswith("BOOT_HW:"):
                hw = ln[len("BOOT_HW:"):].strip()
                already_all = "already=True" in hw
        slots = slots_for_pool(pool, hw)
        with LOCK:
            st.vms[vm]["hw"] = hw
            st.vms[vm]["slots"] = slots
        log(f"[{vm}] Boot HW verified: {hw} -> slots={slots}")

        if already_all:
            try:
                colab_xfer._put_bytes(vm, f"{REMOTE_WS}/{CAMP_REL}/queue/slots_{vm}", f"{slots}\n".encode("utf-8"))
            except Exception as exc:
                log(f"WARN updating slots_{vm} on re-attach: {exc}")
            with LOCK:
                st.remote_datasets[vm].update(("omomo", "imhd", "behave", "hodome", "pahoi"))
                st.vms[vm]["core_deployed"] = True
                st.deploying.discard(vm)
                dispatch_jobs_locked(st)
                st.push_jobs_json(vm)
            log(f"[{vm}] Re-attached to already-deployed VM ({slots} slots, all 5 datasets ready)!")
            return

        # 1. Core bundles (pydeps + base22 + c21_prereqs + IMHD/PAHOI)
        upload_tar_checked(vm, BDIR / "pydeps.tar.zst", "/content/pydeps", "/content/pydeps/.ok_v22", env, workers=4)
        upload_tar_checked(vm, BDIR / "base22.tar.zst", REMOTE_WS, f"{REMOTE_WS}/.base22_ok", env, workers=3)
        done_names = sorted(dp.name for dp in STATE_DIR.glob("*.done"))
        if done_names:
            seed_py = (
                f"import os\n"
                f"sd = '{REMOTE_WS}/{CAMP_REL}/queue/state'\n"
                f"os.makedirs(sd, exist_ok=True)\n"
                f"for fn in {json.dumps(done_names)}:\n"
                f"    open(os.path.join(sd, fn), 'w').close()\n"
                f"print('SEEDED_DONE', len({len(done_names)} if False else {json.dumps(done_names)}))\n"
            )
            colab_exec_retry(vm, seed_py, env, timeout_s=30)
        upload_tar_checked(vm, BDIR / "c21_prereqs.tar.zst", REMOTE_WS, f"{REMOTE_WS}/.c21_prereqs_ok", env, workers=3)
        upload_tar_checked(vm, BDIR / "data_imhd_pahoi.tar.zst", REMOTE_WS, f"{REMOTE_WS}/.data_imhd_pahoi_ok", env, workers=3)

        # 2. Run 10s Mamba-2 Triton GPU smoke test + import smoke test!
        smoke_py = (
            f"import os, subprocess\n"
            f"os.chdir('{REMOTE_WS}')\n"
            f"env = dict(os.environ, PYTHONPATH='{REMOTE_WS}/experiments/22_gppaper_remaining/pyhook:{REMOTE_WS}:/content/pydeps', IMUHOI_NOISE_MODEL='gp_paper')\n"
            f"r = subprocess.run(['python3', 'experiments/22_gppaper_remaining/mamba_smoke_test.py'], env=env, capture_output=True, text=True)\n"
            f"print('SMOKE_RC:', r.returncode)\n"
            f"print(r.stdout[-400:])\n"
            f"if r.returncode != 0: print('SMOKE_ERR:', r.stderr[-500:])\n"
        )
        _, sout, _ = colab_exec_retry(vm, smoke_py, env, timeout_s=120)
        mamba_ok = "MAMBA2_SMOKE_PASS" in sout
        log(f"[{vm}] Mamba-2 Triton smoke test: ok={mamba_ok} | {' '.join(sout.splitlines()[-2:])[:180]}")

        # 3. Mark IMHD + PAHOI ready, dispatch initial jobs, and launch campaign_runner22.py NOW!
        with LOCK:
            st.remote_datasets[vm].update(("imhd", "pahoi"))
            st.vms[vm]["core_deployed"] = True
            st.vms[vm]["mamba2_ok"] = mamba_ok
            st.deploying.discard(vm)
            dispatch_jobs_locked(st)

        start_runner_py = (
            f"import os, subprocess, time\n"
            f"os.chdir('{REMOTE_WS}')\n"
            f"camp = '{CAMP_REL}'\n"
            f"os.makedirs(f'{{camp}}/queue/state', exist_ok=True)\n"
            f"os.makedirs(f'{{camp}}/queue/logs', exist_ok=True)\n"
            f"open(f'{{camp}}/queue/slots_{vm}', 'w').write('{slots}\\n')\n"
            f"stop_p = f'{{camp}}/queue/STOP_{vm}'\n"
            f"if os.path.exists(stop_p): os.remove(stop_p)\n"
            f"pg = subprocess.run(['pgrep', '-f', 'campaign_runner22.py --lane {vm}'], capture_output=True, text=True)\n"
            f"if pg.returncode != 0 or not pg.stdout.strip():\n"
            f"    cmd = ('nohup setsid python3 -u experiments/22_gppaper_remaining/campaign_runner22.py '\n"
            f"           '--lane {vm} --ws {REMOTE_WS} --py python3 >> {CAMP_REL}/queue/runner_{vm}_boot.log 2>&1 < /dev/null &')\n"
            f"    subprocess.run(['bash', '-lc', cmd], check=True)\n"
            f"    time.sleep(2)\n"
            f"open('{REMOTE_WS}/.deploy_core_done', 'w').close()\n"
            f"print('RUNNER22_LIVE')\n"
        )
        colab_exec_retry(vm, start_runner_py, env, timeout_s=60)
        log(f"[{vm}] LIVE & TRAINING on IMHD/PAHOI ({slots} slots)! Streaming remaining datasets in background...")

        # 4. Stream HODome, BEHAVE, OMOMO in background via pure REST (0 kernel contention!)
        for ds_name, bname in (
            ("omomo", "data_omomo.tar.zst"),
            ("hodome", "data_hodome.tar.zst"),
            ("behave", "data_behave.tar.zst"),
        ):
            # Wait if local build_bundles22.sh is still finishing this archive
            bpath = BDIR / bname
            while not bpath.is_file():
                time.sleep(10)
            upload_tar_checked(vm, bpath, REMOTE_WS, f"{REMOTE_WS}/.{bname}_ok", env, workers=4)
            with LOCK:
                if vm in st.vms:
                    st.remote_datasets[vm].add(ds_name)
                    log(f"[{vm}] Dataset '{ds_name}' unpacked! Available on {vm}: {sorted(st.remote_datasets[vm])}")
                    dispatch_jobs_locked(st)

        log(f"[{vm}] ALL 5 datasets unpacked and ready for Unified + Phase 1 + Phase 2!")
    except Exception as exc:
        log(f"ERROR deploying {vm}: {exc}")
        with LOCK:
            st.deploying.discard(vm)


def sync_one_vm(vm: str, st: OrchestratorState, env: dict[str, str]) -> dict:
    remote_py = f"""
import base64, glob, json, os, re, subprocess
gpu = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
    text=True
).strip()
if not os.path.isfile('{REMOTE_WS}/.deploy_core_done'):
    print('SYNC22_JSON:' + json.dumps({{'gpu': gpu, 'deploying': True}}))
else:
    os.chdir('{REMOTE_WS}')
    camp = '{CAMP_REL}'
    pg = subprocess.run(['pgrep', '-af', 'campaign_runner22.py --lane {vm}'], capture_output=True, text=True)
    runner_alive = (pg.returncode == 0 and bool(pg.stdout.strip()))
    run_info = {{}}
    rp = f'{{camp}}/queue/running_{vm}.json'
    if os.path.isfile(rp):
        try:
            run_info = json.loads(open(rp).read()).get('running', {{}})
        except Exception:
            pass
    done_files = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{{camp}}/queue/state/*.done'))
    failed_files = sorted(os.path.basename(p)[:-7] for p in glob.glob(f'{{camp}}/queue/state/*.failed'))

    ds_flags = []
    if os.path.isfile('{REMOTE_WS}/.data_imhd_pahoi_ok'): ds_flags.extend(['imhd', 'pahoi'])
    if os.path.isfile('{REMOTE_WS}/.data_hodome.tar.zst_ok'): ds_flags.append('hodome')
    if os.path.isfile('{REMOTE_WS}/.data_behave.tar.zst_ok'): ds_flags.append('behave')
    if os.path.isfile('{REMOTE_WS}/.data_omomo.tar.zst_ok'): ds_flags.append('omomo')

    progress = {{}}
    for jid in run_info:
        lp = f'{{camp}}/queue/logs/{{jid}}.log'
        if os.path.isfile(lp) and os.path.getsize(lp) > 0:
            with open(lp, 'rb') as fh:
                fh.seek(max(0, os.path.getsize(lp) - 8192))
                txt = fh.read().decode('utf-8', errors='ignore')
            eps = re.findall(r'Epoch\\s+(\\d+)', txt)
            steps = re.findall(r'\\[(\\d+/\\d+)\\]\\s+RUN\\s+(\\S+)', txt)
            tag = f'step={{steps[-1][0]}}({{steps[-1][1]}})' if steps else ''
            if eps:
                tag += f' ep={{eps[-1]}}'
            progress[jid] = tag.strip() or 'running'

    paths = []
    for rel in (f'{{camp}}/queue/state', f'{{camp}}/evals', f'{{camp}}/queue/runner_{vm}.log'):
        if os.path.exists(rel):
            paths.append(rel)
    b64 = ''
    if paths:
        with open('/content/sync22_list.txt', 'w') as fh:
            fh.write('\\n'.join(paths) + '\\n')
        raw = subprocess.check_output('tar --exclude=\"*.tmp\" --exclude=\"*.pt\" --exclude=\"*.npz\" -cf - -T /content/sync22_list.txt | zstd -T0 -3', shell=True)
        b64 = base64.b64encode(raw).decode('ascii')

    print('SYNC22_JSON:' + json.dumps({{
        'gpu': gpu,
        'deploying': False,
        'runner_alive': runner_alive,
        'running': run_info,
        'progress': progress,
        'done': done_files,
        'failed': failed_files,
        'datasets': ds_flags,
        'b64': b64,
    }}))
"""
    rc, out, err = colab_exec_retry(vm, remote_py, env, timeout_s=90)
    if rc != 0:
        return {"vm": vm, "error": err}

    meta = None
    for line in out.splitlines():
        if line.startswith("SYNC22_JSON:"):
            meta = json.loads(line[len("SYNC22_JSON:"):])
    if meta is None:
        return {"vm": vm, "error": out[-200:]}
    if meta.get("deploying"):
        return {"vm": vm, "gpu": meta.get("gpu"), "deploying": True}

    b64_payload = meta.pop("b64", "")
    if b64_payload:
        with tempfile.TemporaryDirectory() as tmpd:
            ltar = os.path.join(tmpd, f"sync_{vm}.tar.zst")
            with open(ltar, "wb") as fh:
                fh.write(base64.b64decode(b64_payload))
            subprocess.run(["bash", "-c", f"zstd -dc '{ltar}' | tar -C '{WS}' -xf -"], check=False)

    with LOCK:
        st.remote_running[vm] = set((meta.get("running") or {}).keys())
        if meta.get("datasets"):
            st.remote_datasets[vm].update(meta["datasets"])
        if vm in st.vms:
            st.vms[vm]["core_deployed"] = True

    # Incrementally pull checkpoints for newly finished jobs on this VM (up to 2 jobs per sweep)!
    vm_done_unsynced = [
        jid for jid in (meta.get("done") or [])
        if jid in st.job_by_id and jid not in st.synced_ckpt_jobs
    ]
    if vm_done_unsynced:
        batch_unsynced = vm_done_unsynced[:2]
        globs_needed = []
        for jid in batch_unsynced:
            for g in st.job_by_id[jid].get("sync_globs") or []:
                if not local_glob_ok(g):
                    globs_needed.append(g)
        if globs_needed:
            log(f"[{vm}] Incrementally syncing checkpoints for completed jobs: {batch_unsynced} ...")
            pack_py = (
                f"import glob, os, subprocess\n"
                f"os.chdir('{REMOTE_WS}')\n"
                f"pats = {json.dumps(globs_needed)}\n"
                f"files = sorted({{f for p in pats for f in glob.glob(p) if os.path.isfile(f)}})\n"
                f"if files:\n"
                f"    open('/content/inc_list.txt', 'w').write('\\n'.join(files) + '\\n')\n"
                f"    subprocess.run('tar -cf - -T /content/inc_list.txt | zstd -T0 -3 > /content/inc_ckpts.tar.zst', shell=True, check=True)\n"
                f"    print('INC_PACKED', len(files), os.path.getsize('/content/inc_ckpts.tar.zst'))\n"
                f"else:\n"
                f"    print('INC_EMPTY')\n"
            )
            prc, pout, _ = colab_exec_retry(vm, pack_py, env, timeout_s=180)
            if prc == 0 and "INC_PACKED" in pout:
                try:
                    with tempfile.TemporaryDirectory() as tmpd:
                        lck = os.path.join(tmpd, f"inc_{vm}.tar.zst")
                        dl = subprocess.run(
                            [XFER_BIN, "download", vm, "/content/inc_ckpts.tar.zst", lck, "--workers", "6"],
                            stdin=subprocess.DEVNULL,
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=900,
                            check=False,
                        )
                        if dl.returncode == 0 and os.path.isfile(lck):
                            subprocess.run(["bash", "-c", f"zstd -dc '{lck}' | tar -C '{WS}' -xf -"], check=False)
                        else:
                            log(f"[{vm}] WARN checkpoint download rc={dl.returncode}: {(dl.stderr or dl.stdout)[-200:]}")
                except Exception as exc:
                    log(f"[{vm}] WARN checkpoint download exception (will retry next sweep): {exc}")
        for jid in vm_done_unsynced:
            if job_fully_synced_locally(st.job_by_id[jid]):
                st.synced_ckpt_jobs.add(jid)
                log(f"[{vm}] Checkpoints verified locally for {jid} ({len(st.synced_ckpt_jobs)}/{len(st.master_jobs)})")

    # Restart runner22 if it ever died while campaign is still active
    if not meta.get("runner_alive") and len(st.synced_ckpt_jobs) < len(st.master_jobs):
        slots = st.vms.get(vm, {}).get("slots", 3)
        log(f"[{vm}] Runner22 not alive; restarting with slots={slots}...")
        restart_py = (
            f"import os, subprocess\n"
            f"os.chdir('{REMOTE_WS}')\n"
            f"open('{CAMP_REL}/queue/slots_{vm}', 'w').write('{slots}\\n')\n"
            f"cmd = ('nohup setsid python3 -u experiments/22_gppaper_remaining/campaign_runner22.py '\n"
            f"       '--lane {vm} --ws {REMOTE_WS} --py python3 >> {CAMP_REL}/queue/runner_{vm}_boot.log 2>&1 < /dev/null &')\n"
            f"subprocess.run(['bash', '-lc', cmd], check=True)\n"
        )
        colab_exec_retry(vm, restart_py, env, timeout_s=60)

    return {"vm": vm, **meta}


def main() -> int:
    QDIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # Signal standalone acquire_fleet.py to yield cleanly to orchestrator
    (QDIR / "STOP_FLEET").write_text("yield_to_orchestrator\n")
    (QDIR / "STOP_ORCH").unlink(missing_ok=True)

    for req_b in ("pydeps.tar.zst", "base22.tar.zst", "c21_prereqs.tar.zst", "data_imhd_pahoi.tar.zst"):
        assert (BDIR / req_b).is_file(), f"Missing core bundle {BDIR / req_b}"

    st = OrchestratorState()
    log(f"Orchestrator started pid={os.getpid()} total_jobs={len(st.master_jobs)} already_synced={len(st.synced_ckpt_jobs)}")

    last_sync_ts = 0.0
    sweep = 0

    while not (QDIR / "STOP_ORCH").exists():
        sweep += 1
        env = colab_env()
        os.environ.update(env)
        live = list_live_sessions(env)
        if live is None:
            log("WARN colab sessions failed (transient proxy/SSL blip); skipping sweep for 20s...")
            time.sleep(20)
            continue

        with LOCK:
            for dead in [v for v in list(st.vms) if v not in live]:
                log(f"Session {dead} disappeared on server; releasing unstarted leases & scheduling re-acquire!")
                st.vms.pop(dead, None)
                st.deploying.discard(dead)
                st.remote_running[dead] = set()
                st.remote_datasets[dead] = set()
            for vm, pool in live.items():
                if vm not in st.vms:
                    slots = slots_for_pool(pool)
                    st.vms[vm] = {"pool": pool, "slots": slots, "hw": "", "core_deployed": False}
                    st.deploying.add(vm)
                    th = threading.Thread(target=deploy_vm_thread, args=(vm, pool, slots, st, env), daemon=True)
                    th.start()

        # Check if ALL 73 jobs are 100% finished and checkpoint-synced locally!
        done_ids = {p.stem for p in STATE_DIR.glob("*.done")}
        failed_ids = {p.stem for p in STATE_DIR.glob("*.failed")}
        for jid in done_ids:
            if jid in st.job_by_id and jid not in st.synced_ckpt_jobs and job_fully_synced_locally(st.job_by_id[jid]):
                st.synced_ckpt_jobs.add(jid)

        remaining_unassigned_or_running = len(st.master_jobs) - len(st.synced_ckpt_jobs) - len(failed_ids)
        if remaining_unassigned_or_running <= 0:
            log(f"ALL {len(st.synced_ckpt_jobs)}/{len(st.master_jobs)} jobs synced (failed={sorted(failed_ids)})! Stopping all Colab VMs...")
            for vm in list(live):
                subprocess.run(["colab", "stop", "-s", vm], stdin=subprocess.DEVNULL, env=env, capture_output=True, check=False)
                log(f"Stopped Colab session {vm}")
            atomic_write_json(
                QDIR / "status_summary.json",
                {
                    "updated_at": now(),
                    "complete": True,
                    "done_synced": len(st.synced_ckpt_jobs),
                    "total": len(st.master_jobs),
                    "failed": sorted(failed_ids),
                    "vms": {},
                },
            )
            break

        # Acquire missing VMs (up to 3 total: strict G4 > H100 > A100; L4 only if 0 VMs after 5 hours = 18000s)
        with LOCK:
            has_unassigned = any(
                j["id"] not in done_ids
                and j["id"] not in failed_ids
                and not any(j["id"] in l for l in st.leases.values())
                for j in st.master_jobs
            )
            has_stealable = any(
                len([jid for jid in st.leases.get(v, []) if jid not in done_ids and jid not in failed_ids])
                > len(st.remote_running.get(v, set()))
                for v in st.vms
            )
            need_more_vms = (len(st.vms) == 0) or has_unassigned or has_stealable

        if len(st.vms) == 0:
            if st.zero_vm_since is None:
                st.zero_vm_since = time.time()
            zero_vm_elapsed = time.time() - st.zero_vm_since
        else:
            st.zero_vm_since = None
            zero_vm_elapsed = 0.0

        if len(st.vms) < 3 and len(done_ids) < len(st.master_jobs) and need_more_vms:
            elapsed = time.time() - st.start_ts
            g4_cnt = sum(1 for v in st.vms.values() if v["pool"] == "G4")
            h100_cnt = sum(1 for v in st.vms.values() if v["pool"] == "H100")
            a100_cnt = sum(1 for v in st.vms.values() if v["pool"] == "A100")
            l4_cnt = sum(1 for v in st.vms.values() if v["pool"] == "L4")
            a100_cap = 1 if elapsed < 300 else 2

            pools_to_try: list[tuple[str, list[str], int]] = []
            if g4_cnt < 2:
                pools_to_try.append(("G4", ["--gpu", "G4"], 10))
            if h100_cnt < 2:
                pools_to_try.append(("H100", ["--gpu", "H100"], 5))
            if a100_cnt < a100_cap:
                pools_to_try.append(("A100", ["--gpu", "A100", "--high-mem"], 3))
                pools_to_try.append(("A100", ["--gpu", "A100"], 3))
            l4_fallback_s = int(os.environ.get("C22_L4_FALLBACK_SECONDS", "18000"))
            if len(st.vms) == 0 and zero_vm_elapsed >= l4_fallback_s and l4_cnt < 1:
                pools_to_try.append(("L4", ["--gpu", "L4"], 2))

            missing_vms = [s for s in SESSION_NAMES if s not in st.vms]
            if missing_vms and pools_to_try:
                tvm = missing_vms[0]
                for pool, flags, slots in pools_to_try:
                    label = " ".join(flags)
                    log(f"[sweep {sweep}] [{tvm}] probing {label} (active={len(st.vms)}/3, elapsed={int(elapsed)}s)...")
                    res = subprocess.run(
                        ["colab", "new", "-s", tvm, *flags],
                        stdin=subprocess.DEVNULL,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=180,
                        check=False,
                    )
                    comb = (res.stdout + "\n" + res.stderr).strip()
                    if res.returncode == 0 and not any(w in comb.lower() for w in ("service unavailable", "error", "too many")):
                        log(f"GRANTED! {tvm} -> {pool} ({label}), slots={slots}")
                        with LOCK:
                            st.vms[tvm] = {"pool": pool, "slots": slots, "hw": "", "core_deployed": False}
                            st.deploying.add(tvm)
                        th = threading.Thread(target=deploy_vm_thread, args=(tvm, pool, slots, st, env), daemon=True)
                        th.start()
                        break
                    else:
                        tail = " ".join(comb.splitlines()[-2:])[:160]
                        log(f"[{tvm}] {label} 503/unavail: {tail}")

        # Periodic sync + dispatch every 90s (or immediately if a VM is live)
        if st.vms and (time.time() - last_sync_ts >= 90.0):
            last_sync_ts = time.time()
            vm_reports = {}
            for vm in list(st.vms.keys()):
                if vm in st.deploying:
                    vm_reports[vm] = {"vm": vm, "pool": st.vms[vm]["pool"], "deploying": True}
                    continue
                try:
                    rep = sync_one_vm(vm, st, env)
                except Exception as exc:
                    log(f"[{vm}] WARN sync_one_vm exception: {exc}")
                    rep = {"vm": vm, "error": str(exc)}
                vm_reports[vm] = rep
            with LOCK:
                dispatch_jobs_locked(st)

            done_ids = {p.stem for p in STATE_DIR.glob("*.done")}
            failed_ids = {p.stem for p in STATE_DIR.glob("*.failed")}
            p1_total = sum(1 for j in st.master_jobs if j["phase"] == 1)
            p1_done = sum(1 for j in st.master_jobs if j["phase"] == 1 and j["id"] in done_ids)
            p2_total = sum(1 for j in st.master_jobs if j["phase"] == 2)
            p2_done = sum(1 for j in st.master_jobs if j["phase"] == 2 and j["id"] in done_ids)

            summary = {
                "updated_at": now(),
                "complete": False,
                "phase1": f"{p1_done}/{p1_total}",
                "phase2": f"{p2_done}/{p2_total}",
                "done_total": len(done_ids),
                "ckpt_synced_total": len(st.synced_ckpt_jobs),
                "master_total": len(st.master_jobs),
                "failed": sorted(failed_ids),
                "vms": vm_reports,
            }
            atomic_write_json(QDIR / "status_summary.json", summary)
            log(
                f"STATUS: P1={p1_done}/{p1_total} P2={p2_done}/{p2_total} "
                f"ckpts={len(st.synced_ckpt_jobs)}/{len(st.master_jobs)} "
                f"vms={ {k: (v.get('gpu','')[:22], len(v.get('running',{}))) for k,v in vm_reports.items()} }"
            )

            # If a VM has 0 running jobs, 0 leased unfinished jobs, and NO unassigned/stealable jobs remain anywhere,
            # and all its completed jobs are checkpoint-synced locally, shut down that idle VM early to save CU!
            with LOCK:
                unassigned_left = any(
                    j["id"] not in done_ids
                    and j["id"] not in failed_ids
                    and not any(j["id"] in l for l in st.leases.values())
                    for j in st.master_jobs
                )
            if not unassigned_left:
                for vm, rep in vm_reports.items():
                    if rep.get("deploying") or rep.get("error"):
                        continue
                    vm_unfinished = [
                        jid for jid in st.leases.get(vm, [])
                        if jid not in done_ids and jid not in failed_ids
                    ]
                    vm_unsynced = [
                        jid for jid in st.leases.get(vm, [])
                        if jid in done_ids and jid not in st.synced_ckpt_jobs
                    ]
                    if not rep.get("running") and not vm_unfinished and not vm_unsynced:
                        log(f"[{vm}] Drained all queues and 100% checkpoints synced locally; stopping idle VM...")
                        subprocess.run(["colab", "stop", "-s", vm], stdin=subprocess.DEVNULL, env=env, capture_output=True, check=False)
                        with LOCK:
                            st.vms.pop(vm, None)

        time.sleep(25)

    log("Orchestrator exiting cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
