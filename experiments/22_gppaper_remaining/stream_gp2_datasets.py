#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Resilient, non-keepalive, hard-wall-timeout dataset streamer for Colab VMs.

Prevents WSL2 -> Clash HTTP proxy TCP Send-Q wedging by:
1. Uploading sequentially one VM/archive at a time (workers=3, Connection: close).
2. Enforcing a hard subprocess wall-clock timeout (480s per pass) with automatic
   chunk-level resume until `.data_*_ok` is verified on the remote VM.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import quote

import requests
from colab_cli.common import state

CHUNK_BYTES = 18 * 1024 * 1024
BDIR = Path("/tmp/c22_bundles")
REMOTE_WS = "/content/IMUHOI_c22"
_TOKEN_LOCK = threading.Lock()
_TOKEN_CACHE: dict[str, tuple[str, str, float]] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [stream22] {msg}", flush=True)


def _exec_py(vm: str, code: str, timeout: int = 120) -> str:
    last_err = ""
    for attempt in range(1, 6):
        try:
            res = subprocess.run(
                ["/home/l/.local/bin/colab", "exec", "--timeout", str(timeout), "-s", vm],
                input=code,
                text=True,
                capture_output=True,
                timeout=timeout + 30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_err = f"TimeoutExpired({timeout + 30}s)"
            time.sleep(3 * attempt)
            continue
        if res.returncode == 0:
            return res.stdout
        last_err = f"rc={res.returncode}: {(res.stderr or res.stdout)[-200:]}"
        time.sleep(3 * attempt)
    raise RuntimeError(f"colab exec({vm}) failed: {last_err}")


def _get_fresh_creds(vm: str, force: bool = False) -> tuple[str, str]:
    with _TOKEN_LOCK:
        cached = _TOKEN_CACHE.get(vm)
        if not force and cached is not None and (time.time() - cached[2] < 360.0):
            return cached[0], cached[1]
        for _ in range(4):
            try:
                r = subprocess.run(
                    ["/home/l/.local/bin/colab", "status", "-s", vm],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if r.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                pass
            time.sleep(3)
        s = state.get_session(vm)
        if s is None:
            raise RuntimeError(f"Session {vm!r} missing")
        _TOKEN_CACHE[vm] = (s.url, s.token, time.time())
        return s.url, s.token


def _put_chunk_close(vm: str, remote_path: str, data: bytes) -> None:
    b64 = base64.b64encode(data).decode("ascii")
    payload = {
        "name": remote_path.rsplit("/", 1)[-1],
        "path": remote_path.strip("/"),
        "type": "file",
        "format": "base64",
        "content": b64,
    }
    quoted = quote(remote_path.strip("/"), safe="/")
    for attempt in range(1, 5):
        base_url, token = _get_fresh_creds(vm, force=(attempt > 1))
        url = f"{base_url.rstrip('/')}/api/contents/{quoted}"
        params = {"authuser": "0", "colab-runtime-proxy-token": token}
        try:
            r = requests.put(
                url,
                params=params,
                json=payload,
                headers={"Connection": "close"},
                timeout=(15, 65),
            )
            r.raise_for_status()
            r.close()
            return
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"PUT {remote_path} failed: {exc}") from exc
            time.sleep(2 * attempt)


def worker_pass(vm: str, archive_name: str, workers: int = 3) -> int:
    local_tar = str(BDIR / archive_name)
    marker = f"{REMOTE_WS}/.{archive_name}_ok"
    size = os.path.getsize(local_tar)
    n_chunks = max(1, math.ceil(size / CHUNK_BYTES))
    tag = archive_name.replace(".", "_")
    chunk_dir = f"/content/_xfer_{tag}"

    probe_code = (
        f"import json, os\n"
        f"if os.path.isfile({marker!r}):\n"
        f"    print('PROBE:' + json.dumps({{'done': True}}))\n"
        f"else:\n"
        f"    os.makedirs({chunk_dir!r}, exist_ok=True)\n"
        f"    have = {{f: os.path.getsize(os.path.join({chunk_dir!r}, f)) for f in os.listdir({chunk_dir!r}) if f.startswith('part_')}}\n"
        f"    print('PROBE:' + json.dumps({{'done': False, 'have': have}}))\n"
    )
    pout = _exec_py(vm, probe_code, timeout=60)
    probe = None
    for ln in pout.splitlines():
        if ln.startswith("PROBE:"):
            probe = json.loads(ln[len("PROBE:"):])
    assert probe is not None, pout
    if probe.get("done"):
        log(f"[{vm}] {archive_name} already unpacked ({marker})!")
        return 0

    have_map = probe.get("have", {})
    todo = [
        i for i in range(n_chunks)
        if have_map.get(f"part_{i:05d}") != min(CHUNK_BYTES, size - i * CHUNK_BYTES)
    ]
    log(f"[{vm}] {archive_name}: {n_chunks - len(todo)}/{n_chunks} chunks present; uploading {len(todo)} remaining (workers={workers})...")
    _get_fresh_creds(vm, force=True)
    t0 = time.time()

    def up_one(idx: int) -> int:
        with open(local_tar, "rb") as fh:
            fh.seek(idx * CHUNK_BYTES)
            buf = fh.read(CHUNK_BYTES)
        _put_chunk_close(vm, f"{chunk_dir}/part_{idx:05d}", buf)
        return len(buf)

    if todo:
        # Process in batches of 45 chunks so each subprocess pass finishes well inside 480s!
        batch = todo[:60]
        done_bytes = 0
        done_parts = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(up_one, i): i for i in batch}
            for fut in as_completed(futs):
                done_bytes += fut.result()
                done_parts += 1
                if done_parts % 15 == 0 or done_parts == len(batch):
                    mbps = (done_bytes / (1024 * 1024)) / max(0.1, time.time() - t0)
                    log(f"[{vm}] {archive_name}: +{done_parts}/{len(batch)} batch chunks (remain={len(todo)-done_parts}, {mbps:.1f} MiB/s)")
        if len(todo) > len(batch):
            return 2  # More batches remaining

    log(f"[{vm}] Unpacking {n_chunks} chunks of {archive_name} into {REMOTE_WS}...")
    unpack_code = (
        f"import os, shutil, subprocess, time\n"
        f"if not os.path.isfile({marker!r}):\n"
        f"    os.makedirs({REMOTE_WS!r}, exist_ok=True)\n"
        f"    p = subprocess.Popen(['bash', '-lc', 'cat {chunk_dir}/part_* | zstd -dc | tar -C {REMOTE_WS} -xf -'])\n"
        f"    while p.poll() is None:\n"
        f"        time.sleep(4)\n"
        f"        print('tick', flush=True)\n"
        f"    if p.returncode != 0: raise RuntimeError(f'tar rc={{p.returncode}}')\n"
        f"    shutil.rmtree({chunk_dir!r}, ignore_errors=True)\n"
        f"    open({marker!r}, 'w').close()\n"
        f"print('UNPACK_OK')\n"
    )
    uout = _exec_py(vm, unpack_code, timeout=180)
    assert "UNPACK_OK" in uout, uout
    log(f"[{vm}] UNPACK_OK: {archive_name} ready on {vm}!")
    return 0


def ensure_archive(vm: str, archive_name: str) -> None:
    while True:
        try:
            r = subprocess.run(
                [sys.executable, __file__, "--child", vm, archive_name],
                timeout=480,
                check=False,
            )
            if r.returncode == 0:
                return
            if r.returncode == 2:
                continue  # Next 60-chunk batch!
            log(f"WARN child({vm}, {archive_name}) rc={r.returncode}; retrying in 5s...")
        except subprocess.TimeoutExpired:
            log(f"WARN child({vm}, {archive_name}) hit 480s wall timeout; killing hung socket & resuming from saved chunks!")
        time.sleep(5)


def main() -> int:
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        return worker_pass(sys.argv[2], sys.argv[3], workers=3)

    # 1. Prioritize gp2 (10-slot Blackwell G4 with 7 free slots!) in smallest-first order:
    ensure_archive("gp2", "data_omomo.tar.zst")
    ensure_archive("gp2", "data_hodome.tar.zst")
    ensure_archive("gp2", "data_behave.tar.zst")
    # 2. Finish omomo on gp1 (A100 4/4 slots already full on imhd/hodome/behave)
    ensure_archive("gp1", "data_omomo.tar.zst")
    log("ALL datasets unpacked across gp1, gp2, and gp3!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
