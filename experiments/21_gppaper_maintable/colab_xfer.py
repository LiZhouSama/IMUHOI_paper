#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Resumable parallel 18-MiB chunked file uploader/downloader for Colab runtimes.

Features:
- Resumes partially uploaded chunk directories (skips chunks already present
  with the exact expected byte length on the remote VM).
- Automatically refreshes Colab's short-lived `colab-runtime-proxy-token` JWT
  every 8 minutes and immediately on any 401/403/404/5xx error.
- Retries `colab exec` up to 5 times on transient proxy `SSLEOFError`.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import subprocess
import threading
import time
from urllib.parse import quote

import requests
from colab_cli.common import state

CHUNK_BYTES = 18 * 1024 * 1024  # 18 MiB raw -> ~24 MiB base64 JSON
_TLS = threading.local()
_TOKEN_LOCK = threading.Lock()
_TOKEN_CACHE: dict[str, tuple[str, str, float]] = {}  # vm -> (url, token, ts)


def _http_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        _TLS.session = s
    return s


def _api_url(base_url: str, remote_path: str) -> str:
    quoted = quote(remote_path.strip("/"), safe="/")
    return f"{base_url.rstrip('/')}/api/contents/{quoted}"


def _exec_py(vm: str, code: str, timeout: int = 600) -> str:
    last_err = ""
    for attempt in range(1, 6):
        try:
            res = subprocess.run(
                ["/home/l/.local/bin/colab", "exec", "--timeout", str(timeout), "-s", vm],
                input=code,
                text=True,
                capture_output=True,
                timeout=timeout + 45,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_err = f"subprocess TimeoutExpired after {timeout + 45}s"
            time.sleep(4 * attempt)
            continue
        if res.returncode == 0:
            return res.stdout
        last_err = f"rc={res.returncode}: {res.stdout[-250:]} {res.stderr[-250:]}"
        time.sleep(4 * attempt)
    raise RuntimeError(f"colab exec on {vm} failed after 5 attempts ({last_err})")


def _get_fresh_creds(vm: str, force: bool = False) -> tuple[str, str]:
    with _TOKEN_LOCK:
        cached = _TOKEN_CACHE.get(vm)
        if not force and cached is not None and (time.time() - cached[2] < 480.0):
            return cached[0], cached[1]
        for _ in range(4):
            r = subprocess.run(
                ["/home/l/.local/bin/colab", "status", "-s", vm],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode == 0:
                break
            time.sleep(4)
        s = state.get_session(vm)
        if s is None:
            raise RuntimeError(f"Session {vm!r} not found in colab state")
        _TOKEN_CACHE[vm] = (s.url, s.token, time.time())
        return s.url, s.token


def _put_bytes(vm: str, remote_path: str, data: bytes) -> None:
    b64 = base64.b64encode(data).decode("ascii")
    payload = {
        "name": remote_path.rsplit("/", 1)[-1],
        "path": remote_path.strip("/"),
        "type": "file",
        "format": "base64",
        "content": b64,
    }
    for attempt in range(1, 6):
        base_url, token = _get_fresh_creds(vm, force=(attempt > 1))
        params = {"authuser": "0", "colab-runtime-proxy-token": token}
        url = _api_url(base_url, remote_path)
        try:
            r = _http_session().put(url, params=params, json=payload, timeout=120)
            r.raise_for_status()
            return
        except Exception as exc:
            if attempt == 5:
                raise RuntimeError(f"PUT {remote_path} failed after 5 attempts: {exc}") from exc
            time.sleep(3 * attempt)


def _get_bytes(vm: str, remote_path: str) -> bytes:
    for attempt in range(1, 6):
        base_url, token = _get_fresh_creds(vm, force=(attempt > 1))
        params = {"authuser": "0", "colab-runtime-proxy-token": token, "content": "1"}
        url = _api_url(base_url, remote_path)
        try:
            r = _http_session().get(url, params=params, timeout=120)
            r.raise_for_status()
            data = r.json()
            if data.get("format") == "base64":
                return base64.b64decode(data["content"])
            return str(data.get("content", "")).encode("utf-8")
        except Exception as exc:
            if attempt == 5:
                raise RuntimeError(f"GET {remote_path} failed after 5 attempts: {exc}") from exc
            time.sleep(3 * attempt)


def cmd_upload_tar(vm: str, local_tar: str, remote_dir: str, marker: str, workers: int) -> None:
    size = os.path.getsize(local_tar)
    n_chunks = max(1, math.ceil(size / CHUNK_BYTES))
    tag = os.path.basename(local_tar).replace(".", "_")
    chunk_dir = f"/content/_xfer_{tag}"

    probe_code = f"""
import json, os
if os.path.isfile({marker!r}):
    print("PROBE:" + json.dumps({{"done": True}}))
else:
    os.makedirs({chunk_dir!r}, exist_ok=True)
    have = {{f: os.path.getsize(os.path.join({chunk_dir!r}, f)) for f in os.listdir({chunk_dir!r}) if f.startswith("part_")}}
    print("PROBE:" + json.dumps({{"done": False, "have": have}}))
"""
    probe_out = _exec_py(vm, probe_code, timeout=90)
    probe = None
    for line in probe_out.splitlines():
        if line.startswith("PROBE:"):
            probe = json.loads(line[len("PROBE:"):])
    assert probe is not None, probe_out
    if probe.get("done"):
        print(f"[{vm}] Marker {marker} exists; skipping {os.path.basename(local_tar)}", flush=True)
        return

    have_map: dict[str, int] = probe.get("have", {})
    todo: list[int] = []
    for idx in range(n_chunks):
        expected_sz = min(CHUNK_BYTES, size - idx * CHUNK_BYTES)
        if have_map.get(f"part_{idx:05d}") != expected_sz:
            todo.append(idx)

    _get_fresh_creds(vm, force=True)
    t0 = time.time()
    print(
        f"[{vm}] {os.path.basename(local_tar)}: {n_chunks - len(todo)}/{n_chunks} chunks already on VM; "
        f"uploading {len(todo)} remaining chunks (workers={workers})...",
        flush=True,
    )

    def upload_part(idx: int) -> int:
        with open(local_tar, "rb") as fh:
            fh.seek(idx * CHUNK_BYTES)
            buf = fh.read(CHUNK_BYTES)
        _put_bytes(vm, f"{chunk_dir}/part_{idx:05d}", buf)
        return len(buf)

    if todo:
        done_bytes = 0
        done_parts = 0
        last_hb = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(upload_part, i): i for i in todo}
            for fut in as_completed(futs):
                done_bytes += fut.result()
                done_parts += 1
                if time.time() - last_hb >= 150.0:
                    last_hb = time.time()
                    try:
                        _exec_py(vm, "print('UPLOAD_KERNEL_HB')", timeout=45)
                    except Exception:
                        pass
                if done_parts % 20 == 0 or done_parts == len(todo):
                    elapsed = max(0.1, time.time() - t0)
                    mbps = (done_bytes / (1024 * 1024)) / elapsed
                    print(
                        f"[{vm}]   +{done_parts}/{len(todo)} chunks ({done_bytes / (1024*1024):.1f} MiB, {mbps:.1f} MiB/s)",
                        flush=True,
                    )

    print(f"[{vm}] Unpacking {n_chunks} chunks into {remote_dir}...", flush=True)
    unpack_code = f"""
import os, shutil, subprocess, time
if not os.path.isfile({marker!r}):
    os.makedirs({remote_dir!r}, exist_ok=True)
    cmd = f"cat {chunk_dir}/part_* | zstd -dc | tar -C {remote_dir} -xf -"
    p = subprocess.Popen(["bash", "-lc", cmd])
    while p.poll() is None:
        time.sleep(5)
        print("unpack_tick", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"tar unpack rc={{p.returncode}}")
    shutil.rmtree({chunk_dir!r}, ignore_errors=True)
    open({marker!r}, "w").close()
print("UNPACK_COMPLETE", flush=True)
"""
    out = _exec_py(vm, unpack_code, timeout=45)
    assert "UNPACK_COMPLETE" in out, out
    print(f"[{vm}] Completed {os.path.basename(local_tar)} in {time.time() - t0:.1f}s", flush=True)


def cmd_download(vm: str, remote_file: str, local_file: str, workers: int) -> None:
    prep_code = f"""
import json, math, os, shutil
src = {remote_file!r}
if not os.path.isfile(src):
    print("DL_INFO:" + json.dumps({{"exists": False}}))
else:
    sz = os.path.getsize(src)
    chunk = {CHUNK_BYTES}
    if sz <= chunk:
        print("DL_INFO:" + json.dumps({{"exists": True, "size": sz, "parts": 0}}))
    else:
        d = src + "_dlparts"
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        n = math.ceil(sz / chunk)
        with open(src, "rb") as fh:
            for i in range(n):
                with open(f"{{d}}/part_{{i:05d}}", "wb") as out:
                    out.write(fh.read(chunk))
        print("DL_INFO:" + json.dumps({{"exists": True, "size": sz, "parts": n, "dir": d}}))
"""
    out = _exec_py(vm, prep_code, timeout=300)
    info = None
    for line in out.splitlines():
        if line.startswith("DL_INFO:"):
            info = json.loads(line[len("DL_INFO:"):])
    if not info or not info.get("exists"):
        raise FileNotFoundError(f"Remote file missing on {vm}: {remote_file}")

    _get_fresh_creds(vm, force=True)
    os.makedirs(os.path.dirname(os.path.abspath(local_file)), exist_ok=True)
    tmp_local = local_file + ".tmp"
    if info["parts"] == 0:
        data = _get_bytes(vm, remote_file)
        with open(tmp_local, "wb") as fh:
            fh.write(data)
    else:
        n = int(info["parts"])
        pdir = info["dir"]
        results: dict[int, bytes] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_get_bytes, vm, f"{pdir}/part_{i:05d}"): i for i in range(n)}
            for fut in as_completed(futs):
                results[futs[fut]] = fut.result()
        with open(tmp_local, "wb") as fh:
            for i in range(n):
                fh.write(results[i])
        _exec_py(vm, f"import shutil; shutil.rmtree({pdir!r}, ignore_errors=True); print('CLEAN')", timeout=60)
    os.replace(tmp_local, local_file)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="sub", required=True)
    p_up = sub.add_parser("upload-tar")
    p_up.add_argument("vm")
    p_up.add_argument("local_tar")
    p_up.add_argument("remote_dir")
    p_up.add_argument("marker")
    p_up.add_argument("--workers", type=int, default=4)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("vm")
    p_dl.add_argument("remote_file")
    p_dl.add_argument("local_file")
    p_dl.add_argument("--workers", type=int, default=4)

    args = ap.parse_args()
    if args.sub == "upload-tar":
        cmd_upload_tar(args.vm, args.local_tar, args.remote_dir, args.marker, args.workers)
    else:
        cmd_download(args.vm, args.remote_file, args.local_file, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
