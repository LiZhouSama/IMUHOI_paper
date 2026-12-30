#!/usr/bin/env python3
"""Multi-step atomic job chain runner for Campaign 22 (22_gppaper_remaining).

Executes a JSON step specification (`--spec <path>`):
- Enforces `PYTHONPATH` with `experiments/22_gppaper_remaining/pyhook` first.
- Enforces explicit `IMUHOI_NOISE_MODEL` (`gp_paper` or `noitom`) and optional
  `IMUHOI_UNIFIED_BALANCED` (`1` or `0`).
- Skips already-completed sub-steps whose `done_globs` all match non-empty files.
- Resolves wildcard `*` checkpoint flags (`--hp_ckpt`, `--vc_ckpt`, `--ot_ckpt`,
  `--checkpoint`) at execution time.
- Cleans incomplete crash dirs and auto-appends `--resume_dir` when `last.pt`
  exists inside `expect_glob`.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CKPT_FLAGS = {"--hp_ckpt", "--vc_ckpt", "--ot_ckpt", "--checkpoint"}
OUT_FLAGS = {"--output_json", "--sequence_records_json", "--frame_errors_npz"}


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _nonempty_glob(pattern: str, ws: Path) -> bool:
    full_pat = pattern if os.path.isabs(pattern) else str(ws / pattern)
    hits = glob.glob(full_pat)
    return any(os.path.isfile(h) and os.path.getsize(h) > 0 for h in hits)


def _resolve_glob_one(pattern: str, ws: Path) -> str:
    full_pat = pattern if os.path.isabs(pattern) else str(ws / pattern)
    if "*" not in full_pat:
        if not os.path.exists(full_pat):
            raise FileNotFoundError(f"Required file does not exist: {full_pat}")
        return pattern
    hits = sorted(glob.glob(full_pat))
    if len(hits) != 1:
        raise RuntimeError(f"Expected exactly 1 match for {pattern!r}, got {len(hits)}: {hits}")
    hit = Path(hits[0])
    try:
        return str(hit.relative_to(ws))
    except ValueError:
        return str(hit)


def _prepare_resume_dir(expect_glob: str, ws: Path) -> str | None:
    full_pat = expect_glob if os.path.isabs(expect_glob) else str(ws / expect_glob)
    matches = sorted(Path(p) for p in glob.glob(full_pat) if os.path.isdir(p))
    resumable: list[Path] = []
    for d in matches:
        if (d / "last.pt").is_file() or (d / "best.pt").is_file():
            resumable.append(d)
        else:
            print(f"[run_steps] Removing incomplete crash dir without checkpoints: {d}", flush=True)
            shutil.rmtree(d, ignore_errors=True)
    if len(resumable) > 1:
        resumable.sort(key=lambda p: p.stat().st_mtime)
        keep = resumable[-1]
        for stale in resumable[:-1]:
            print(f"[run_steps] Removing older duplicate run dir: {stale}", flush=True)
            shutil.rmtree(stale, ignore_errors=True)
        resumable = [keep]
    if len(resumable) == 1:
        d = resumable[0]
        try:
            return str(d.relative_to(ws))
        except ValueError:
            return str(d)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="Path to step spec JSON")
    args = ap.parse_args()

    ws = Path.cwd().resolve()
    spec_path = Path(args.spec) if os.path.isabs(args.spec) else (ws / args.spec)
    spec = json.loads(spec_path.read_text())

    hook_dir = ws / "experiments/22_gppaper_remaining/pyhook"
    assert hook_dir.is_dir(), f"Missing hook dir: {hook_dir}"

    base_env = dict(os.environ)
    pp_parts = [str(hook_dir), str(ws)]
    if Path("/content/pydeps").is_dir():
        pp_parts.append("/content/pydeps")
    if base_env.get("PYTHONPATH"):
        for p in base_env["PYTHONPATH"].split(":"):
            if p and p not in pp_parts:
                pp_parts.append(p)
    base_env["PYTHONPATH"] = ":".join(pp_parts)
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    base_env["IMUHOI_PYTHON"] = sys.executable

    spec_env = spec.get("env") or {}
    steps = spec.get("steps") or []
    job_id = spec.get("id", spec_path.stem)

    print(f"[{now()}] [run_steps] START job={job_id} ({len(steps)} steps) ws={ws}", flush=True)
    for idx, step in enumerate(steps, 1):
        sname = step["name"]
        done_globs = step.get("done_globs") or []
        if done_globs and all(_nonempty_glob(g, ws) for g in done_globs):
            print(f"[{now()}] [run_steps] [{idx}/{len(steps)}] SKIP {sname} (already complete)", flush=True)
            continue

        senv = dict(base_env)
        for k, v in spec_env.items():
            senv[str(k)] = str(v)
        for k, v in (step.get("env") or {}).items():
            senv[str(k)] = str(v)

        noise = senv.get("IMUHOI_NOISE_MODEL", "").strip().lower()
        if noise not in ("gp_paper", "noitom"):
            raise ValueError(f"{job_id}/{sname}: explicit IMUHOI_NOISE_MODEL ('gp_paper'|'noitom') required, got {noise!r}")

        max_attempts = int(step.get("attempts", 2))
        rc = 1
        for attempt in range(1, max_attempts + 1):
            if done_globs and all(_nonempty_glob(g, ws) for g in done_globs):
                rc = 0
                break
            raw_cmd = [tok.replace("__PY__", sys.executable) for tok in step["cmd"]]
            resolved: list[str] = []
            i = 0
            while i < len(raw_cmd):
                tok = raw_cmd[i]
                if tok in CKPT_FLAGS and i + 1 < len(raw_cmd):
                    resolved.extend([tok, _resolve_glob_one(raw_cmd[i + 1], ws)])
                    i += 2
                else:
                    resolved.append(tok)
                    i += 1

            expect_glob = step.get("expect_glob")
            if expect_glob and "--resume_dir" not in resolved:
                rdir = _prepare_resume_dir(expect_glob, ws)
                if rdir is not None:
                    print(f"[{now()}] [run_steps] {sname}: resuming from {rdir}", flush=True)
                    resolved.extend(["--resume_dir", rdir])

            for oflag in OUT_FLAGS:
                if oflag in resolved:
                    oidx = resolved.index(oflag) + 1
                    if oidx < len(resolved):
                        op = Path(resolved[oidx])
                        if not op.is_absolute():
                            op = ws / op
                        op.parent.mkdir(parents=True, exist_ok=True)
            if "--feature_dir" in resolved:
                fidx = resolved.index("--feature_dir") + 1
                if fidx < len(resolved):
                    fp = Path(resolved[fidx])
                    if not fp.is_absolute():
                        fp = ws / fp
                    fp.mkdir(parents=True, exist_ok=True)

            full_argv = [sys.executable, *resolved]
            t0 = time.time()
            print(
                f"[{now()}] [run_steps] [{idx}/{len(steps)}] RUN {sname} (attempt {attempt}/{max_attempts}, "
                f"noise={noise}, balanced={senv.get('IMUHOI_UNIFIED_BALANCED', '0')}): {' '.join(full_argv)}",
                flush=True,
            )
            proc = subprocess.run(full_argv, cwd=str(ws), env=senv, check=False)
            rc = int(proc.returncode)
            mins = (time.time() - t0) / 60.0
            missing = [g for g in done_globs if not _nonempty_glob(g, ws)]
            if rc == 0 and not missing:
                print(f"[{now()}] [run_steps] [{idx}/{len(steps)}] OK {sname} in {mins:.2f} min", flush=True)
                break
            print(
                f"[{now()}] [run_steps] [{idx}/{len(steps)}] WARN/FAIL {sname} rc={rc} missing={missing} after {mins:.2f} min",
                flush=True,
            )
            rc = rc if rc != 0 else 2
            time.sleep(3)

        if rc != 0 or any(not _nonempty_glob(g, ws) for g in done_globs):
            print(f"[{now()}] [run_steps] ABORT job={job_id} at step={sname} rc={rc}", flush=True)
            return rc if rc != 0 else 2

    print(f"[{now()}] [run_steps] COMPLETE job={job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
