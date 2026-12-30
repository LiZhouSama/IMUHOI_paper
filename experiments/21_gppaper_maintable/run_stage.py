#!/usr/bin/env python3
"""Stage wrapper for 21_gppaper_maintable RNN training and online evaluation.

Responsibilities:
1. Verify ``IMUHOI_NOISE_MODEL == 'gp_paper'`` is active in the environment.
2. Resolve wildcard ``*`` checkpoint arguments (``--hp_ckpt``, ``--vc_ckpt``,
   ``--ot_ckpt``) against the workspace root, failing loudly if != 1 match.
3. For training jobs (``--expect_glob <save_dir>/<pattern>``):
   - Remove any stale crash subdirectory under ``save_dir`` matching ``pattern``
     that lacks both ``last.pt`` and ``best.pt``.
   - If a valid unfinished subdirectory with ``last.pt`` exists, automatically
     append ``--resume_dir <existing_dir>`` so interrupted runs resume cleanly
     without creating duplicate wildcard directories.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

CKPT_FLAGS = {"--hp_ckpt", "--vc_ckpt", "--ot_ckpt"}


def _resolve_glob_one(pattern: str, ws: Path) -> str:
    full_pat = pattern if os.path.isabs(pattern) else str(ws / pattern)
    if "*" not in full_pat:
        if not os.path.exists(full_pat):
            raise FileNotFoundError(f"Required checkpoint does not exist: {full_pat}")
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
            print(f"[run_stage] Removing incomplete crash directory without checkpoints: {d}", flush=True)
            shutil.rmtree(d, ignore_errors=True)
    if len(resumable) > 1:
        resumable.sort(key=lambda p: p.stat().st_mtime)
        keep = resumable[-1]
        for stale in resumable[:-1]:
            print(f"[run_stage] Removing older duplicate run directory: {stale}", flush=True)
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
    ap.add_argument("--expect_glob", default=None, help="Run directory glob for cleanup/resume")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Target script and arguments after '--'")
    args = ap.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("No target script specified after '--'")

    ws = Path.cwd().resolve()
    hook_dir = ws / "experiments/21_gppaper_maintable/pyhook"
    assert hook_dir.is_dir(), f"Missing hook dir: {hook_dir}"

    env = dict(os.environ)
    env["IMUHOI_NOISE_MODEL"] = env.get("IMUHOI_NOISE_MODEL") or "gp_paper"
    assert env["IMUHOI_NOISE_MODEL"] == "gp_paper", f"Unexpected IMUHOI_NOISE_MODEL={env['IMUHOI_NOISE_MODEL']}"

    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(hook_dir), str(ws)]
    if existing_pp:
        for p in existing_pp.split(":"):
            if p and p not in pp_parts:
                pp_parts.append(p)
    env["PYTHONPATH"] = ":".join(pp_parts)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    resolved_cmd: list[str] = []
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok in CKPT_FLAGS and i + 1 < len(cmd):
            resolved_cmd.extend([tok, _resolve_glob_one(cmd[i + 1], ws)])
            i += 2
        else:
            resolved_cmd.append(tok)
            i += 1

    if args.expect_glob and "--resume_dir" not in resolved_cmd:
        resume_dir = _prepare_resume_dir(args.expect_glob, ws)
        if resume_dir is not None:
            print(f"[run_stage] Resuming from existing run directory: {resume_dir}", flush=True)
            resolved_cmd.extend(["--resume_dir", resume_dir])

    for out_flag in ("--output_json", "--sequence_records_json", "--frame_errors_npz"):
        if out_flag in resolved_cmd:
            idx = resolved_cmd.index(out_flag) + 1
            if idx < len(resolved_cmd):
                out_p = Path(resolved_cmd[idx])
                if not out_p.is_absolute():
                    out_p = ws / out_p
                out_p.parent.mkdir(parents=True, exist_ok=True)

    full_argv = [sys.executable, *resolved_cmd]
    print(f"[run_stage] exec: {' '.join(full_argv)}", flush=True)
    proc = subprocess.run(full_argv, cwd=str(ws), env=env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
