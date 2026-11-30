#!/usr/bin/env python3
"""Single-stream online latency of a paper row (measurement only, no repository code is changed).

Runs eval_batch_online.py with the exact command of a paper spec (paper_hpfix_20261118/specs/*.json), but with
one sequence per batch (--online_batch_size 1) and a given --online_chunk (1 = one window per published frame,
i.e. true streaming), on a few explicitly listed test sequences.  model.inference is timed with CUDA
synchronisation, and the progress callback gives the time of every published frame, from which the steady-state
cost per frame (after the warm-up block) is fitted.

    python time_online.py SPEC.json CHUNK OUT.json SEQ.pt [SEQ.pt ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(REPO))

spec_path, chunk, out_path, seq_paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
spec = json.load(open(spec_path))
argv = list(spec["argv"][2:])  # drop "python eval_batch_online.py"

DROP_WITH_VALUE = {"--output_json", "--sequence_records_json", "--frame_errors_npz", "--online_batch_size",
                   "--online_chunk", "--num_workers"}
clean, skip = [], False
for a in argv:
    if skip:
        skip = False
        continue
    if a in DROP_WITH_VALUE:
        skip = True
        continue
    if a == "--per_joint_rot_error":
        continue
    clean.append(a)
clean += ["--online_batch_size", "1", "--online_chunk", str(chunk), "--num_workers", "0"]
for p in seq_paths:
    clean += ["--sequence_path", p]

import eval_batch_online as E  # noqa: E402

records = []
params = {}
orig_group = E._run_batched_online_group


def timed_group(model, config, device, samples, **kw):
    if not params:
        for name in ("human_pose_module", "velocity_contact_module", "object_trans_module"):
            module = getattr(model, name, None)
            if module is not None:
                params[name] = int(sum(p.numel() for p in module.parameters()))
        params["total"] = int(sum(p.numel() for p in model.parameters()))
    inner = model.inference
    rec = {"T": [E._sample_seq_len(s) for s in samples], "marks": []}

    def inference(*a, **k):
        cb = k.get("online_progress_callback")

        def callback(completed, total):
            torch.cuda.synchronize()
            rec["marks"].append((int(completed), time.perf_counter()))
            if cb is not None:
                cb(completed, total)

        k["online_progress_callback"] = callback
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rec["t0"] = t0
        result = inner(*a, **k)
        torch.cuda.synchronize()
        rec["total_s"] = time.perf_counter() - t0
        return result

    model.inference = inference
    try:
        return orig_group(model, config, device, samples, **kw)
    finally:
        del model.inference
        records.append(rec)


E._run_batched_online_group = timed_group
sys.argv = ["eval_batch_online.py"] + clean
torch.backends.cudnn.benchmark = False
E.main()

summary = {"spec": spec_path, "chunk": int(chunk), "params": params, "sequences": []}
for rec in records:
    if "total_s" not in rec or len(rec["T"]) != 1:
        continue
    marks = np.array([(c, t - rec["t0"]) for c, t in rec["marks"]], dtype=np.float64)
    T = rec["T"][0]
    row = {"T": T, "published": int(marks[:, 0].max()) if len(marks) else 0, "total_s": rec["total_s"]}
    if len(marks):
        first = marks[0]
        row["warmup_frames"], row["warmup_s"] = int(first[0]), float(first[1])
        steady = marks[marks[:, 0] > first[0]]
        if len(steady) > 20:
            # least-squares slope of time over published frames after the warm-up block
            slope = np.polyfit(steady[:, 0], steady[:, 1], 1)[0]
            row["steady_ms_per_frame"] = float(slope * 1000.0)
            d = np.diff(steady[:, 1]) / np.maximum(np.diff(steady[:, 0]), 1) * 1000.0
            row["steady_ms_median"] = float(np.median(d))
            row["steady_ms_p95"] = float(np.percentile(d, 95))
    summary["sequences"].append(row)
vals = [r["steady_ms_per_frame"] for r in summary["sequences"] if "steady_ms_per_frame" in r]
if vals:
    summary["steady_ms_per_frame_mean"] = float(np.mean(vals))
    summary["steady_fps"] = float(1000.0 / np.mean(vals))
summary["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
summary["torch"] = torch.__version__
json.dump(summary, open(out_path, "w"), indent=1)
print(json.dumps(summary, indent=1))
