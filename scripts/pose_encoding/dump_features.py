#!/usr/bin/env python3
"""Dump the VC pose-encoder features of the paper main-table pipeline on the five test sets.

Each dataset is evaluated with its main-table command (``paper_hpfix_20261118/specs/main__full__<ds>.json``) through
``scripts/vc_probe/dump_vc_features.py``, whose class-level hooks let the features ride the online loop to the published
frame.  On top of that dump this script

* runs ``--n_random`` freshly initialised copies of the VC (same architecture and buffers, seeds 0..n-1) on the same
  inputs and keeps their boundary features (``rand_b_s<seed>``): the untrained-encoder control;
* keeps a few published outputs needed by the figures (HP joints, object / root trajectory, OT fusion weights);
* compares the evaluation JSON with the stored main-table evaluation (the hooks must not change any metric).

    python scripts/pose_encoding/dump_features.py                 # all five datasets, one after the other
    python scripts/pose_encoding/dump_features.py omomo behave    # a subset

Per sequence (``<out>/<ds>/features/<stem>.pt``, [T_published, D], fp16 features):
    feat_b (boundary features b_t), feat_in (group-encoder inputs), feat_grp, feat_hc, feat_om, feat_cpl,
    rand_b_s0 .. rand_b_s<n-1>, pred_hand_contact_prob, endpoint / anticipation probabilities and the keys in EXTRA.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs"
OUT = ROOT / "outputs/IMUHOI++/RNN_cano/pose_encoding_20261122"
DATASETS = ("omomo", "behave", "imhd", "pahoi", "hodome")
EXTRA = ("pred_joints_global", "pred_obj_trans", "root_trans_pred", "gating_weights", "gating_weights_5")
CHECK = ("obj_trans_err_fusion_refine", "hoi_err_fusion", "contact_f1_lhand", "contact_f1_rhand", "contact_f1_obj")
DROP_WITH_VALUE = ("--output_json", "--sequence_records_json", "--frame_errors_npz")


def worker(n_random: int, argv: list[str]) -> int:
    """One dataset in this process: patch the dump module, then run the unchanged online evaluation."""
    sys.path.insert(0, str(ROOT / "scripts/vc_probe"))
    import dump_vc_features as D

    D.PROB_KEYS = tuple(D.PROB_KEYS) + EXTRA
    base_forward = D._v5_forward

    def forward(self, data_dict, hp_out=None, velocity_only=False):
        out = base_forward(self, data_dict, hp_out=hp_out, velocity_only=velocity_only)
        if velocity_only or getattr(self, "_probe_inner", False):
            return out
        copies = getattr(self, "_probe_random_copies", None)
        if copies is None:
            copies = {}
            for seed in range(n_random):
                D.STATE["random_seed"] = seed
                clone = D._random_copy(self)
                clone._probe_inner = True
                copies[seed] = clone
            object.__setattr__(self, "_probe_random_copies", copies)  # not registered as submodules
        for seed, clone in copies.items():
            store = {}
            handles = D._register_v5_hooks(clone, store, "rand_")
            try:
                clone(data_dict, hp_out=hp_out)
            finally:
                for handle in handles:
                    handle.remove()
            out[f"rand_b_s{seed}"] = D._single(store, "rand_b").to(D.FEATURE_DTYPE)
        return out

    D._v5_forward = forward  # D.main() installs the module-level name on the VC class
    sys.argv = [sys.argv[0]] + argv
    return D.main()


def run(datasets: list[str], n_random: int, out_root: Path) -> int:
    failed = 0
    for ds in datasets:
        spec = json.loads((SPECS / f"main__full__{ds}.json").read_text())
        args, skip = [], False
        for a in spec["argv"][2:]:
            if skip:
                skip = False
            elif a in DROP_WITH_VALUE:
                skip = True
            else:
                args.append(a)
        out = out_root / ds
        out.mkdir(parents=True, exist_ok=True)
        if (out / "dump.done").exists():
            print(f"[{ds}] already done", flush=True)
            continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--n_random", str(n_random), "--",
               "--feature_dir", str(out / "features"), "--", *args, "--output_json", str(out / "eval.json")]
        start = time.time()
        with open(out / "run.log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            rc = subprocess.call(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        if rc != 0:
            failed += 1
            print(f"[{ds}] FAILED rc={rc} after {time.time() - start:.0f} s (see {out / 'run.log'})", flush=True)
            continue
        new = json.loads((out / "eval.json").read_text())["results"][ds]
        ref = json.loads(Path(spec["outputs"]["eval"]).read_text())["results"][ds]
        diffs = {k: abs(new[k] - ref[k]) for k in CHECK}
        ok = all(v <= (0.01 if "err" in k else 1e-4) for k, v in diffs.items())
        n = len(list((out / "features").glob("*.pt")))
        print(f"[{ds}] {time.time() - start:.0f} s, {n} sequences, reproduces the main-table eval: {ok} "
              + " ".join(f"{k}={new[k]:.4f} (diff {v:.4f})" for k, v in diffs.items()), flush=True)
        if ok:
            (out / "dump.done").write_text(json.dumps({"diffs": diffs, "n_random": n_random, "spec": spec["id"]}, indent=1))
        else:
            failed += 1
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--n_random", type=int, default=5, help="number of untrained VC copies (seeds 0..n-1)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    argv = sys.argv[1:]
    if "--worker" in argv:
        split = argv.index("--")
        own = ap.parse_args(argv[:split])
        return worker(own.n_random, argv[split + 1:])
    args = ap.parse_args(argv)
    return run(args.datasets, args.n_random, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
