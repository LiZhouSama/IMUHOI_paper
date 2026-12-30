#!/usr/bin/env python3
"""Build leak-free OMOMO isolated (cross-subject + cross-object) and BEHAVE cross-subject manifests.

Also creates symlink views locally (and can recreate the exact same symlink views on a Colab VM
from the base `process/IMUHOI++cano/` directories without duplicating data uploads).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OMOMO_UNSEEN_SUBS = ("sub16", "sub17")
OMOMO_UNSEEN_OBJS = ("largebox", "smalltable", "floorlamp")
BEHAVE_UNSEEN_SUBS = ("Sub07", "Sub08")


def scan_omomo(root: Path) -> list[dict]:
    base = root / "process/IMUHOI++cano/processed_split_data_OMOMO_full"
    entries = []
    for sp in ("train", "test"):
        d = base / sp
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".pt"):
                entries.append((sp, fn, d / fn))

    pat = re.compile(rb"(sub\d+)_([a-zA-Z0-9]+)_\d+")

    def read_one(item):
        sp, fn, path = item
        with zipfile.ZipFile(path, "r") as zf:
            pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
            raw = zf.read(pkl)
        m = pat.search(raw)
        if not m:
            raise RuntimeError(f"Could not parse subject/object from {path}")
        return {
            "orig_split": sp,
            "filename": fn,
            "rel_path": f"process/IMUHOI++cano/processed_split_data_OMOMO_full/{sp}/{fn}",
            "subject": m.group(1).decode(),
            "object": m.group(2).decode(),
        }

    with ThreadPoolExecutor(max_workers=16) as ex:
        rows = list(ex.map(read_one, entries))
    return rows


def build_omomo_manifest(root: Path) -> dict:
    rows = scan_omomo(root)
    unseen_subs = set(OMOMO_UNSEEN_SUBS)
    unseen_objs = set(OMOMO_UNSEEN_OBJS)

    splits = {
        "train": [],
        "test": [],
        "test_unseen_sub": [],
        "test_unseen_obj": [],
        "test_unseen_both": [],
    }
    for r in rows:
        is_us = r["subject"] in unseen_subs
        is_uo = r["object"] in unseen_objs
        if not is_us and not is_uo:
            splits["train"].append(r)
        else:
            splits["test"].append(r)
            if is_us and is_uo:
                splits["test_unseen_both"].append(r)
            elif is_us:
                splits["test_unseen_sub"].append(r)
            else:
                splits["test_unseen_obj"].append(r)

    # Strict zero-leakage assertions
    tr_subs = {r["subject"] for r in splits["train"]}
    tr_objs = {r["object"] for r in splits["train"]}
    assert tr_subs.isdisjoint(unseen_subs), f"Subject leak: {tr_subs & unseen_subs}"
    assert tr_objs.isdisjoint(unseen_objs), f"Object leak: {tr_objs & unseen_objs}"
    assert len(splits["train"]) + len(splits["test"]) == len(rows)
    assert (
        len(splits["test_unseen_sub"])
        + len(splits["test_unseen_obj"])
        + len(splits["test_unseen_both"])
        == len(splits["test"])
    )

    return {
        "dataset": "omomo_iso",
        "body_model_type": "smplx",
        "unseen_subjects": list(OMOMO_UNSEEN_SUBS),
        "unseen_objects": list(OMOMO_UNSEEN_OBJS),
        "counts": {k: len(v) for k, v in splits.items()},
        "train_subjects": sorted(tr_subs),
        "train_objects": sorted(tr_objs),
        "files": {k: [r["rel_path"] for r in v] for k, v in splits.items()},
    }


def parse_behave_sub_obj(fn: str) -> tuple[str, str]:
    stem = fn[:-3] if fn.endswith(".pt") else fn
    parts = stem.split("_")
    sub = next((p for p in parts if p.startswith("Sub")), None)
    if sub is None:
        raise RuntimeError(f"Cannot parse BEHAVE subject from {fn}")
    obj = parts[2]
    return sub, obj


def build_behave_manifest(root: Path) -> dict:
    unseen_subs = set(BEHAVE_UNSEEN_SUBS)
    seg_base = root / "process/IMUHOI++cano/processed_seg_data_BEHAVE_full"
    full_base = root / "process/IMUHOI++cano/processed_split_data_BEHAVE"

    train_seg, test_seg = [], []
    tr_seg_subs, te_seg_subs = set(), set()
    tr_objs = set()
    for sp in ("train", "test"):
        d = seg_base / sp
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".pt"):
                continue
            sub, obj = parse_behave_sub_obj(fn)
            rel = f"process/IMUHOI++cano/processed_seg_data_BEHAVE_full/{sp}/{fn}"
            if sub in unseen_subs:
                test_seg.append(rel)
                te_seg_subs.add(sub)
            else:
                train_seg.append(rel)
                tr_seg_subs.add(sub)
                tr_objs.add(obj)

    train_full, test_full = [], []
    te_full_subs = set()
    for sp in ("train", "test"):
        d = full_base / sp
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".pt"):
                continue
            sub, _ = parse_behave_sub_obj(fn)
            rel = f"process/IMUHOI++cano/processed_split_data_BEHAVE/{sp}/{fn}"
            if sub in unseen_subs:
                test_full.append(rel)
                te_full_subs.add(sub)
            else:
                train_full.append(rel)

    assert tr_seg_subs.isdisjoint(te_seg_subs), f"BEHAVE seg subject leak: {tr_seg_subs & te_seg_subs}"
    assert tr_seg_subs.isdisjoint(te_full_subs), f"BEHAVE full subject leak: {tr_seg_subs & te_full_subs}"

    return {
        "dataset": "behave_xsub",
        "body_model_type": "smplh",
        "unseen_subjects": list(BEHAVE_UNSEEN_SUBS),
        "counts": {
            "train_seg": len(train_seg),
            "test_seg": len(test_seg),
            "train_full": len(train_full),
            "test_full": len(test_full),
        },
        "train_subjects": sorted(tr_seg_subs),
        "test_subjects": sorted(te_full_subs),
        "train_objects": sorted(tr_objs),
        "files": {
            "train_seg": train_seg,
            "test_seg": test_seg,
            "train_full": train_full,
            "test_full": test_full,
        },
    }


def materialize_symlinks(root: Path, split_root: Path, manifest: dict) -> None:
    ds_dir = split_root / manifest["dataset"]
    for split_name, rel_list in manifest["files"].items():
        sdir = ds_dir / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        existing = set(os.listdir(sdir))
        wanted = set()
        for rel in rel_list:
            src = (root / rel).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Missing source file: {src}")
            fn = src.name
            wanted.add(fn)
            dst = sdir / fn
            if dst.is_symlink() or dst.exists():
                if dst.resolve() != src:
                    dst.unlink()
                    dst.symlink_to(src)
            else:
                dst.symlink_to(src)
        for stale in existing - wanted:
            (sdir / stale).unlink()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI"))
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/outputs/IMUHOI++/tpami_rebuttal_20261214/splits"),
    )
    ap.add_argument("--from_manifest", type=Path, default=None, help="Materialize symlinks from existing manifest JSON")
    ap.add_argument("--only", choices=("all", "omomo_iso", "behave_xsub"), default="all")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.from_manifest is not None:
        m = json.loads(args.from_manifest.read_text(encoding="utf-8"))
        for key in ("omomo_iso", "behave_xsub"):
            if args.only in ("all", key) and key in m:
                materialize_symlinks(args.root, args.out_dir, m[key])
                print(f"Materialized {key}: {m[key]['counts']}", flush=True)
        return 0

    all_m = {}
    if args.only in ("all", "omomo_iso"):
        om = build_omomo_manifest(args.root)
        all_m["omomo_iso"] = om
        materialize_symlinks(args.root, args.out_dir, om)
        print("OMOMO_ISO:", json.dumps({k: v for k, v in om.items() if k != "files"}, indent=2), flush=True)
    if args.only in ("all", "behave_xsub"):
        bh = build_behave_manifest(args.root)
        all_m["behave_xsub"] = bh
        materialize_symlinks(args.root, args.out_dir, bh)
        print("BEHAVE_XSUB:", json.dumps({k: v for k, v in bh.items() if k != "files"}, indent=2), flush=True)

    mpath = args.out_dir / "splits_manifest.json"
    mpath.write_text(json.dumps(all_m, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
