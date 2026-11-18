#!/usr/bin/env python
"""Summarize the 2026-11-10 OT combination search by replicate unit.

A replicate unit is (machine, training seed); every arm is compared with the full
(IMUHOI++ OT, v2_armrot_biclose) trained in the same unit:
  local/s42  : published local full (best = drift_b1 'ours' re-run, final = eval_extra.py final in
               ot_combo_20261110/local_ref) and runs under ot_combo_20261110/local/<ds>/<variant>_s42
  server/s42 : server OT-ablation full / learned_gate / no_closedloop (A100, 2026-11-02..07) and runs
               under ot_combo_20261110/formal/<ds>/<variant>_s42 (A100 pool)
  server/s43 : runs under ot_combo_20261110/formal/<ds>/<variant>_s43, including its own full
               (v2_armrot_biclose_s43); one GPU type per dataset
Online eval, unified 7/3 protocol, seed-42 test noise everywhere.

Per dataset: every row with sequence-paired deltas vs its unit's full and a 1000x sequence
bootstrap 95% interval (sequence sampling only, not training noise). The across-unit table
lists each unit's delta per arm and their mean; that spread is the training (seed/machine) noise.

    python scripts/ot_combo/summarize_combo.py [--datasets omomo hodome] [--md out.md] [--across_only]
        [--compare v2c_2fk_hoifused v2c_lg_static_biclose]   (paired B - A inside each unit)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/IMUHOI++/RNN_cano"
COMBO = RUNS / "ot_combo_20261110"
ABL = RUNS / "ot_ablation_20261102"
DATASETS = ("omomo", "behave", "imhd", "pahoi", "hodome")
FULL_VARIANT = "v2_armrot_biclose"
REF_VARIANT = {"full": FULL_VARIANT, "learned_gate": "v2abl_learned_gate64_nobiclose",
               "no_closedloop": "v2abl_no_closedloop_biclose"}
METRICS = (("obj", "obj_trans_err_fusion_published_cm"), ("hoi", "hoi_err_fusion_cm"),
           ("obj_bi", "obj_trans_err_bimanual"), ("hoi_bi", "hoi_err_bimanual"),
           ("obj_on", "obj_error_on_contact_cm"), ("obj_off", "obj_error_off_contact_cm"),
           ("jit", "obj_jitter"))
HEADLINE = ("obj_trans_err_fusion_published_cm", "hoi_err_fusion_cm")


def server_ref_dir(ds: str, row: str) -> Path:
    variant = REF_VARIANT[row]
    if ds == "omomo":
        if row == "full":
            return ABL / "omomo/full" / variant
        return ABL / "revisions/omomo_biclose_regroup_20261105/formal" / row / variant
    return ABL / "revisions/remaining4_new_settings_20261107/formal" / ds / row / variant


def load_records(path: Path, ds: str) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    return {r["seq_name"]: r for r in payload["datasets"][ds]}


def collect(ds: str) -> list[dict]:
    """Every available (arm, unit, ckpt tag, records) for one dataset."""
    rows = []

    def add(name, machine, seed, tag, rec):
        if rec:
            rows.append(dict(name=name, unit=f"{machine}/s{seed}", tag=tag, records=rec))

    for row in REF_VARIANT:
        d = server_ref_dir(ds, row)
        for tag in ("best", "final"):
            add(row, "server", 42, tag, load_records(d / f"eval_{ds}_{tag}_records.json", ds))
    for machine, base in (("server", COMBO / "formal" / ds), ("local", COMBO / "local" / ds)):
        if not base.is_dir():
            continue
        for run in sorted(p for p in base.iterdir() if p.is_dir()):
            variant, seed = run.name.rsplit("_s", 1)
            # Retrained reference variants keep the row names of the server ablation.
            name = next((row for row, v in REF_VARIANT.items() if v == variant), variant)
            for tag in ("best", "final"):
                add(name, machine, int(seed), tag,
                    load_records(run / variant / f"eval_{ds}_{tag}_records.json", ds))
    add("full", "local", 42, "best", load_records(RUNS / "drift_b1_20261110" / ds / "ours" / "records.json", ds))
    add("full", "local", 42, "final", load_records(COMBO / "local_ref" / ds / f"eval_{ds}_final_records.json", ds))
    return rows


def paired(ref: dict, alt: dict, key: str, rng) -> tuple[float, float, float, int]:
    names = [n for n in ref if n in alt]
    a = np.array([ref[n].get(key, np.nan) for n in names], float)
    b = np.array([alt[n].get(key, np.nan) for n in names], float)
    m = np.isfinite(a) & np.isfinite(b)
    d = b[m] - a[m]
    if not len(d):
        return np.nan, np.nan, np.nan, 0
    boots = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), int(m.sum())


def mean_metric(records: dict, key: str) -> float:
    values = np.array([r.get(key, np.nan) for r in records.values()], float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def summarize(ds: str, lines: list[str], across: dict, rel: dict, pairs, pair_out: dict) -> None:
    rows = collect(ds)
    rng = np.random.default_rng(0)
    lines.append(f"\n## {ds.upper()}\n")
    lines.append("| arm | unit | ckpt | " + " | ".join(k for k, _ in METRICS)
                 + " | Δobj vs unit full [95% CI] | ΔHOI vs unit full [95% CI] |")
    lines.append("|" + "---|" * (3 + len(METRICS) + 2))
    refs = {(r["unit"], r["tag"]): r for r in rows if r["name"] == "full"}
    for r in sorted(rows, key=lambda r: (r["unit"], r["tag"], r["name"] != "full", r["name"])):
        values = [mean_metric(r["records"], key) for _, key in METRICS]
        ref = refs.get((r["unit"], r["tag"]))
        deltas = ["—", "—"]
        if ref is not None and ref is not r:
            deltas = []
            for key in HEADLINE:
                d, lo, hi, _ = paired(ref["records"], r["records"], key, rng)
                star = "*" if (lo > 0 or hi < 0) else ""
                deltas.append(f"{d:+.2f} [{lo:+.2f},{hi:+.2f}]{star}")
                across.setdefault((ds, r["name"], r["tag"], key), {})[r["unit"]] = d
                rel.setdefault((ds, r["name"], r["tag"], key), {})[r["unit"]] = (
                    100.0 * d / mean_metric(ref["records"], key))
        lines.append(f"| {r['name']} | {r['unit']} | {r['tag']} | " + " | ".join(f"{v:.2f}" for v in values)
                     + " | " + " | ".join(deltas) + " |")
    # Direct arm-vs-arm comparison inside each unit (same sequences, same machine/seed).
    by = {(r["unit"], r["tag"], r["name"]): r for r in rows}
    for a, b in pairs:
        for (unit, tag, name), rb in by.items():
            ra = by.get((unit, tag, a))
            if name != b or ra is None:
                continue
            for key in HEADLINE:
                pair_out.setdefault((ds, a, b, tag, key), {})[unit] = paired(ra["records"], rb["records"], key, rng)[:3]


def across_units(datasets, across: dict, lines: list[str]) -> None:
    units = sorted({u for v in across.values() for u in v})
    arms = sorted({k[1] for k in across})
    lines.append("\n## Across replicate units (Δ vs the unit's own full; obj / HOI, cm)\n")
    lines.append("| dataset | arm | ckpt | " + " | ".join(units) + " | mean | n |")
    lines.append("|" + "---|" * (3 + len(units) + 2))
    for ds in datasets:
        for arm in arms:
            for tag in ("best", "final"):
                obj = across.get((ds, arm, tag, HEADLINE[0]), {})
                hoi = across.get((ds, arm, tag, HEADLINE[1]), {})
                if not obj:
                    continue
                cells = [f"{obj[u]:+.2f} / {hoi[u]:+.2f}" if u in obj else "" for u in units]
                mean = f"{np.mean(list(obj.values())):+.2f} / {np.mean(list(hoi.values())):+.2f}"
                lines.append(f"| {ds} | {arm} | {tag} | " + " | ".join(cells) + f" | {mean} | {len(obj)} |")


def relative_summary(datasets, rel: dict, lines: list[str]) -> None:
    """Mean over units of the relative change vs the unit's full, per dataset, and the
    equal-weight mean over the datasets that have the arm."""
    arms = sorted({k[1] for k in rel})
    lines.append("\n## Relative change vs the unit's full (%; mean over units; obj / HOI)\n")
    lines.append("| arm | ckpt | " + " | ".join(datasets) + " | dataset mean |")
    lines.append("|" + "---|" * (2 + len(datasets) + 1))
    for arm in arms:
        for tag in ("best", "final"):
            cells, means_o, means_h = [], [], []
            for ds in datasets:
                obj = rel.get((ds, arm, tag, HEADLINE[0]), {})
                hoi = rel.get((ds, arm, tag, HEADLINE[1]), {})
                if not obj:
                    cells.append("")
                    continue
                mo, mh = np.mean(list(obj.values())), np.mean(list(hoi.values()))
                means_o.append(mo); means_h.append(mh)
                cells.append(f"{mo:+.1f} / {mh:+.1f} ({len(obj)})")
            if means_o:
                mean = f"{np.mean(means_o):+.1f} / {np.mean(means_h):+.1f} [{len(means_o)} ds]"
                lines.append(f"| {arm} | {tag} | " + " | ".join(cells) + f" | {mean} |")


def pair_summary(datasets, pairs, pair_out: dict, lines: list[str]) -> None:
    for a, b in pairs:
        units = sorted({u for k, v in pair_out.items() if k[1] == a and k[2] == b for u in v})
        if not units:
            continue
        lines.append(f"\n## {b} − {a}, paired inside each unit (cm; obj / HOI; * = 95% CI excludes 0)\n")
        lines.append("| dataset | ckpt | " + " | ".join(units) + " | mean |")
        lines.append("|" + "---|" * (2 + len(units) + 1))
        for ds in datasets:
            for tag in ("best", "final"):
                obj = pair_out.get((ds, a, b, tag, HEADLINE[0]), {})
                hoi = pair_out.get((ds, a, b, tag, HEADLINE[1]), {})
                if not obj:
                    continue
                def cell(v):
                    d, lo, hi = v
                    return f"{d:+.2f}{'*' if (lo > 0 or hi < 0) else ''}"
                cells = [f"{cell(obj[u])} / {cell(hoi[u])}" if u in obj else "" for u in units]
                mean = f"{np.mean([v[0] for v in obj.values()]):+.2f} / {np.mean([v[0] for v in hoi.values()]):+.2f}"
                lines.append(f"| {ds} | {tag} | " + " | ".join(cells) + f" | {mean} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--across_only", action="store_true")
    parser.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"),
                        help="paired B - A inside each unit (repeatable); default: the two candidate routes")
    args = parser.parse_args()
    pairs = [tuple(p) for p in (args.compare or [("v2c_2fk_hoifused", "v2c_lg_static_biclose")])]
    lines = ["# OT combination search: online results (cm; jitter mm/frame²)",
             "", "* = 95% sequence-bootstrap interval excludes 0. Deltas are vs the full of the same "
             "replicate unit (machine/seed), same checkpoint tag."]
    across: dict = {}
    rel: dict = {}
    pair_out: dict = {}
    per_ds: list[str] = []
    for ds in args.datasets:
        summarize(ds, per_ds, across, rel, pairs, pair_out)
    if not args.across_only:
        lines += per_ds
    across_units(args.datasets, across, lines)
    relative_summary(args.datasets, rel, lines)
    pair_summary(args.datasets, pairs, pair_out, lines)
    text = "\n".join(lines) + "\n"
    print(text)
    if args.md:
        args.md.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
