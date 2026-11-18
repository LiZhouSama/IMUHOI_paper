#!/usr/bin/env python
"""B1 error drift: median / IQR error-vs-time curves, per-sequence drift slopes and horizon errors.

Input: drift_b1_20261110/<ds>/<run dir>/frames.npz written by run_drift_evals.py (per-frame object error,
hand-relative errors with GT contact masks, root error; cm). Only jobs whose verify.json says the run
reproduced its reference eval are used.

Since 2026-11-16 the paper rows use the NEW full OT (v2c_lg_static_biclose, seed 42, final checkpoints):
"ours" reads run dir ours_newfull and "imuhoivc" reads imuhoivc_newfull (ROW_DIR). IMU-HOI and our VC +
IMU-HOI OT do not contain our OT and are reused. Outputs are only the paper figures (long-sequence main
figure, cross rows, root diagnostic) and their tables; the old-full analysis is archived in
experiments/08_error_drift_curves/old_full_v2_armrot_biclose/.

Definitions (all per sequence first, then across sequences, i.e. sequences weigh equally):
- time bins of 1 s (30 frames). Object: mean error over the bin's frames (bin kept if >= 10 frames).
  HOI: mean over the bin's GT-contact hand observations (each contacting hand at each frame is one
  observation, exactly the published contact-palm HOI), bin kept if >= 5 observations.
- curve at bin b: median and IQR over the sequences that have bin b; plotted only while at least
  max(10, 20 % of the sequences) contribute (later bins are a shrinking, length-selected subset).
- drift slope: OLS slope of the per-frame error against the frame index, cm per 100 frames, fitted on
  frames >= 2 s (the first 2 s are the rise from the GT-initialised start, not drift). Object: needs
  >= 60 fitted frames. HOI: per-frame value = mean over contacting hands, fitted on contact frames only,
  needs >= 60 contact frames spanning >= 3 s.
- horizon error at t s: the sequence's error in the 1 s bin [t-1, t) s; reported where the curve rule
  above holds.
- paired comparison: difference of the across-sequence medians (row - reference) with a 95 % sequence
  bootstrap interval (2000 resamples, same resamples for every row of a dataset).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "outputs/IMUHOI++/RNN_cano/drift_b1_20261110"
OUT_DIR = ROOT / "experiments/08_error_drift_curves"
FPS = 30
BIN = 30
TRANSIENT = 60
DATASETS = ("omomo", "behave", "imhd", "pahoi", "hodome")
DS_LABEL = {"omomo": "OMOMO", "behave": "BEHAVE", "imhd": "IMHD", "pahoi": "PAHOI", "hodome": "HODome"}
LONG = ("behave", "imhd", "hodome")
SHORT = ("omomo", "pahoi")
HORIZONS_S = (5, 10, 30, 45)
ROW_LABEL = {
    "ours": "IMUHOI++ (ours)",
    "imuhoi3b": "IMU-HOI",
    "srv_full": "IMUHOI++ (server retrain)",
    "no_closedloop": "w/o closed loop",
    "learned_gate": "learned gate, no static",
    "imuhoivc": "IMU-HOI VC + our OT",
    "ourvc_imuhoiot": "our VC + IMU-HOI OT",
}
# Display row -> run directory under RUN_ROOT (rows not listed use their own name).
ROW_DIR = {"ours": "ours_newfull", "imuhoivc": "imuhoivc_newfull"}
PAPER_ROWS = ("ours", "imuhoi3b", "imuhoivc", "ourvc_imuhoiot")
# Paired reference of every row (the row differs from it in one module group).
REFERENCE = {"imuhoi3b": "ours", "imuhoivc": "ours", "ourvc_imuhoiot": "imuhoi3b",
             "no_closedloop": "srv_full", "learned_gate": "srv_full"}
# Categorical slots of the reference palette (dataviz skill), fixed per entity across all figures.
COLOR = {"ours": "#2a78d6", "srv_full": "#2a78d6", "imuhoi3b": "#eb6834", "no_closedloop": "#1baf7a",
         "learned_gate": "#eda100", "imuhoivc": "#e87ba4", "ourvc_imuhoiot": "#6250d6"}
N_BOOT = 2000


def load_row(ds: str, row: str):
    job_dir = RUN_ROOT / ds / ROW_DIR.get(row, row)
    verify = job_dir / "verify.json"
    if not verify.is_file() or not json.loads(verify.read_text())["reproduced"]:
        return None
    z = np.load(job_dir / "frames.npz")
    offsets = z[f"{ds}/offsets"]
    names = [str(name) for name in z[f"{ds}/seq_name"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{ds}/{row}: duplicate sequence names")
    seqs = {}
    for index, name in enumerate(names):
        a, b = offsets[index], offsets[index + 1]
        seqs[name] = {"obj": z[f"{ds}/obj_err_cm"][a:b].astype(np.float64),
                      "root": z[f"{ds}/root_err_cm"][a:b].astype(np.float64),
                      "rel": z[f"{ds}/hoi_rel_err_cm"][a:b].astype(np.float64),
                      "contact": z[f"{ds}/gt_contact"][a:b].astype(bool)}
    return seqs


def binned(seq: dict, kind: str) -> np.ndarray:
    """Per-bin mean of one sequence (NaN where the bin lacks support)."""
    n_frames = len(seq["obj"])
    n_bins = int(np.ceil(n_frames / BIN))
    out = np.full(n_bins, np.nan)
    for b in range(n_bins):
        s = slice(b * BIN, min((b + 1) * BIN, n_frames))
        if kind == "hoi":
            values = seq["rel"][s][seq["contact"][s]]
            if values.size >= 5:
                out[b] = values.mean()
        else:
            values = seq[kind][s]
            if values.size >= 10:
                out[b] = values.mean()
    return out


def curve(seqs: dict, kind: str):
    """Median / quartiles across sequences per bin, cut where support drops below the rule."""
    per_seq = [binned(seq, kind) for seq in seqs.values()]
    n_bins = max(len(values) for values in per_seq)
    matrix = np.full((len(per_seq), n_bins), np.nan)
    for i, values in enumerate(per_seq):
        matrix[i, :len(values)] = values
    support = np.isfinite(matrix).sum(axis=0)
    min_support = max(10, int(np.ceil(0.2 * len(per_seq))))
    keep = support >= min_support
    last = int(np.nonzero(keep)[0].max()) + 1 if keep.any() else 0
    with np.errstate(all="ignore"):
        q25, q50, q75 = np.nanpercentile(matrix[:, :last], [25, 50, 75], axis=0)
    t = (np.arange(last) + 0.5) * BIN / FPS
    return {"t_s": t, "q25": q25, "median": q50, "q75": q75, "n": support[:last],
            "matrix": matrix, "min_support": min_support}


def slope(seq: dict, kind: str) -> float:
    frames = np.arange(len(seq["obj"]))
    if kind == "hoi":
        contact = seq["contact"]
        any_contact = contact.any(axis=1)
        values = np.where(contact, seq["rel"], 0.0).sum(axis=1) / np.maximum(contact.sum(axis=1), 1)
        mask = any_contact & (frames >= TRANSIENT)
        if mask.sum() < 60 or np.ptp(frames[mask]) < 3 * FPS:
            return np.nan
    else:
        values = seq[kind]
        mask = frames >= TRANSIENT
        if mask.sum() < 60:
            return np.nan
    x, y = frames[mask].astype(np.float64), values[mask]
    x = x - x.mean()
    return float(np.sum(x * (y - y.mean())) / np.sum(x * x) * 100.0)


def summarize(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"median": np.nan, "q25": np.nan, "q75": np.nan, "n": 0}
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return {"median": float(q50), "q25": float(q25), "q75": float(q75), "n": int(values.size)}


def paired_median_diff(a: np.ndarray, b: np.ndarray, boot_idx: np.ndarray) -> dict:
    """median(a) - median(b) over sequences valid in both, with a sequence-bootstrap 95 % interval."""
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 5:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "n": int(valid.sum())}
    diffs = []
    for idx in boot_idx:
        idx = idx[valid[idx]]
        diffs.append(np.median(a[idx]) - np.median(b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(np.median(a[valid]) - np.median(b[valid])), "lo": float(lo), "hi": float(hi),
            "n": int(valid.sum())}


def analyze(datasets, rows):
    data, metrics = {}, {}
    for ds in datasets:
        data[ds], metrics[ds] = {}, {}
        for row in rows:
            seqs = load_row(ds, row)
            if seqs is not None:
                data[ds][row] = seqs
        if not data[ds]:
            continue
        names = sorted(set.intersection(*[set(seqs) for seqs in data[ds].values()]))
        rng = np.random.default_rng(0)
        boot_idx = rng.integers(0, len(names), size=(N_BOOT, len(names)))
        per_seq = {}
        for row, seqs in data[ds].items():
            if set(seqs) != set(names):
                raise ValueError(f"{ds}/{row}: sequence set differs from the other rows")
            row_metrics = {"n_sequences": len(names)}
            per_seq[row] = {}
            for kind in ("obj", "hoi", "root"):
                slopes = np.array([slope(seqs[name], kind) for name in names])
                c = curve({name: seqs[name] for name in names}, kind)
                horizon = {}
                for h in HORIZONS_S:
                    b = h - 1
                    if b < len(c["t_s"]):
                        values = c["matrix"][:, b]
                        horizon[f"{h}s"] = summarize(values)
                        per_seq[row][(kind, f"{h}s")] = values
                    else:
                        horizon[f"{h}s"] = None
                per_seq[row][(kind, "slope")] = slopes
                seq_mean = np.array([seqs[name][kind].mean() if kind != "hoi" else
                                     (seqs[name]["rel"][seqs[name]["contact"]].mean()
                                      if seqs[name]["contact"].any() else np.nan) for name in names])
                row_metrics[kind] = {"slope_cm_per_100f": summarize(slopes), "horizon": horizon,
                                     "sequence_mean": float(np.nanmean(seq_mean)),
                                     "curve": {key: np.asarray(c[key]).tolist()
                                               for key in ("t_s", "q25", "median", "q75", "n")},
                                     "curve_min_support": c["min_support"]}
            metrics[ds][row] = row_metrics
        for row, ref in REFERENCE.items():
            if row in per_seq and ref in per_seq:
                comparison = {}
                for key, values in per_seq[row].items():
                    if key in per_seq[ref]:
                        comparison[f"{key[0]}_{key[1]}"] = paired_median_diff(values, per_seq[ref][key], boot_idx)
                metrics[ds][row]["vs_" + ref] = comparison
    return data, metrics


# ----------------------------------------------------------------------------------------------- figures
def plot_panels(metrics, datasets, rows, kinds, path, title_suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#8a8984",
                         "axes.linewidth": 0.6, "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "pdf.fonttype": 42, "ps.fonttype": 42})
    kind_label = {"obj": "Object error (cm)", "hoi": "HOI error (cm)", "root": "Root error (cm)"}
    fig, axes = plt.subplots(len(kinds), len(datasets), figsize=(2.35 * len(datasets) + 0.4, 1.95 * len(kinds) + 0.55),
                             squeeze=False, constrained_layout=True)
    for j, ds in enumerate(datasets):
        for i, kind in enumerate(kinds):
            ax = axes[i, j]
            ax.grid(True, axis="y", color="#e4e3df", linewidth=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for row in rows:
                if row not in metrics.get(ds, {}):
                    continue
                c = metrics[ds][row][kind]["curve"]
                t, med = np.asarray(c["t_s"]), np.asarray(c["median"])
                ax.fill_between(t, c["q25"], c["q75"], color=COLOR[row], alpha=0.16, linewidth=0)
                ax.plot(t, med, color=COLOR[row], linewidth=1.5, label=ROW_LABEL[row], solid_capstyle="round")
            ax.set_ylim(bottom=0)
            ax.set_xlim(left=0)
            if i == 0:
                n = metrics[ds][rows[0]]["n_sequences"] if rows[0] in metrics[ds] else ""
                ax.set_title(f"{DS_LABEL[ds]} ({n} seq.)", color="#0b0b0b")
            if i == len(kinds) - 1:
                ax.set_xlabel("Time since start (s)")
            if j == 0:
                ax.set_ylabel(kind_label[kind])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if labels:
        fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ tables
def fmt(value, digits=2):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def fmt_iqr(s):
    if s is None or s["n"] == 0:
        return "—"
    return f"{fmt(s['median'])} [{fmt(s['q25'])}, {fmt(s['q75'])}]"


def fmt_diff(d):
    if d is None or not np.isfinite(d["diff"]):
        return "—"
    star = "*" if d["lo"] > 0 or d["hi"] < 0 else ""
    return f"{d['diff']:+.2f}{star} [{d['lo']:+.2f}, {d['hi']:+.2f}]"


def write_tables(metrics, datasets, rows):
    lines = ["# B1 误差漂移：斜率与固定时刻误差", "",
             "单元格：跨序列中位数 [Q1, Q3]。斜率 = 每个序列去掉前 2 s 后逐帧误差对帧号的 OLS 斜率（cm/100 帧）；"
             "HOI 斜率只用 GT 接触帧。固定时刻误差 = 序列在 [t-1, t) s 这一秒内的平均误差；该时刻仍有数据的序列"
             "不足 max(10, 20%) 时记为 —。", ""]
    for kind, name in (("obj", "物体误差"), ("hoi", "HOI 误差"), ("root", "根节点误差（诊断）")):
        lines += [f"## {name}", "",
                  "| 数据集 | 行 | 序列平均 (cm) | 斜率 (cm/100 帧) | " + " | ".join(f"{h} s" for h in HORIZONS_S) + " |",
                  "|---|---|---:|---:|" + "---:|" * len(HORIZONS_S)]
        for ds in datasets:
            for row in rows:
                if row not in metrics.get(ds, {}):
                    continue
                m = metrics[ds][row][kind]
                cells = [DS_LABEL[ds], ROW_LABEL[row], fmt(m["sequence_mean"]), fmt_iqr(m["slope_cm_per_100f"])]
                cells += [fmt_iqr(m["horizon"][f"{h}s"]) for h in HORIZONS_S]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## 配对比较（行 − 参照行，中位数之差，序列 bootstrap 95% 区间，* = 区间不含 0）", "",
              "| 数据集 | 行 | 参照 | 物体斜率 | HOI 斜率 | " + " | ".join(f"物体 {h} s" for h in HORIZONS_S) + " |",
              "|---|---|---|---:|---:|" + "---:|" * len(HORIZONS_S)]
    for ds in datasets:
        for row in rows:
            ref = REFERENCE.get(row)
            comparison = metrics.get(ds, {}).get(row, {}).get(f"vs_{ref}")
            if not comparison:
                continue
            cells = [DS_LABEL[ds], ROW_LABEL[row], ROW_LABEL[ref], fmt_diff(comparison.get("obj_slope")),
                     fmt_diff(comparison.get("hoi_slope"))]
            cells += [fmt_diff(comparison.get(f"obj_{h}s")) for h in HORIZONS_S]
            lines.append("| " + " | ".join(cells) + " |")
    (OUT_DIR / "drift_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paper_table(metrics, rows):
    """Compact LaTeX: median drift slope (obj / HOI) per dataset, plus object error at 10 s and 30 s."""
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{DS_LABEL[ds]}}}" for ds in DATASETS)
    lines = [r"\begin{tabular}{l" + "rr" * len(DATASETS) + "}", r"\toprule",
             rf"Method & {head} \\",
             " & " + " & ".join(["Obj & HOI"] * len(DATASETS)) + r" \\", r"\midrule"]
    for row in rows:
        cells = [ROW_LABEL[row]]
        for ds in DATASETS:
            m = metrics.get(ds, {}).get(row)
            for kind in ("obj", "hoi"):
                cells.append(fmt(m[kind]["slope_cm_per_100f"]["median"]) if m else "--")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "drift_slope_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_horizon_table(metrics, rows=("ours", "imuhoi3b"), horizons=(10, 30, 45)):
    """Main-text LaTeX for the long datasets: median slope plus median error at fixed horizons.

    The slope alone misleads where a method saturates early (IMU-HOI on IMHD), so the horizon errors
    sit next to it.  The lower median of the compared rows is bolded per column and dataset.
    """
    cols = [("obj", "slope")] + [("obj", h) for h in horizons] + [("hoi", "slope")] + [("hoi", h) for h in horizons]
    n_side = 1 + len(horizons)
    lines = [r"\begin{tabular}{ll" + "r" * len(cols) + "}", r"\toprule",
             rf" & & \multicolumn{{{n_side}}}{{c}}{{Object error}} & \multicolumn{{{n_side}}}{{c}}{{HOI error}} \\",
             rf"\cmidrule(lr){{3-{2 + n_side}}} \cmidrule(lr){{{3 + n_side}-{2 + 2 * n_side}}}",
             "Dataset & Method & " + " & ".join(
                 "Slope" if key == "slope" else f"{key}\\,s" for _, key in cols) + r" \\", r"\midrule"]

    def value(ds, row, kind, key):
        m = metrics.get(ds, {}).get(row)
        if not m:
            return np.nan
        s = m[kind]["slope_cm_per_100f"] if key == "slope" else m[kind]["horizon"][f"{key}s"]
        return s["median"] if s and s["n"] else np.nan

    for i, ds in enumerate(LONG):
        for j, row in enumerate(rows):
            cells = [rf"\multirow{{{len(rows)}}}{{*}}{{{DS_LABEL[ds]}}}" if j == 0 else "", ROW_LABEL[row]]
            for kind, key in cols:
                # Least drift = slope closest to zero; errors: smallest.
                score = np.abs if key == "slope" else (lambda x: x)
                v = value(ds, row, kind, key)
                best = np.nanmin([score(value(ds, r, kind, key)) for r in rows])
                text = fmt(v)
                cells.append(rf"\textbf{{{text}}}" if np.isfinite(v) and score(v) == best else text)
            lines.append(" & ".join(cells) + r" \\")
        if i < len(LONG) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "drift_horizon_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(PAPER_ROWS)
    _, metrics = analyze(DATASETS, rows)
    missing = [f"{ds}/{row}" for ds in DATASETS for row in rows if row not in metrics.get(ds, {})]
    if missing:
        raise SystemExit(f"rows without a reproduced run: {missing}")
    (OUT_DIR / "drift_metrics.json").write_text(json.dumps(metrics, indent=1, default=float), encoding="utf-8")
    plot_panels(metrics, LONG, ["ours", "imuhoi3b"], ("obj", "hoi"), OUT_DIR / "drift_main_long.pdf")
    plot_panels(metrics, DATASETS, ["ours", "imuhoi3b", "imuhoivc", "ourvc_imuhoiot"], ("obj", "hoi"),
                OUT_DIR / "drift_cross_rows.pdf")
    plot_panels(metrics, DATASETS, ["ours", "imuhoi3b"], ("root",), OUT_DIR / "drift_root_diagnostic.pdf")
    write_tables(metrics, DATASETS, rows)
    write_paper_table(metrics, rows)
    write_horizon_table(metrics)
    print("written to", OUT_DIR)


if __name__ == "__main__":
    main()
