#!/usr/bin/env python3
"""Analyse the B3 state-recovery runs (CPU only).

Response of event e at lag k (frames after the injection frame t0):
  r_e(k) = || x_pert(t0+k) - x_base(t0+k) || / ||d||     (x = closed-loop fused object state, pred_obj_trans)
r(0) = 1 by construction; r -> 0 means the displacement left the state, r ~ 1 means it is retained.
x_base is the unperturbed row of the same batch-run, so r measures only the injected displacement.

Also reported: excess object error (cm) vs GT, deviation of the per-hand FK candidates, of the fusion
weights and of the VC contact probabilities (closed-loop cross-talk), and for no-contact events the
residual just before / 1 s after the next GT contact onset.

    python scripts/state_recovery_b3/analyze_b3.py [--tag main] [--out experiments/10_state_recovery_b3]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "outputs/IMUHOI++/RNN_cano/state_recovery_b3_20261116"
DATASETS = ("omomo", "behave", "imhd", "hodome", "pahoi")
ROWS = ("full", "imuhoi", "wo_state")
ROW_LABEL = {"full": "IMUHOI++ (new full)", "imuhoi": "IMU-HOI", "wo_state": "w/o state modelling"}
LAGS = (1, 5, 15, 30, 90, 300)
FPS = 30.0


def load(npz_path):
    z = np.load(npz_path, allow_pickle=False)
    off = z["rows/offsets"]
    rows = {k[len("rows/"):]: z[k] for k in z.files if k.startswith("rows/") and k != "rows/offsets"}
    series = {k[len("series/"):]: z[k] for k in z.files if k.startswith("series/")}

    def get(key, i):
        return series[key][off[i]:off[i + 1]]

    baseline = {}
    for i, kind in enumerate(rows["kind"]):
        if kind == "baseline":
            baseline[str(rows["seq"][i])] = i
    return rows, get, baseline, json.loads(str(z["meta/spec"]))


def event_curves(npz_path, horizon):
    """Per event x variant: aligned arrays over k = 0..horizon (NaN past the sequence end)."""
    rows, get, baseline, spec = load(npz_path)
    pre = int(spec.get("pre", 10))
    out = []
    for i, kind in enumerate(rows["kind"]):
        if kind != "event":
            continue
        seq, t0, start = str(rows["seq"][i]), int(rows["t0"][i]), int(rows["start"][i])
        b = baseline[seq]
        k0 = t0 - start
        n = min(len(get("x_fused_raw", i)) - k0, horizon + 1)
        sl_p = slice(k0, k0 + n)
        sl_b = slice(t0, t0 + n)

        def pair(key):
            return get(key, i)[sl_p].astype(np.float64), get(key, b)[sl_b].astype(np.float64)

        xp, xb = pair("x_fused_raw")
        pre_dev = np.linalg.norm(get("x_fused_raw", i)[:k0] - get("x_fused_raw", b)[t0 - k0:t0], axis=-1)
        mag = float(np.linalg.norm(rows["offset_m"][i]))
        gt, _ = pair("x_gt_obj")

        def pad(v):
            full = np.full((horizon + 1,) + v.shape[1:], np.nan)
            full[:len(v)] = v
            return full

        dev = np.linalg.norm(xp - xb, axis=-1)
        cl_p, cl_b = pair("x_cand_l")
        cr_p, cr_b = pair("x_cand_r")
        wp, wb = pair("x_gate_w")
        pp, pb = pair("x_pred_contact")
        gc_full = get("gt_contact", b).astype(bool).any(-1)
        later = np.flatnonzero(gc_full[t0:])
        onsets = [k for k in later if k > 0 and not gc_full[t0 + k - 1]]
        out.append(dict(
            seq=seq, t0=t0, event=int(rows["event"][i]), variant=str(rows["variant"][i]),
            stratum=str(rows["stratum"][i]), mag=mag, n=n, pre_dev_max=float(pre_dev.max() if len(pre_dev) else 0.0),
            r=pad(dev / mag),
            excess_cm=pad((np.linalg.norm(xp - gt, axis=-1) - np.linalg.norm(xb - gt, axis=-1)) * 100.0),
            cand_l=pad(np.linalg.norm(cl_p - cl_b, axis=-1) / mag),
            cand_r=pad(np.linalg.norm(cr_p - cr_b, axis=-1) / mag),
            gate_l1=pad(np.nansum(np.abs(wp - wb), axis=-1)),
            contact_dev=pad(np.abs(pp[:, :2] - pb[:, :2]).max(-1)),
            contact_flip=pad(((pp[:, :2] >= 0.5) != (pb[:, :2] >= 0.5)).any(-1).astype(float)),
            w_imu0=float(wb[0, 2]) if wb.shape[1] > 2 else np.nan,
            next_onset=int(onsets[0]) if onsets else -1,
        ))
    return out


def first_below(r, level):
    idx = np.flatnonzero(r[1:] <= level)
    return float(idx[0] + 1) if len(idx) else np.nan


def summarize(events, horizon):
    r = np.stack([e["r"] for e in events])
    res = {"n": len(events)}
    for k in LAGS:
        if k <= horizon:
            col = r[:, k]
            ok = ~np.isnan(col)
            res[f"r{k}_med"] = float(np.median(col[ok])) if ok.any() else np.nan
            res[f"r{k}_q25"] = float(np.percentile(col[ok], 25)) if ok.any() else np.nan
            res[f"r{k}_q75"] = float(np.percentile(col[ok], 75)) if ok.any() else np.nan
            res[f"r{k}_n"] = int(ok.sum())
    # Crossing times only over events observable for >= 3 s, otherwise short tails
    # (e.g. OMOMO post-release events ending ~1 s after t0) count as "never".
    long_ev = [e for e in events if np.sum(np.isfinite(e["r"])) > 90]
    res["n_3s"] = len(long_ev)
    t50 = np.array([first_below(e["r"], 0.5) for e in long_ev]) if long_ev else np.array([np.nan])
    t10 = np.array([first_below(e["r"], 0.1) for e in long_ev]) if long_ev else np.array([np.nan])
    res["t50_med_s"] = float(np.nanmedian(t50) / FPS) if np.isfinite(t50).any() else np.nan
    res["never50_frac"] = float(np.mean(~np.isfinite(t50)))
    res["t10_med_s"] = float(np.nanmedian(t10) / FPS) if np.isfinite(t10).any() else np.nan
    res["never10_frac"] = float(np.mean(~np.isfinite(t10)))
    ex = np.stack([e["excess_cm"] for e in events])
    res["excess1s_cm"] = float(np.nanmedian(np.nanmean(ex[:, 1:31], axis=1)))
    res["gate_l1_1s"] = float(np.nanmedian(np.nanmean(np.stack([e["gate_l1"] for e in events])[:, 1:31], axis=1)))
    res["cand_max_1s"] = float(np.nanmedian(np.nanmax(np.maximum(
        np.stack([e["cand_l"] for e in events]), np.stack([e["cand_r"] for e in events]))[:, 1:31], axis=1)))
    flips = np.stack([e["contact_flip"] for e in events])
    res["contact_flip_frac_2_3s"] = float(np.nanmean(flips[:, 55:70]))
    res["contact_dev_max_3s"] = float(np.nanmedian(np.nanmax(np.stack([e["contact_dev"] for e in events])[:, 1:91], 1)))
    res["pre_dev_max_cm"] = float(max(e["pre_dev_max"] for e in events) * 100.0)
    return res


def cluster_bootstrap_diff(a_events, b_events, stat, n_boot=2000, seed=0):
    """Paired (same event id) difference stat(a) - stat(b), sequences resampled."""
    by_id_b = {e["event"]: e for e in b_events}
    pairs = [(a, by_id_b[a["event"]]) for a in a_events if a["event"] in by_id_b]
    if not pairs:
        return np.nan, np.nan, np.nan
    diffs = np.array([stat(a) - stat(b) for a, b in pairs])
    seqs = np.array([a["seq"] for a, _ in pairs])
    ok = np.isfinite(diffs)
    diffs, seqs = diffs[ok], seqs[ok]
    if not len(diffs):
        return np.nan, np.nan, np.nan
    groups = defaultdict(list)
    for d, s in zip(diffs, seqs):
        groups[s].append(d)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        vals = np.concatenate([groups[keys[p]] for p in pick])
        boots.append(np.mean(vals))
    return float(np.mean(diffs)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default=str(ROOT / "experiments/10_state_recovery_b3"))
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {}
    for ds in DATASETS:
        for row in ROWS:
            path = CAMPAIGN / "runs" / args.tag / ds / f"{row}.npz"
            if path.exists():
                data[(ds, row)] = event_curves(path, args.horizon)
    summary = []
    for (ds, row), events in data.items():
        for variant in sorted({e["variant"] for e in events}):
            for stratum in ("contact", "free"):
                sel = [e for e in events if e["variant"] == variant and e["stratum"] == stratum]
                if sel:
                    summary.append(dict(dataset=ds, row=row, variant=variant, stratum=stratum, **summarize(sel, args.horizon)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # Paired model comparisons on the same events (d20), mean r over 0.5-1 s and over 1-3 s.
    def window_mean(lo, hi):
        return lambda e: float(np.nanmean(e["r"][lo:hi + 1])) if np.isfinite(e["r"][lo:hi + 1]).any() else np.nan

    comps = []
    for ds in DATASETS:
        for other in ("imuhoi", "wo_state"):
            if (ds, "full") not in data or (ds, other) not in data:
                continue
            for stratum in ("contact", "free"):
                a = [e for e in data[(ds, "full")] if e["variant"] == "d20" and e["stratum"] == stratum]
                b = [e for e in data[(ds, other)] if e["variant"] == "d20" and e["stratum"] == stratum]
                for name, (lo, hi) in (("r_0.5-1s", (15, 30)), ("r_1-3s", (30, 90)), ("r_3-10s", (90, 300))):
                    mean, lo_ci, hi_ci = cluster_bootstrap_diff(a, b, window_mean(lo, hi))
                    comps.append(dict(dataset=ds, vs=other, stratum=stratum, window=name, diff=mean, lo=lo_ci, hi=hi_ci))
    (out / "paired.json").write_text(json.dumps(comps, indent=1))

    # Next-contact alignment for no-contact events (d20).
    align = []
    for (ds, row), events in data.items():
        sel = [e for e in events if e["variant"] == "d20" and e["stratum"] == "free"]
        if not sel:
            continue
        before, after, reached = [], [], 0
        for e in sel:
            k = e["next_onset"]
            if 0 < k and k + 30 <= args.horizon and np.isfinite(e["r"][k + 30]):
                reached += 1
                before.append(e["r"][k - 1])
                after.append(e["r"][k + 30])
        align.append(dict(dataset=ds, row=row, n=len(sel), reached=reached,
                          r_before_contact=float(np.median(before)) if before else np.nan,
                          r_1s_after_contact=float(np.median(after)) if after else np.nan))
    (out / "next_contact.json").write_text(json.dumps(align, indent=1))

    lines = ["# B3 state-recovery summary (auto-generated by scripts/state_recovery_b3/analyze_b3.py)", "",
             "r(k) = ||x_pert - x_base|| / ||d|| at lag k frames (30 fps); median [IQR] over events.", "",
             "Cells show `n<count>` when fewer events are still observable at that lag. t50/t10 and the never fractions use only events observable for > 3 s (n_3s).", "",
             "| dataset | model | var | stratum | n | r(1) | r(5) | r(15) | r(30) | r(90) | r(300) | n_3s | t50 s | never<0.5 | t10 s | never<0.1 | excess 0-1 s cm | gate L1 | flip 1.8-2.3 s | pre-dev cm |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        cells = []
        for k in LAGS:
            med = s.get(f"r{k}_med", np.nan)
            n_k = s.get(f"r{k}_n", 0)
            tail = f" n{n_k}" if n_k < s["n"] else ""
            cells.append("-" if not np.isfinite(med) else f"{med:.2f} [{s[f'r{k}_q25']:.2f},{s[f'r{k}_q75']:.2f}]{tail}")
        lines.append(f"| {s['dataset']} | {s['row']} | {s['variant']} | {s['stratum']} | {s['n']} | " + " | ".join(cells)
                     + f" | {s['n_3s']} | {s['t50_med_s']:.2f} | {s['never50_frac']:.2f} | {s['t10_med_s']:.2f} | {s['never10_frac']:.2f}"
                     f" | {s['excess1s_cm']:.2f} | {s['gate_l1_1s']:.3f} | {s['contact_flip_frac_2_3s']:.3f} | {s['pre_dev_max_cm']:.4f} |")
    lines += ["", "## Paired differences (new full - other), d20, mean r in window; sequence-cluster bootstrap 95% CI", "",
              "| dataset | vs | stratum | window | diff | CI |", "|---|---|---|---|---|---|"]
    for c in comps:
        lines.append(f"| {c['dataset']} | {c['vs']} | {c['stratum']} | {c['window']} | {c['diff']:+.3f} | [{c['lo']:+.3f}, {c['hi']:+.3f}] |")
    lines += ["", "## No-contact events (d20): residual just before / 1 s after the next GT contact onset", "",
              "| dataset | model | n | reached contact | r before | r 1 s after |", "|---|---|---|---|---|---|"]
    for a in align:
        lines.append(f"| {a['dataset']} | {a['row']} | {a['n']} | {a['reached']} | {a['r_before_contact']:.2f} | {a['r_1s_after_contact']:.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.plot:
        plot(data, out, args.horizon)


def plot(data, out, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"full": "#1f5fbf", "imuhoi": "#c0392b", "wo_state": "#7f8c8d"}
    t = np.arange(horizon + 1) / FPS
    for variant, name in (("d20", "recovery_d20"),):
        fig, axes = plt.subplots(2, len(DATASETS), figsize=(3.0 * len(DATASETS), 5.2), sharex=True, sharey=True)
        for c, ds in enumerate(DATASETS):
            for r_i, stratum in enumerate(("contact", "free")):
                ax = axes[r_i, c]
                for row in ROWS:
                    ev = [e for e in data.get((ds, row), []) if e["variant"] == variant and e["stratum"] == stratum]
                    if not ev:
                        continue
                    r = np.stack([e["r"] for e in ev])
                    keep = np.sum(~np.isnan(r), 0) >= max(5, 0.2 * len(ev))
                    med = np.where(keep, np.nanmedian(r, 0), np.nan)
                    q25 = np.where(keep, np.nanpercentile(r, 25, 0), np.nan)
                    q75 = np.where(keep, np.nanpercentile(r, 75, 0), np.nan)
                    ax.plot(t, med, color=colors[row], lw=1.6, label=f"{ROW_LABEL[row]} (n={len(ev)})")
                    ax.fill_between(t, q25, q75, color=colors[row], alpha=0.15, lw=0)
                ax.set_xscale("symlog", linthresh=1.0)
                ax.set_ylim(-0.02, 1.15)
                ax.axhline(0.5, color="k", lw=0.5, ls=":")
                ax.grid(alpha=0.25)
                if r_i == 0:
                    ax.set_title(ds.upper() if ds != "hodome" else "HODome")
                if c == 0:
                    ax.set_ylabel(("in contact" if stratum == "contact" else "no contact") + "\nretained fraction r")
                if r_i == 1:
                    ax.set_xlabel("time after injection (s)")
                ax.legend(fontsize=6, loc="upper right")
        fig.tight_layout()
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)

    # Magnitude linearity + filter mechanism for the new full.
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(3.0 * len(DATASETS), 5.2), sharex=True, sharey=True)
    vcol = {"d10": "#9ecae1", "d20": "#3182bd", "d40": "#08306b", "d20f": "#e6550d"}
    for c, ds in enumerate(DATASETS):
        for r_i, stratum in enumerate(("contact", "free")):
            ax = axes[r_i, c]
            for variant, color in vcol.items():
                ev = [e for e in data.get((ds, "full"), []) if e["variant"] == variant and e["stratum"] == stratum]
                if not ev:
                    continue
                r = np.stack([e["r"] for e in ev])
                keep = np.sum(~np.isnan(r), 0) >= max(5, 0.2 * len(ev))
                ax.plot(t, np.where(keep, np.nanmedian(r, 0), np.nan), color=color, lw=1.4,
                        label={"d20f": "20 cm, fused only"}.get(variant, variant.replace("d", "") + " cm"))
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_ylim(-0.02, 1.15)
            ax.grid(alpha=0.25)
            if r_i == 0:
                ax.set_title(ds.upper() if ds != "hodome" else "HODome")
            if c == 0:
                ax.set_ylabel(("in contact" if stratum == "contact" else "no contact") + "\nretained fraction r")
            if r_i == 1:
                ax.set_xlabel("time after injection (s)")
            ax.legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "full_magnitude_filter.pdf")
    fig.savefig(out / "full_magnitude_filter.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
