#!/usr/bin/env python3
"""Paper figure: top-down object trajectories of every compared method against the ground truth, five datasets.

    python scripts/bev_traj/plot_bev.py                      # object trajectories (paper figure)
    python scripts/bev_traj/plot_bev.py --what root          # the same sequences, human root trajectories
    python scripts/bev_traj/plot_bev.py --alternatives       # the second-choice sequences (ALTERNATIVES), same layout
    python scripts/bev_traj/plot_bev.py --sheet omomo        # candidate sheets of one dataset (for choosing PICKS)

Rows: datasets, one test sequence each.  Columns: the compared methods.  Each panel draws the ground-truth path (grey
band) and the method's published path (coloured line) in the horizontal plane; all panels of a row share one window.
The number is the method's Obj Err (Root Err with ``--what root``) on that sequence.

Window of a row: centred on the ground-truth path and large enough for the whole path of every method, but at most
``CLIP`` times the half-extent of the ground-truth path.  A path that leaves this window is cut at the border.

Sequence choice.  The sequences are qualitative examples picked by eye (``PICKS``) among candidates that a score
ranks: the ground-truth path has to be readable from above (large and little self-overlap) and IMUHOI++ has to be
closer to it than every other method by a margin that is visible at the scale of the path (``candidates``).
``selection_<what>.json`` records, for every pick, where each method's error on it lies in that method's test-set
distribution.  The trajectories come from ``export_trajectories.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TRAJ = ROOT / "outputs/IMUHOI++/RNN_cano/bev_traj_20261122"
OUT = ROOT / "experiments/17_topdown_trajectories"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
WIDTH = 7.16
DATASETS = {"omomo": "OMOMO", "imhd": "IMHD", "behave": "BEHAVE", "hodome": "HODOME", "pahoi": "PAHOI"}
# Table order.  IMUHOI / IMUHOI++ keep their colours of the other figures; each panel holds one method, so the hues
# only have to stand apart from the grey ground truth.
METHODS = {"dip18": ("DIP*", "#6250d6"), "tip": ("TIP*", "#e34948"), "transpose": ("TransPose*", "#008300"),
           "globalpose": ("GlobalPose*", "#eb6834"), "imuhoi": ("IMUHOI", "#eda100"), "ours": ("IMUHOI++", "#2a78d6")}
GT_COLOR, INK, INK2 = "#b9b8b2", "#0b0b0b", "#52514e"
CLIP = 1.8
FPS = 30
# One sequence per dataset, chosen by eye among the scored candidates (see the module docstring and the README).
PICKS = {"omomo": "2652", "imhd": "20230901__20230901_songzn_suitcase__suitcase_lefthand_carry",
         "behave": "Date05_Sub06_backpack_hand", "hodome": "subject09_pan", "pahoi": "1_290"}
# Second choices, drawn by --alternatives for comparison (README: what each of them trades against the pick).
ALTERNATIVES = {"omomo": "2652", "imhd": "20230901__20230901_songzn_suitcase__suitcase_lefthand_carry", "pahoi": "1_143"}


def load(ds: str) -> dict:
    """method -> {sequence: {root_pred, obj_pred, root_gt, obj_gt}} and the per-sequence Obj Err."""
    out = {}
    for method in METHODS:
        path = TRAJ / ds / f"{method}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as npz:
            z = {k: npz[k] for k in npz.files}             # read every array once (an NpzFile re-reads on each access)
        off = z["offsets"]
        out[method] = {"err": dict(zip(map(str, z["seq_name"]), z["obj_err_seq_cm"].tolist())),
                       "seq": {str(name): {k: z[k][off[i]:off[i + 1]] for k in ("root_pred", "obj_pred", "root_gt", "obj_gt")}
                               for i, name in enumerate(z["seq_name"])}}
    return out


def candidates(data: dict) -> list[dict]:
    """Every test sequence with the quantities that decide how well it reads from above, best first.

    extent        diagonal of the bounding box of the ground-truth object path (horizontal plane)
    overlap       path length / extent: 1 for a straight walk, about 3 for one loop, large for motion on the spot
    ours_rel      Obj Err of IMUHOI++ relative to the extent (how closely its path follows the band)
    margin_rel    (smallest Obj Err of the other methods - Obj Err of IMUHOI++) / extent
    The score is ``margin_rel`` for sequences on which IMUHOI++ stays within a tenth of the extent; the percentile of
    every method's error within its own test-set distribution is kept to show how typical a sequence is.
    """
    methods = list(data)
    names = sorted(set.intersection(*[set(data[m]["err"]) for m in methods]))
    errors = np.array([[data[m]["err"][n] for m in methods] for n in names])
    rank = (np.argsort(np.argsort(errors, axis=0), axis=0) + 0.5) / len(names)
    rows = []
    for i, n in enumerate(names):
        gt = data[methods[0]]["seq"][n]["obj_gt"][:, [0, 2]]
        extent = float(np.linalg.norm(gt.max(0) - gt.min(0)))
        path = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
        err = dict(zip(methods, errors[i].tolist()))
        others = min(v for m, v in err.items() if m != "ours")
        rows.append({"sequence": n, "frames": int(len(gt)), "extent_m": extent, "overlap": path / max(extent, 1e-6),
                     "obj_err_cm": err, "rank_percentile": dict(zip(methods, rank[i].tolist())),
                     "ours_rel": err["ours"] / 100 / max(extent, 1e-6),
                     "margin_rel": (others - err["ours"]) / 100 / max(extent, 1e-6)})
    for r in rows:
        r["score"] = r["margin_rel"] if r["ours_rel"] <= 0.1 else -1.0
    return sorted(rows, key=lambda r: -r["score"])


def scale_bar_corner(points: np.ndarray, centre: np.ndarray, half: float, length: float):
    """Corner for the scale bar of a panel: the one that covers the fewest trajectory points (top left if free).

    Returns the left end of the bar in axes units and whether its label goes below the bar."""
    ax_x = (points[:, 0] - (centre[0] - half)) / (2 * half)
    ax_y = ((centre[1] + half) - points[:, 1]) / (2 * half)          # the y axis of the panels is inverted
    options = ((0.05, 0.93, True), (0.05, 0.07, False), (0.95 - length, 0.93, True))
    covered = []
    for x0, y0, below in options:
        lo, hi = (y0 - 0.13, y0 + 0.03) if below else (y0 - 0.03, y0 + 0.13)
        covered.append(int(((ax_x > x0 - 0.03) & (ax_x < x0 + length + 0.03) & (ax_y > lo) & (ax_y < hi)).sum()))
    return options[int(np.argmin(covered))]


def draw_row(fig, gs, row: int, data: dict, name: str, key: str, methods: list, label: str, titles: bool) -> dict:
    """One sequence: a panel per method, common window.  Returns the errors on the frames all methods publish."""
    gt = data[methods[0]]["seq"][name][f"{key}_gt"]
    n = min(len(data[m]["seq"][name][f"{key}_pred"]) for m in methods)     # the baselines keep the last 10 frames
    n = min(n, len(gt))
    gt2 = gt[:n][:, [0, 2]]
    preds = {m: data[m]["seq"][name][f"{key}_pred"][:n][:, [0, 2]] for m in methods}
    errs = {m: float(np.linalg.norm(data[m]["seq"][name][f"{key}_pred"][:n] - gt[:n], axis=1).mean() * 100) for m in methods}
    centre = (gt2.max(0) + gt2.min(0)) / 2
    gt_half = float(np.abs(gt2 - centre).max())
    reach = max(float(np.abs(p - centre).max()) for p in [gt2, *preds.values()])
    half = 1.05 * min(reach, CLIP * gt_half)
    for col, m in enumerate(methods):
        title, color = METHODS[m]
        ax = fig.add_subplot(gs[row, col])
        ax.plot(gt2[:, 0], gt2[:, 1], color=GT_COLOR, linewidth=2.4, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        p = preds[m]
        ax.plot(p[:, 0], p[:, 1], color=color, linewidth=0.75, solid_joinstyle="round", zorder=3)
        ax.scatter(*gt2[0], s=14, marker="^", color=INK, zorder=5, linewidths=0)
        ax.scatter(*gt2[-1], s=11, marker="s", color=INK, zorder=5, linewidths=0)
        ax.scatter(*p[-1], s=13, marker="o", facecolor=color, edgecolor="white", linewidths=0.5, zorder=6)
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] + half, centre[1] - half)      # y is up: seen from above, +z points down the page
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#c9c8c2")
            side.set_linewidth(0.6)
        # DIP is evaluated with the ground-truth root translation (as in the tables): its root path is the GT.
        note = "GT root" if key == "root" and m == "dip18" else f"{errs[m]:.1f} cm"
        ax.text(0.96, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK, zorder=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))     # stays readable over a path
        if titles:
            ax.set_title(title, fontsize=8, pad=3)
        if col == 0:
            ax.set_ylabel(f"{label}\n{n / FPS:.0f} s", fontsize=8, labelpad=3)
            bar = 0.5 if half < 1.4 else 1.0 if half < 4 else 2.0
            length = bar / (2 * half)                      # in axes units
            x0, y0, below = scale_bar_corner(np.concatenate([gt2, p]), centre, half, length)
            ax.plot([x0, x0 + length], [y0, y0], transform=ax.transAxes, color=INK, linewidth=1.0,
                    solid_capstyle="butt", zorder=7)
            ax.text(x0 + length / 2, y0 - 0.025 if below else y0 + 0.02, f"{bar:g} m", transform=ax.transAxes,
                    ha="center", va="top" if below else "bottom", fontsize=6, color=INK)
    return {"errors_shown_cm": errs, "frames_shown": int(n), "clipped": [m for m in methods
            if float(np.abs(preds[m] - centre).max()) > half]}


def grid(rows: int, methods: list, legend: bool = True):
    panel = (WIDTH - 0.36) / len(methods)
    fig = plt.figure(figsize=(WIDTH, panel * rows + 0.58), facecolor="white")
    gs = fig.add_gridspec(rows, len(methods), left=0.045, right=0.997, top=1 - 0.22 / fig.get_figheight(),
                          bottom=0.30 / fig.get_figheight(), hspace=0.06, wspace=0.05)
    if legend:
        handles = [plt.Line2D([], [], color=GT_COLOR, linewidth=2.4, label="ground truth"),
                   plt.Line2D([], [], color=INK2, linewidth=0.75, label="estimate (method color)"),
                   plt.Line2D([], [], marker="^", linestyle="", color=INK, markersize=3.5, label="start"),
                   plt.Line2D([], [], marker="s", linestyle="", color=INK, markersize=3.0, label="ground-truth end"),
                   plt.Line2D([], [], marker="o", linestyle="", color=INK2, markersize=3.2, label="estimated end")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.0), ncol=5, frameon=False, fontsize=7,
                   handlelength=1.6, columnspacing=1.5)
    return fig, gs


def sheet(ds: str, top: int, per_page: int, key: str, names: list | None) -> None:
    """Candidate sheets of one dataset: the best-scored sequences (or the named ones), ``per_page`` rows per image."""
    data = load(ds)
    methods = [m for m in METHODS if m in data]
    cands = candidates(data)
    table = {c["sequence"]: c for c in cands}
    chosen = [table[n] for n in names] if names else cands[:top]
    out = OUT / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{ds}] {len(cands)} sequences; columns: score extent(m) overlap ours_rel | Obj Err (cm) "
          + " ".join(METHODS[m][0] for m in methods))
    for k, c in enumerate(chosen):
        print(f"{k:3d} {c['sequence'][:62]:62s} {c['score']:6.2f} {c['extent_m']:5.2f} {c['overlap']:6.1f} {c['ours_rel']:5.2f} | "
              + " ".join(f"{c['obj_err_cm'][m]:6.1f}" for m in methods))
    for page in range(0, len(chosen), per_page):
        part = chosen[page:page + per_page]
        fig, gs = grid(len(part), methods, legend=False)
        for row, c in enumerate(part):
            draw_row(fig, gs, row, data, c["sequence"], key, methods, f"#{page + row}", titles=row == 0)
        path = out / f"{ds}_{key}_{page // per_page:02d}.png"
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        print("saved", path)
    (out / f"{ds}_candidates.json").write_text(json.dumps(cands, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=("obj", "root"), default="obj")
    ap.add_argument("--name", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--sheet", choices=list(DATASETS), help="draw candidate sheets of this dataset instead of the figure")
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--per_page", type=int, default=8)
    ap.add_argument("--sequences", nargs="+", help="with --sheet: draw these sequences instead of the best-scored")
    ap.add_argument("--alternatives", action="store_true", help="draw ALTERNATIVES instead of PICKS")
    ap.add_argument("--pick", nargs="+", default=[], metavar="DATASET=SEQUENCE", help="replace a pick for this run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    key = args.what
    if args.sheet:
        sheet(args.sheet, args.top, args.per_page, key, args.sequences)
        return
    chosen = dict(ALTERNATIVES if args.alternatives else PICKS, **dict(item.split("=", 1) for item in args.pick))
    args.datasets = [ds for ds in args.datasets if ds in chosen]
    data = {ds: load(ds) for ds in args.datasets}
    methods = [m for m in METHODS if all(m in data[ds] for ds in args.datasets)]
    missing = [m for m in METHODS if m not in methods]
    if missing:
        print("not exported yet, left out:", missing)
    fig, gs = grid(len(args.datasets), methods)
    picks = {}
    for row, ds in enumerate(args.datasets):
        subset = {m: data[ds][m] for m in methods}
        name = chosen[ds]
        info = next(c for c in candidates(subset) if c["sequence"] == name)
        info["sequences"] = len(set.intersection(*[set(subset[m]["err"]) for m in methods]))
        info.update(draw_row(fig, gs, row, subset, name, key, methods, DATASETS[ds], titles=row == 0))
        picks[ds] = info
        # The percentiles rank the Obj Err, by which the sequences are chosen; they are not printed for the root figure.
        rank = {m: f" (p{100 * info['rank_percentile'][m]:.0f})" if key == "obj" else "" for m in methods}
        print(f"[{ds}] {name}: object extent {info['extent_m']:.2f} m, overlap {info['overlap']:.1f}; "
              + " ".join(f"{METHODS[m][0]} {info['errors_shown_cm'][m]:.1f}{rank[m]}" for m in methods)
              + (f"; cut at the border: {info['clipped']}" if info["clipped"] else ""), flush=True)
    name = args.name or (("topdown_object_trajectories" if key == "obj" else "topdown_root_trajectories")
                         + ("_alternatives" if args.alternatives else ""))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    note = ("extent_m, overlap, obj_err_cm (whole sequence) and rank_percentile describe the object path and the Obj Err, "
            "by which the sequences are chosen; errors_shown_cm is the error of the drawn trajectory on the frames shown")
    record = "selection" + ("_alternatives" if args.alternatives else "") + f"_{key}.json"
    if not args.pick:                                      # an ad-hoc --pick run does not replace the record
        (OUT / record).write_text(json.dumps({"methods": methods, "clip": CLIP, "note": note, "picks": picks}, indent=1))
    print("saved", OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()
