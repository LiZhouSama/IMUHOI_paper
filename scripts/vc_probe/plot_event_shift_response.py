#!/usr/bin/env python3
"""A3 figure: error increase of IMUHOI++ vs. the timing error of contact onsets or releases (experiments/05).

Two curves per panel on ground-truth contact: every onset shifted (onset only) or every release shifted (release
only) by -30 / -15 / -10 / -5 / +5 / +10 / +15 / +30 frames (negative = early, positive = late; 0 = exact GT contact).
Bands are the sequence-bootstrap 95 % intervals. The dotted gray line is the real VC's own gap to exact GT contact (the
p00 row), drawn in every panel, as in flicker_dose_response. Rows: object and HOI error; columns: datasets. Reads
results_ours.json written by make_contact_sensitivity_ours_table.py; writes event_shift_response.{pdf,png} next to it.
Late onsets and early releases of 30 frames also delete every contact segment shorter than 1 s (6-13 % of them).

    python scripts/vc_probe/plot_event_shift_response.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_contact_sensitivity_ours_table import EVENT_SHIFTS, OUT  # noqa: E402
from plot_flicker_dose_response import (GRID, ROWS, finish, make_grid, paper_datasets, plot_series,  # noqa: E402
                                        style_axis)

# Categorical slots 7 / 6 of the reference palette (validated light-mode pair, all checks pass); kept apart from the
# blue / orange of the flicker figure so a colour never means two things in the paper. Dash and marker differ too.
SERIES = (("on", "Onset only", "#6250d6", "-", "o"),
          ("rel", "Release only", "#008300", "--", "s"))
SHIFTS = sorted({-k for k in EVENT_SHIFTS} | {0} | set(EVENT_SHIFTS))  # frames; 0 = exact GT contact


def draw_shift_panel(ax, res, key):
    """Onset-only and release-only shifts of one dataset (res) on one metric (key)."""
    style_axis(ax, res["p00"][key]["delta"])
    ax.axvline(0, color=GRID, linewidth=0.6, zorder=1)  # exact GT contact
    for kind, _, color, dash, marker in SERIES:
        plot_series(ax, SHIFTS, [None if k == 0 else res[f"{kind}{k}"][key] for k in SHIFTS], color, dash, marker)
    # The end ticks name the direction; a longer axis label does not fit the 1.3 in panels.
    ax.set_xticks([-30, -15, 0, 15, 30], ["−30\nearly", "−15", "0", "+15", "+30\nlate"])
    ax.set_xlim(-32, 32)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))  # whole cm, as the flicker figure


def main():
    results = json.loads((OUT / "results_ours.json").read_text())["datasets"]
    datasets = paper_datasets(results)
    fig, axes = make_grid(len(datasets))
    for col, ds in enumerate(datasets):
        for row, (key, _) in enumerate(ROWS):
            draw_shift_panel(axes[row][col], results[ds], key)
    finish(fig, axes, datasets, SERIES, "Shift (frames)", "event_shift_response")


if __name__ == "__main__":
    main()
