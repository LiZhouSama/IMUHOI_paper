#!/usr/bin/env python3
"""A3 summary figure: timing errors and flicker of the contact in one grid, one metric per figure (experiments/05).

Top row, as event_shift_response: every onset (onset only) or every release (release only) of the ground-truth contact
shifted by -30 ... +30 frames (negative = early). Bottom row, as flicker_dose_response: flicker on ground-truth contact
(vs. exact GT) and on the VC's own prediction (vs. the real VC), at the measured flip fraction. The y axis is shared
by all ten panels, so the cost of a timing error and of flicker compare directly. Bands are the sequence-bootstrap
95 % intervals; the dotted gray line is the real VC's gap to exact GT contact. Late onsets and early releases of 30
frames also delete every contact segment shorter than 1 s (6-13 % of them).

Writes contact_sensitivity_obj.{pdf,png} (main text) and contact_sensitivity_hoi.{pdf,png} (supplement) next to
results_ours.json, which make_contact_sensitivity_ours_table.py writes.

    python scripts/vc_probe/plot_contact_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_contact_sensitivity_ours_table import DATASETS, OUT  # noqa: E402
from plot_event_shift_response import SERIES as SHIFT_SERIES, draw_shift_panel  # noqa: E402
from plot_flicker_dose_response import (INK, ROWS, SERIES as FLICKER_SERIES, add_legend, draw_flicker_panel,  # noqa: E402
                                        flicker_xs, legend_handles, make_grid, paper_datasets, save)

METRICS = (("obj", ROWS[0]), ("hoi", ROWS[1]))


def main():
    loaded = json.loads((OUT / "results_ours.json").read_text())
    results, fractions = loaded["datasets"], loaded["flip_fraction"]
    datasets = paper_datasets(results)
    for name, (key, ylabel) in METRICS:
        fig, axes = make_grid(len(datasets), sharex="row", sharey=True, height=3.9)
        for col, ds in enumerate(datasets):
            draw_shift_panel(axes[0][col], results[ds], key)
            draw_flicker_panel(axes[1][col], results[ds], key, flicker_xs(fractions, ds))
            axes[0][col].set_title(DATASETS[ds], color=INK, pad=4)
            axes[0][col].set_xlabel("Shift (frames)")
            axes[1][col].set_xlabel("Flipped frames (%)")
        for row in range(2):
            axes[row][0].set_ylabel(ylabel)
        # Legend rows follow the grid rows (timing series + real VC line, then flicker series + band); matplotlib
        # fills legend columns first, hence the interleaving.
        h = legend_handles(SHIFT_SERIES + FLICKER_SERIES)  # onset, release, GT flicker, pred flicker, real VC, band
        add_legend(fig, [h[0], h[2], h[1], h[3], h[4], h[5]], 3, 0.9)
        save(fig, f"contact_sensitivity_{name}", datasets)


if __name__ == "__main__":
    main()
