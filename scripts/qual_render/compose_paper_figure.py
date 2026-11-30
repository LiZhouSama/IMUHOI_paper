#!/usr/bin/env python3
"""Publication composite of the mesh overlay: rows = datasets, columns = methods, 7.16 in wide (CPU only).

    QUAL_OUT=outputs/qualitative_20261129 QUAL_CANDIDATES=experiments/11_qualitative_selection/candidates_20261129.csv \
    python scripts/qual_render/compose_paper_figure.py --picks omomo:1 imhd:2 behave:1 hodome:3 pahoi:1 \
        --output experiments/11_qualitative_selection/qualitative_overlay

Reads the panels that ``render_overlay.py --export_png`` wrote to ``<QUAL_OUT>/overlay/<dataset>/<rank>_<seq>/``
and writes ``<output>.pdf`` and ``<output>.png``.  Rows follow the order of ``--picks`` (the order of the paper's
tables), columns are DIP*, TIP*, TransPose*, GlobalPose*, IMUHOI, IMUHOI++, GT.  The layout is computed in whole
pixels at 600 dpi, so every panel is embedded once at its final resolution (no resampling in the PDF viewer)
and the labels are real text (8 pt titles and row labels, 7 pt arrow labels) at the printed size.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['font.size'] = 7
WIDTH_IN = 7.16                      # IEEE two-column full width
DPI = 600
ORDER = ['dip18', 'tip', 'transpose', 'globalpose', 'imuhoi', 'ours', 'gt']
LABELS = {'dip18': 'DIP*', 'tip': 'TIP*', 'transpose': 'TransPose*', 'globalpose': 'GlobalPose*',
          'imuhoi': 'IMUHOI', 'ours': 'IMUHOI++', 'gt': 'GT'}
DATASETS = {'omomo': 'OMOMO', 'imhd': 'IMHD', 'behave': 'BEHAVE', 'hodome': 'HODOME', 'pahoi': 'PAHOI'}
GAP_PX = 12                          # 0.02 in between panels
LEFT_MIN_PX = 102                    # at least 0.17 in for the rotated dataset names
TOP_PX = 96                          # 0.16 in for the column titles
INK = '#0b0b0b'


def compose(entries, stem, methods=ORDER, titles=True, arrow=True, row_labels=True):
    """entries: [{'dataset': ..., 'folder': Path of the panel PNGs}], top to bottom.  Returns (width, height) in inches."""
    width = round(WIDTH_IN * DPI)
    ncol = len(methods)
    left_min = LEFT_MIN_PX if row_labels else 0
    panel_w = (width - left_min - GAP_PX * (ncol - 1)) // ncol
    left = width - ncol * panel_w - GAP_PX * (ncol - 1)
    heights = []
    for entry in entries:
        with Image.open(entry['folder'] / f'{methods[0]}.png') as first:
            heights.append(round(panel_w * first.height / first.width))
    top = TOP_PX if titles else 0
    height = top + sum(heights) + GAP_PX * (len(entries) - 1)
    fig = plt.figure(figsize=(width / DPI, height / DPI), facecolor='white')
    y = top
    for index, (entry, panel_h) in enumerate(zip(entries, heights)):
        for column, method in enumerate(methods):
            x = left + column * (panel_w + GAP_PX)
            panel = Image.open(entry['folder'] / f'{method}.png').convert('RGB').resize((panel_w, panel_h), Image.Resampling.LANCZOS)
            ax = fig.add_axes([x / width, 1 - (y + panel_h) / height, panel_w / width, panel_h / height])
            ax.imshow(np.asarray(panel), interpolation='none', aspect='auto')
            ax.set_axis_off()
            if titles and index == 0:
                fig.text((x + panel_w / 2) / width, 1 - (top * 0.46) / height, LABELS[method], ha='center', va='center', fontsize=8, color=INK)
            if arrow and index == len(entries) - 1 and method == methods[-1]:
                # One time arrow for the whole figure, in the bottom-right panel.
                level = entry.get('arrow_level', 0.085)
                ax.text(0.035, level, 'earlier', transform=ax.transAxes, ha='left', va='center', fontsize=7, color=INK)
                ax.text(0.965, level, 'later', transform=ax.transAxes, ha='right', va='center', fontsize=7, color=INK)
                ax.annotate('', xy=(0.70, level), xytext=(0.42, level), xycoords='axes fraction', textcoords='axes fraction',
                            arrowprops=dict(arrowstyle='-|>', lw=0.7, color=INK, shrinkA=0, shrinkB=0, mutation_scale=7))
        if row_labels:
            fig.text((left * 0.5) / width, 1 - (y + panel_h / 2) / height, DATASETS[entry['dataset']], rotation=90,
                     ha='center', va='center', fontsize=8, color=INK)
        y += panel_h + GAP_PX
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem) + '.pdf', dpi=DPI, facecolor='white')
    fig.savefig(str(stem) + '.png', dpi=DPI, facecolor='white')
    plt.close(fig)
    return width / DPI, height / DPI


def main():
    from common import OUT, candidates
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--picks', nargs='+', required=True, help='dataset:rank, top to bottom')
    parser.add_argument('--output', type=Path, required=True, help='output path without extension')
    parser.add_argument('--overlay-dir', default='overlay', help='panel directory below the output root')
    parser.add_argument('--arrow-level', type=float, default=0.085, help='height of the time arrow in the bottom-right panel (axes fraction)')
    parser.add_argument('--no-record', action='store_true', help='do not update selection.json (for a variant that is not the paper figure)')
    args = parser.parse_args()
    rows = candidates()
    entries = []
    for pick in args.picks:
        dataset, rank = pick.split(':')
        row = next(r for r in rows if r['dataset'] == dataset and r['rank'] == rank)
        entries.append({'dataset': dataset, 'rank': rank, 'seq_name': row['seq_name'], 'arrow_level': args.arrow_level,
                        'folder': OUT / args.overlay_dir / dataset / f"{rank}_{row['seq_name']}"})
    output = args.output if args.output.is_absolute() else ROOT / args.output
    size = compose(entries, output)
    print(f'Wrote {output}.pdf / .png ({size[0]:.2f} x {size[1]:.2f} in)')
    if args.no_record:
        return
    # Keep hand-written notes (e.g. 'judgements') of an existing selection record.
    selection = OUT / args.overlay_dir / 'selection.json'
    record = json.loads(selection.read_text()) if selection.is_file() else {}
    record.update({'figure': [str(output) + '.pdf', str(output) + '.png'], 'size_in': size, 'dpi': DPI,
                   'columns': [LABELS[m] for m in ORDER], 'picks': {e['dataset']: int(e['rank']) for e in entries},
                   'rows_top_to_bottom': [{k: str(v) for k, v in entry.items()} for entry in entries]})
    selection.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
