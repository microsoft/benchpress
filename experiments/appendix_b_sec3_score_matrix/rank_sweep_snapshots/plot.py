#!/usr/bin/env python3
"""Plot 3-panel Soft-Impute rank sweep across April, August, and December 2026 snapshots.

Reads results.json (from run.py) and produces figures/bp_rank_ucurve_snapshots.pdf,
matching the visual identity of experiments/sec3_low_rank/low_rank_structure/rank_sweep/plot.py.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchpress.io_utils import load_json
from benchpress.plot_helpers.visual_identity import (
    ANSWER_VIOLET,
    MEMENTO_MAGENTA,
    VANILLA_BLUE,
    apply_single,
    save_fig,
)

METHODS = [
    ('identity_svd', 'Raw space', VANILLA_BLUE, 'o'),
    ('logit_svd', 'Logit space', MEMENTO_MAGENTA, 's'),
]

SNAPSHOT_ORDER = ('april_2026', 'august_2026', 'december_2026')


def main():
    parser = argparse.ArgumentParser(
        description='Plot 3-panel Soft-Impute rank sweep across snapshots.'
    )
    parser.add_argument(
        '--input',
        default=os.path.join(HERE, 'results.json'),
        help='Input results JSON (default: %(default)s).',
    )
    parser.add_argument(
        '--stem',
        default='bp_rank_ucurve_snapshots',
        help='Output figure stem inside figures/ (default: %(default)s).',
    )
    args = parser.parse_args()

    data = load_json(args.input)
    ranks = data['ranks']
    snapshots = data['snapshots']

    apply_single()
    fig, axes = plt.subplots(
        1, 3, figsize=(10.2, 2.55), sharey=True, constrained_layout=True
    )

    all_vals = []
    for snap_key in SNAPSHOT_ORDER:
        snap = snapshots[snap_key]
        for key, _, _, _ in METHODS:
            all_vals.extend(snap[key][str(r)]['medape'] for r in ranks)

    ymin = np.floor((min(all_vals) - 0.35) * 2) / 2
    ymax = np.ceil((max(all_vals) + 0.35) * 2) / 2

    legend_handles = None
    legend_labels = None

    for idx, (ax, snap_key) in enumerate(zip(axes, SNAPSHOT_ORDER)):
        snap = snapshots[snap_key]
        meta = snap['meta']
        title = (
            f"{snap['label']} "
            f"({meta['n_models']} × {meta['n_benchmarks']}, "
            f"{meta['fill_rate']*100:.1f}% fill)"
        )
        for key, label, color, marker in METHODS:
            vals = [snap[key][str(r)]['medape'] for r in ranks]
            best_idx = int(np.argmin(vals))
            best_rank = ranks[best_idx]
            best_val = vals[best_idx]

            ax.plot(
                ranks,
                vals,
                marker=marker,
                linestyle='-',
                color=color,
                linewidth=2.2,
                markersize=5.2,
                label=label,
                zorder=2,
            )
            ax.scatter(
                [best_rank],
                [best_val],
                marker='*',
                s=155,
                color=ANSWER_VIOLET,
                edgecolor=color,
                linewidth=0.8,
                zorder=4,
            )

        if idx == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
            ax.set_ylabel('MedAPE (%)', fontsize=12.5)
        ax.set_title(title, fontsize=11.5, pad=6)
        ax.set_xlabel('Rank', fontsize=12.5)
        ax.set_xticks(ranks)
        ax.set_xlim(min(ranks) - 0.5, max(ranks) + 0.5)
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.tick_params(axis='both', labelsize=11)

    fig.legend(
        legend_handles,
        legend_labels,
        loc='outside upper center',
        ncol=2,
        frameon=False,
        fontsize=12,
        handlelength=1.5,
        columnspacing=1.6,
    )

    save_fig(args.stem)
    print(f'Saved figures/{args.stem}.pdf')


if __name__ == '__main__':
    main()
