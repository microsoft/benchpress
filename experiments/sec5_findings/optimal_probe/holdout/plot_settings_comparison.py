"""Compare main and held-out probe experiments in one MedAE-only figure."""

import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchpress.io_utils import load_json, write_json_atomic
from benchpress.stats import cluster_bootstrap_median
from benchpress.plot_helpers.visual_identity import (
    ANSWER_VIOLET, CHARCOAL, GRAY, MEMENTO_MAGENTA, apply_single, save_fig,
)
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.font_manager import FontProperties
import numpy as np

STEM = 'bp_main_vs_heldout_medae'
CAPTION = (
    'Main experiment above, held-out below; cost-unaware left, cost-aware right. '
    'Pooled MedAE (score points; lower is better); pointwise 95% model-bootstrap '
    'intervals (2,000 resamples), with the split, probes, and predictions fixed. '
    'The budget $k$ counts requested probes; unavailable probes reveal no scores, '
    'and revealed cells leave the test set.'
)


def main():
    parser = argparse.ArgumentParser(
        description='Plot main vs. held-out probe MedAE comparison.')
    parser.add_argument('--no-caption', action='store_true',
                        help='Omit the embedded caption text below the axes (for LaTeX figures).')
    parser.add_argument('--stem', default=STEM,
                        help='Output filename stem inside figures/ (default: %(default)s).')
    args = parser.parse_args()
    out_stem = args.stem
    names = ('benchpress', 'logit_offsets_only', 'logit_model_mean')
    panels = (
        ('medae_any', 'cost_unaware_greedy', 'Cost-unaware greedy'),
        ('medae_low_cost', 'cost_aware_greedy', 'Cost-aware greedy'),
    )
    heldout_path = os.path.join(HERE, 'results', 'heldout_baselines_s42.json.gz')
    heldout = load_json(heldout_path)
    source_paths = [heldout_path]
    plotted = []
    apply_single()
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.10, top=0.84,
                        wspace=0.13, hspace=0.64)
    fig.text(0.535, 0.978, 'Main experiment: 84 models', ha='center',
             va='top', fontsize=25, color=CHARCOAL)
    fig.text(0.535, 0.519, 'Held-out validation: 59 selection / 25 test models',
             ha='center', va='top', fontsize=25, color=CHARCOAL)
    for column, (main_order, heldout_order, title) in enumerate(panels):
        main_series = {}
        main_cells = {}
        for method, suffix in (('benchpress', ''), ('logit_offsets_only', '_rank0'),
                               ('logit_model_mean', '_logit_model_mean')):
            path = os.path.join(HERE, '..', 'all_known', 'results',
                                f'fixed_order_{main_order}{suffix}_hidden_only.json.gz')
            source_paths.append(path)
            data = load_json(path)
            if data['config']['n_models'] != 84:
                raise ValueError('Main experiment must contain 84 models')
            main_series[method] = {row['k']: row for row in data['summary_by_k']}
            raw = [r for r in data['raw_predictions'] if not r['is_revealed']]
            main_cells[method] = {
                (r['k'], r['target_model_id'], r['benchmark_id']): r for r in raw
            }
            if len(main_cells[method]) != len(raw):
                raise ValueError('Duplicate main-experiment prediction cells')
        if any(main_cells['benchpress'].keys() != main_cells[name].keys() for name in names):
            raise ValueError('Main methods must be bootstrapped on identical cells')
        for row_index in range(2):
            ax = axes[row_index, column]
            panel_records = {}
            if row_index == 0:
                rows = []
                for k in range(1, 11):
                    bp = main_series['benchpress'][k]
                    if any(bp['probe_ids'] != main_series[name][k]['probe_ids'] for name in names):
                        raise ValueError('Main probe orderings differ across methods')
                    if any(bp['hidden_only']['n'] != main_series[name][k]['hidden_only']['n']
                           for name in names):
                        raise ValueError('Main prediction coverage differs across methods')
                    rows.append({'k': k, 'test_cells': bp['hidden_only']['n'],
                                 **{name: main_series[name][k]['hidden_only']['medae']
                                    for name in names}})
                    panel_records[k] = []
                    for key in sorted(main_cells['benchpress']):
                        if key[0] != k:
                            continue
                        bp_cell = main_cells['benchpress'][key]
                        if any(bp_cell['actual'] != main_cells[name][key]['actual'] for name in names):
                            raise ValueError('Main methods have different test labels')
                        panel_records[k].append({
                            'model_id': key[1], 'true': bp_cell['actual'],
                            **{name: main_cells[name][key]['pred'] for name in names},
                        })
            else:
                source = sorted((r for r in heldout['summary']
                                 if r['method'] == heldout_order), key=lambda r: r['k'])
                rows = []
                for r in source:
                    if any(r[name]['n'] != r['n_cells_in_prediction_payload'] for name in names):
                        raise ValueError('Held-out prediction coverage differs across methods')
                    rows.append({'k': r['k'], 'test_cells': r['n_cells_in_prediction_payload'],
                                 **{name: r[name]['medae'] for name in names}})
                    panel_records[r['k']] = [
                        {'model_id': cell['model_id'], 'true': cell['true'],
                         **{name: cell[name + '_pred'] for name in names}}
                        for cell in heldout['raw_cells']
                        if cell['method'] == heldout_order and cell['k'] == r['k']
                    ]
            if [r['k'] for r in rows] != list(range(1, 11)):
                raise ValueError('Expected all ten requested-probe budgets')
            series = [
                ('benchpress', 'BenchPress', MEMENTO_MAGENTA, '-', 'o'),
                ('logit_offsets_only', 'Offsets only', ANSWER_VIOLET, '--', 's'),
                ('logit_model_mean', 'Model mean', GRAY, ':', '^'),
            ]
            for row in rows:
                records = panel_records[row['k']]
                if len(records) != row['test_cells']:
                    raise ValueError('Raw prediction count does not match the plotted statistic')
                clusters = [cell['model_id'] for cell in records]
                expected_models = 84 if row_index == 0 else 25
                if len(set(clusters)) != expected_models:
                    raise ValueError('Unexpected model cohort in bootstrap')
                row['bootstrap'] = {}
                for name, *_ in series:
                    errors = [abs(cell[name] - cell['true']) for cell in records]
                    interval = cluster_bootstrap_median(errors, clusters)
                    if not np.isclose(interval['median'], row[name], atol=1e-10, rtol=0):
                        raise ValueError('Bootstrap estimand differs from the reported pooled MedAE')
                    row['bootstrap'][name] = interval
            for name, label, color, linestyle, marker in series:
                lower = np.array([r['bootstrap'][name]['ci_lower'] for r in rows])
                upper = np.array([r['bootstrap'][name]['ci_upper'] for r in rows])
                ax.errorbar([r['k'] for r in rows], (lower + upper) / 2,
                            yerr=(upper - lower) / 2, fmt='none',
                            ecolor=to_rgba(color, 0.55), elinewidth=1.1,
                            capsize=3, capthick=1.1, zorder=2)
                ax.plot([r['k'] for r in rows], [r[name] for r in rows], label=label,
                        color=color, linestyle=linestyle, marker=marker, linewidth=2.6,
                        markersize=7.2, markeredgecolor='white', markeredgewidth=1.1,
                        zorder=4 if name == 'benchpress' else 3)
            letter = 'abcd'[row_index * 2 + column]
            ax.set_title(f'({letter}) {title}', fontsize=22, pad=38, color=CHARCOAL)
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.015), ncol=len(series),
                      frameon=False, fontsize=15.5, handlelength=1.55,
                      handletextpad=0.35, columnspacing=0.8, borderaxespad=0)
            ax.set_xticks(range(1, 11))
            ax.set_xlim(0.7, 10.3)
            ax.set_ylim(4, 10)
            ax.set_yticks(range(4, 11))
            ax.tick_params(axis='both', labelsize=18)
            ax.grid(axis='y', color=GRAY, linewidth=0.75, alpha=0.22)
            if column == 0:
                ax.set_ylabel('MedAE (score points)', fontsize=22, labelpad=12)
            if row_index == 1:
                ax.set_xlabel(r'Requested probes ($k$)', fontsize=22, labelpad=9)
            plotted.extend({'setting': 'main' if row_index == 0 else 'heldout',
                            'ordering': heldout_order, **r} for r in rows)
    intervals = [interval for r in plotted for interval in r['bootstrap'].values()]
    lower_limit = min(4, np.floor(min(r['ci_lower'] for r in intervals)))
    upper_limit = max(10, np.ceil(max(r['ci_upper'] for r in intervals)))
    axes[0, 0].set_ylim(lower_limit, upper_limit)
    axes[0, 0].set_yticks(np.arange(lower_limit, upper_limit + 1))
    if not args.no_caption:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        figure_bounds = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        caption_font = FontProperties(size=15, style='italic')
        label_font = FontProperties(size=15, weight='bold')
        space = renderer.get_text_width_height_descent(' ', caption_font, False)[0]
        lines = [[]]
        line_width = 0
        for index, word in enumerate(('Figure: ' + CAPTION).split()):
            font = label_font if index == 0 else caption_font
            width = renderer.get_text_width_height_descent(word, font, '$' in word)[0]
            if lines[-1] and line_width + space + width > figure_bounds.width:
                lines.append([])
                line_width = 0
            line_width += (space if lines[-1] else 0) + width
            lines[-1].append((word, width, font))
        baseline = figure_bounds.y0 - (18 + caption_font.get_size()) * fig.dpi / 72
        for line_index, line in enumerate(lines):
            gap = space if line_index == len(lines) - 1 or len(line) == 1 else (
                figure_bounds.width - sum(width for _, width, _ in line)) / (len(line) - 1)
            x = figure_bounds.x0
            for word, width, font in line:
                fig.text(x / fig.bbox.width, baseline / fig.bbox.height, word,
                         ha='left', va='baseline', fontproperties=font, color=CHARCOAL)
                x += width + gap
            baseline -= caption_font.get_size() * 1.35 * fig.dpi / 72
    save_fig(out_stem)
    sources = []
    for path in source_paths:
        with open(path, 'rb') as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        sources.append({'path': os.path.relpath(path, HERE), 'sha256': digest})
    write_json_atomic(os.path.join(HERE, 'figures', out_stem + '_data.json'), {
        'metric': 'pooled MedAE on unrevealed observed cells',
        'uncertainty': {
            'method': 'pointwise percentile model-cluster bootstrap',
            'confidence': 0.95, 'n_resamples': 2000, 'seed': 42,
            'paired_draws': 'same model resamples across methods and budgets within each setting',
            'fixed': 'model split, selected probe orderings, and fitted predictions',
        },
        'sources': sources, 'data': plotted,
    }, indent=2)
    with open(os.path.join(HERE, 'figures', out_stem + '_caption.md'), 'w') as handle:
        handle.write('**Figure:** *' + CAPTION + '*\n')


if __name__ == '__main__':
    main()
