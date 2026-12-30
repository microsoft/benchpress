#!/usr/bin/env python3
"""Snapshot evolution analysis across April, August, and December 2026.

Computes three companion diagnostics for Appendix B.3 (app:rank_geometry):
1. Broad-domain benchmark and observation composition across all three snapshots.
2. Top-factor SVD loadings (matching experiments/sec3_low_rank/.../pc_loadings.py:
   Logit Bias ALS completion with lam=0.1, column-standardized SVD, and
   completion-free per-benchmark Spearman check) at completion ranks 2 and 4.
3. Causal Soft-Impute rank ablations separating observation count, model-pool
   expansion, and benchmark-domain expansion between August and December 2026
   under the exact same 10x3 per-model CV protocol as rank_sweep_snapshots/run.py.
"""
import argparse
import collections
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchpress.build_benchmark_matrix import load_score_matrix
from benchpress.evaluation_harness import (
    compute_prediction_error,
    make_score_predictor,
)
from benchpress.io_utils import write_json
from benchpress.methods.completers import complete_bias_als
from experiments.appendix_b_sec3_score_matrix.rank_sweep_snapshots.run import (
    B_THRESHOLD,
    M_THRESHOLD,
    MIN_SCORES,
    N_FOLDS,
    N_SEEDS,
    SEED,
    _eval_one_fold,
    _generate_per_model_folds,
    _sha256,
)

TOP_K = 10
ABLATION_RANKS = list(range(1, 9))
FACTOR_RANKS = (2, 4)

DOMAIN_ORDER = [
    'Multimodal, vision & audio',
    'Agentic, search & tool use',
    'Professional & domain-specific',
    'Knowledge, reasoning & general',
    'Coding & SWE',
    'Math',
    'Multilingual',
    'Safety & behavior',
    'Long context',
    'Science',
    'Instruction following',
    'Hallucination & factuality',
]

BROAD_DOMAIN_MAP = {
    # Multimodal, vision & audio
    'Multimodal': 'Multimodal, vision & audio',
    'Vision': 'Multimodal, vision & audio',
    'Vision Spatial': 'Multimodal, vision & audio',
    'Vision Perception': 'Multimodal, vision & audio',
    'Vision STEM': 'Multimodal, vision & audio',
    'Vision VQA': 'Multimodal, vision & audio',
    'Vision Puzzles': 'Multimodal, vision & audio',
    'Vision Counting': 'Multimodal, vision & audio',
    'Vision Reasoning': 'Multimodal, vision & audio',
    'Vision Agent': 'Multimodal, vision & audio',
    'Vision Long Context': 'Multimodal, vision & audio',
    'Video': 'Multimodal, vision & audio',
    'Video/Multimodal': 'Multimodal, vision & audio',
    'Streaming Video': 'Multimodal, vision & audio',
    'Document/Chart': 'Multimodal, vision & audio',
    'Document question answering': 'Multimodal, vision & audio',
    'Audio': 'Multimodal, vision & audio',
    'Audio dialogue': 'Multimodal, vision & audio',
    'Multimodal Agentic': 'Multimodal, vision & audio',
    'Multimodal Knowledge': 'Multimodal, vision & audio',
    'Multimodal Reasoning': 'Multimodal, vision & audio',
    'Multimodal Math': 'Multimodal, vision & audio',
    'Multimodal Spatial': 'Multimodal, vision & audio',
    'Multimodal reasoning and action': 'Multimodal, vision & audio',
    'Multimodal search and knowledge': 'Multimodal, vision & audio',
    'Spatial Reasoning': 'Multimodal, vision & audio',
    # Agentic, search & tool use
    'Agentic': 'Agentic, search & tool use',
    'Search Agent': 'Agentic, search & tool use',
    'Agentic search': 'Agentic, search & tool use',
    'Agentic Search': 'Agentic, search & tool use',
    'Search': 'Agentic, search & tool use',
    'Tool Use': 'Agentic, search & tool use',
    'Tool use': 'Agentic, search & tool use',
    'Deep Research': 'Agentic, search & tool use',
    'Agentic Research': 'Agentic, search & tool use',
    'Agentic Data Analysis': 'Agentic, search & tool use',
    'Scientific Agents': 'Agentic, search & tool use',
    'AI Self-Improvement': 'Agentic, search & tool use',
    # Coding & SWE
    'Coding': 'Coding & SWE',
    'Agentic Coding': 'Coding & SWE',
    'Repository Code': 'Coding & SWE',
    # Professional & domain-specific
    'Finance': 'Professional & domain-specific',
    'Health': 'Professional & domain-specific',
    'Medical and professional reasoning': 'Professional & domain-specific',
    'Medical': 'Professional & domain-specific',
    'Medical imaging': 'Professional & domain-specific',
    'Healthcare': 'Professional & domain-specific',
    'Knowledge/Medical': 'Professional & domain-specific',
    'Professional': 'Professional & domain-specific',
    'Agentic Professional': 'Professional & domain-specific',
    'Legal': 'Professional & domain-specific',
    'Office': 'Professional & domain-specific',
    'Agentic Office': 'Professional & domain-specific',
    'Enterprise': 'Professional & domain-specific',
    'Business': 'Professional & domain-specific',
    'Cyber': 'Professional & domain-specific',
    'Cybersecurity': 'Professional & domain-specific',
    'Engineering': 'Professional & domain-specific',
    'Design': 'Professional & domain-specific',
    'Education': 'Professional & domain-specific',
    # Knowledge, reasoning & general
    'General': 'Knowledge, reasoning & general',
    'Knowledge': 'Knowledge, reasoning & general',
    'Reasoning': 'Knowledge, reasoning & general',
    'Reasoning & Knowledge': 'Knowledge, reasoning & general',
    'Knowledge and reasoning': 'Knowledge, reasoning & general',
    'QA': 'Knowledge, reasoning & general',
    'Composite': 'Knowledge, reasoning & general',
    'Human Preference': 'Knowledge, reasoning & general',
    'Chat': 'Knowledge, reasoning & general',
    # Math
    'Math': 'Math',
    'Math/Vision': 'Math',
    # Multilingual
    'Multilingual': 'Multilingual',
    'Chinese': 'Multilingual',
    # Safety & behavior
    'Safety': 'Safety & behavior',
    'Safety Capability': 'Safety & behavior',
    'Behavior': 'Safety & behavior',
    # Long context
    'Long Context': 'Long context',
    'Long-context': 'Long context',
    # Science
    'Science': 'Science',
    'Biology': 'Science',
    'Physics': 'Science',
    'Chemistry': 'Science',
    'Scientific reasoning': 'Science',
    # Instruction following
    'Instruction Following': 'Instruction following',
    'Instruction following': 'Instruction following',
    # Hallucination & factuality
    'Hallucination': 'Hallucination & factuality',
    'Factuality': 'Hallucination & factuality',
}


def _load_snapshot(json_path):
    with open(json_path, 'r', encoding='utf-8') as handle:
        raw = json.load(handle)
    df = load_score_matrix(
        json_path=json_path,
        m_threshold=M_THRESHOLD,
        b_threshold=B_THRESHOLD,
    )
    model_meta = {m['id']: m for m in raw.get('models', [])}
    bench_meta = {b['id']: b for b in raw.get('benchmarks', [])}
    unmapped = sorted({
        bench_meta.get(bid, {}).get('category')
        for bid in df.columns
        if bench_meta.get(bid, {}).get('category') not in BROAD_DOMAIN_MAP
    })
    if unmapped:
        raise ValueError(f'Unmapped benchmark categories in {json_path}: {unmapped}')

    M = df.to_numpy(dtype=float)
    obs = np.isfinite(M)
    providers = sorted({
        model_meta.get(mid, {}).get('provider')
        for mid in df.index
        if model_meta.get(mid, {}).get('provider')
    })
    open_w = sum(1 for mid in df.index if model_meta.get(mid, {}).get('open_weights') is True)
    reasoning = sum(1 for mid in df.index if model_meta.get(mid, {}).get('is_reasoning') is True)
    meta = {
        'json_filename': os.path.basename(json_path),
        'sha256': _sha256(json_path),
        'n_models': int(df.shape[0]),
        'n_benchmarks': int(df.shape[1]),
        'n_obs': int(obs.sum()),
        'fill_rate': round(float(obs.sum() / M.size), 5),
        'n_providers': len(providers),
        'n_raw_categories': len({bench_meta[bid]['category'] for bid in df.columns}),
        'n_open_weights': int(open_w),
        'n_reasoning': int(reasoning),
        'median_obs_per_model': float(np.median(obs.sum(axis=1))),
        'median_obs_per_benchmark': float(np.median(obs.sum(axis=0))),
    }
    return df, M, model_meta, bench_meta, meta


def _domain_breakdown(df, bench_meta):
    obs = np.isfinite(df.to_numpy(dtype=float))
    total_b = int(df.shape[1])
    total_obs = int(obs.sum())
    bench_counts = collections.Counter()
    obs_counts = collections.Counter()
    raw_by_domain = collections.defaultdict(collections.Counter)
    for j, bid in enumerate(df.columns):
        raw_cat = bench_meta[bid]['category']
        dom = BROAD_DOMAIN_MAP[raw_cat]
        bench_counts[dom] += 1
        obs_counts[dom] += int(obs[:, j].sum())
        raw_by_domain[dom][raw_cat] += 1

    rows = []
    for dom in DOMAIN_ORDER:
        nb = int(bench_counts[dom])
        no = int(obs_counts[dom])
        rows.append({
            'domain': dom,
            'n_benchmarks': nb,
            'benchmark_share': round(nb / total_b, 4),
            'n_obs': no,
            'obs_share': round(no / total_obs, 4),
            'top_raw_categories': raw_by_domain[dom].most_common(6),
        })
    assert sum(r['n_benchmarks'] for r in rows) == total_b
    assert sum(r['n_obs'] for r in rows) == total_obs
    return rows


def _extremes_models(values, model_ids, model_meta, k=TOP_K):
    order = np.argsort(-np.asarray(values))
    def _rec(idx):
        mid = model_ids[idx]
        m = model_meta.get(mid, {})
        return {
            'id': mid,
            'name': m.get('name') or mid,
            'provider': m.get('provider'),
            'loading': round(float(values[idx]), 4),
        }
    return {
        'top': [_rec(int(i)) for i in order[:k]],
        'bottom': [_rec(int(i)) for i in order[::-1][:k]],
    }


def _extremes_benchmarks(values, bench_ids, bench_meta, k=TOP_K):
    order = np.argsort(-np.asarray(values))
    def _rec(idx):
        bid = bench_ids[idx]
        b = bench_meta.get(bid, {})
        raw_cat = b.get('category')
        return {
            'id': bid,
            'name': b.get('name') or bid,
            'category': raw_cat,
            'domain': BROAD_DOMAIN_MAP.get(raw_cat),
            'loading': round(float(values[idx]), 4),
        }
    return {
        'top': [_rec(int(i)) for i in order[:k]],
        'bottom': [_rec(int(i)) for i in order[::-1][:k]],
    }


def _domain_loading_summary(bench_load, bench_ids, bench_meta):
    by_dom = collections.defaultdict(list)
    for j, bid in enumerate(bench_ids):
        dom = BROAD_DOMAIN_MAP[bench_meta[bid]['category']]
        by_dom[dom].append(float(bench_load[j]))
    summary = []
    for dom in DOMAIN_ORDER:
        vals = by_dom.get(dom, [])
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        summary.append({
            'domain': dom,
            'n_benchmarks': int(len(vals)),
            'mean_loading': round(float(arr.mean()), 4),
            'median_loading': round(float(np.median(arr)), 4),
        })
    summary.sort(key=lambda r: -r['mean_loading'])
    return summary


def _compute_factors(df, M, model_meta, bench_meta, completion_rank):
    predict = make_score_predictor(
        complete_bias_als, 'logit', rank=completion_rank, lam=0.1, normalize=False
    )
    M_hat = predict(M)
    if not np.isfinite(M_hat).all():
        raise ValueError(f'Rank-{completion_rank} Bias ALS left non-finite cells')

    col_std = M_hat.std(axis=0)
    col_std = np.where(col_std < 1e-12, 1.0, col_std)
    M_z = (M_hat - M_hat.mean(axis=0)) / col_std
    U, s, Vt = np.linalg.svd(M_z, full_matrices=False)
    variance = (s ** 2) / (s ** 2).sum()

    obs = np.isfinite(M)
    observed_z = np.where(obs, M, np.nan)
    obs_std = np.nanstd(observed_z, axis=0)
    obs_std = np.where(obs_std < 1e-12, 1.0, obs_std)
    observed_z = (observed_z - np.nanmean(observed_z, axis=0)) / obs_std
    capability = np.nanmean(observed_z, axis=1)

    model_ids = list(df.index)
    bench_ids = list(df.columns)
    n_bench = len(bench_ids)
    n_pcs = min(completion_rank, len(s))

    components = []
    pc1_model_score = None
    for pc in range(n_pcs):
        model_load = U[:, pc] * s[pc]
        bench_load = Vt[pc, :].copy()
        if pc == 0:
            sign = -1.0 if bench_load.sum() < 0 else 1.0
        else:
            # Deterministic orientation: largest-magnitude benchmark loading positive.
            sign = -1.0 if bench_load[int(np.argmax(np.abs(bench_load)))] < 0 else 1.0
        model_load = model_load * sign
        bench_load = bench_load * sign
        if pc == 0:
            pc1_model_score = model_load.copy()

        squared = np.sort(bench_load ** 2)[::-1]
        cumulative = np.cumsum(squared) / squared.sum()
        components.append({
            'pc': pc + 1,
            'variance_share': round(float(variance[pc]), 4),
            'models': _extremes_models(model_load, model_ids, model_meta),
            'benchmarks': _extremes_benchmarks(bench_load, bench_ids, bench_meta),
            'domain_loadings': _domain_loading_summary(bench_load, bench_ids, bench_meta),
            'benchmark_sign_agreement': round(
                float(max((bench_load > 0).mean(), (bench_load < 0).mean())), 4
            ),
            'benchmark_abs_loading': {
                'min': round(float(np.abs(bench_load).min()), 4),
                'median': round(float(np.median(np.abs(bench_load))), 4),
                'max': round(float(np.abs(bench_load).max()), 4),
                'uniform': round(float(1.0 / np.sqrt(n_bench)), 4),
            },
            'benchmarks_for_half_squared_loading': int(np.searchsorted(cumulative, 0.5) + 1),
            'spearman_with_capability': round(
                float(spearmanr(model_load, capability).correlation), 4
            ),
        })

    rhos, rho_info = [], []
    for j, bid in enumerate(bench_ids):
        mask = obs[:, j]
        if mask.sum() < 5:
            continue
        rho = spearmanr(M[mask, j], pc1_model_score[mask]).correlation
        if np.isfinite(rho):
            rhos.append(float(rho))
            rho_info.append((bid, bench_meta[bid].get('name') or bid,
                             bench_meta[bid]['category'], round(float(rho), 4)))
    rhos_arr = np.asarray(rhos, dtype=float)
    neg_list = sorted([item for item in rho_info if item[3] <= 0], key=lambda x: x[3])
    return {
        'completion': f'rank-{completion_rank} Bias ALS, logit transform, lam=0.1, fit on observed cells',
        'cumulative_variance_top_r': round(float(variance[:n_pcs].sum()), 4),
        'top_10_variance_shares': [round(float(v), 4) for v in variance[:10]],
        'components': components,
        'completion_free_check': {
            'n_benchmarks': int(len(rhos_arr)),
            'n_positive': int((rhos_arr > 0).sum()),
            'positive_share': round(float((rhos_arr > 0).mean()), 4),
            'n_above_half': int((rhos_arr > 0.5).sum()),
            'quartiles': [round(float(v), 4) for v in np.percentile(rhos_arr, [0, 25, 50, 75, 100])],
            'n_negative': int(len(neg_list)),
            'most_negative_15': neg_list[:15],
        },
    }


def _subsample_connected(M_full, target_obs, seed=SEED, min_per_row=3, min_per_col=3):
    """Subsample observed cells to target_obs while keeping rows/cols well-connected."""
    rng = np.random.default_rng(seed)
    obs = np.isfinite(M_full)
    n_rows, n_cols = M_full.shape
    kept = np.zeros_like(obs, dtype=bool)

    for j in range(n_cols):
        rows = np.where(obs[:, j])[0]
        take = min(min_per_col, len(rows))
        chosen = rng.choice(rows, size=take, replace=False)
        kept[chosen, j] = True

    for i in range(n_rows):
        cur = int(kept[i].sum())
        if cur < min_per_row:
            avail = np.where(obs[i] & ~kept[i])[0]
            take = min(min_per_row - cur, len(avail))
            if take > 0:
                chosen = rng.choice(avail, size=take, replace=False)
                kept[i, chosen] = True

    cur_total = int(kept.sum())
    if cur_total > target_obs:
        raise ValueError(f'Connectivity floor ({cur_total}) exceeds target_obs ({target_obs})')
    rem_rows, rem_cols = np.where(obs & ~kept)
    need = target_obs - cur_total
    pick = rng.choice(len(rem_rows), size=need, replace=False)
    kept[rem_rows[pick], rem_cols[pick]] = True

    M_sub = np.where(kept, M_full, np.nan)
    assert int(np.isfinite(M_sub).sum()) == target_obs
    return M_sub


def _run_soft_impute_sweep(name, description, M_full, max_iter, workers, ranks):
    t0 = time.time()
    n_obs = int(np.isfinite(M_full).sum())
    fill_rate = float(n_obs / M_full.size)
    folds = _generate_per_model_folds(M_full)
    print(
        f"[ablation:{name}] {M_full.shape[0]}x{M_full.shape[1]} "
        f"({n_obs} obs, {fill_rate*100:.2f}% fill), {len(folds)} folds, max_iter={max_iter}",
        flush=True,
    )
    out = {
        'description': description,
        'n_models': int(M_full.shape[0]),
        'n_benchmarks': int(M_full.shape[1]),
        'n_obs': n_obs,
        'fill_rate': round(fill_rate, 5),
        'identity_svd': {},
        'logit_svd': {},
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for method_key in ('identity_svd', 'logit_svd'):
            for r in ranks:
                tasks = [
                    (M_full, test_cells, method_key, r, max_iter)
                    for _, _, test_cells in folds
                ]
                all_true, all_pred = [], []
                for trues, preds in pool.map(_eval_one_fold, tasks):
                    all_true.extend(trues)
                    all_pred.extend(preds)
                err = compute_prediction_error(
                    np.asarray(all_true, dtype=float),
                    np.asarray(all_pred, dtype=float),
                )
                out[method_key][str(r)] = {
                    'medape': float(err['medape']),
                    'medae': float(err['medae']),
                    'n_eval': int(len(all_true)),
                }
            best_r = min(ranks, key=lambda rk: out[method_key][str(rk)]['medape'])
            out[f'best_rank_{method_key}'] = int(best_r)
            print(
                f"  {method_key}: best rank={best_r} "
                f"(MedAPE={out[method_key][str(best_r)]['medape']:.3f}%, "
                f"MedAE={out[method_key][str(best_r)]['medae']:.3f})",
                flush=True,
            )
    out['elapsed_seconds'] = round(time.time() - t0, 2)
    return out


def main():
    parser = argparse.ArgumentParser(
        description='Run April/August/December domain, top-factor, and causal rank-ablation analyses.'
    )
    parser.add_argument('--april-json', required=True)
    parser.add_argument('--august-json', required=True)
    parser.add_argument('--december-json', required=True)
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--skip-ablations', action='store_true',
                        help='Run domain + factor analyses only (fast smoke test).')
    parser.add_argument(
        '--output',
        default=os.path.join(HERE, 'results.json'),
    )
    args = parser.parse_args()

    specs = [
        ('april_2026', 'April 2026', args.april_json),
        ('august_2026', 'August 2026', args.august_json),
        ('december_2026', 'December 2026', args.december_json),
    ]
    loaded = {}
    results = {
        'config': {
            'seed': SEED,
            'n_seeds': N_SEEDS,
            'n_folds': N_FOLDS,
            'min_scores': MIN_SCORES,
            'm_threshold': M_THRESHOLD,
            'b_threshold': B_THRESHOLD,
            'factor_ranks': list(FACTOR_RANKS),
            'factor_lam': 0.1,
            'ablation_ranks': ABLATION_RANKS,
            'ablation_max_iter': int(args.max_iter),
            'domain_order': DOMAIN_ORDER,
            'broad_domain_map': BROAD_DOMAIN_MAP,
        },
        'snapshots': {},
        'causal_rank_ablations': {},
    }

    for key, label, path in specs:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Snapshot JSON not found for {key}: {path}')
        df, M, model_meta, bench_meta, meta = _load_snapshot(path)
        loaded[key] = (df, M)
        print(
            f"[snapshot:{key}] {meta['n_models']}x{meta['n_benchmarks']} "
            f"({meta['n_obs']} obs, {meta['fill_rate']*100:.2f}% fill, "
            f"{meta['n_providers']} providers, {meta['n_raw_categories']} raw categories)",
            flush=True,
        )
        domains = _domain_breakdown(df, bench_meta)
        factors = {}
        for r in FACTOR_RANKS:
            t0 = time.time()
            factors[f'rank_{r}'] = _compute_factors(df, M, model_meta, bench_meta, r)
            cf = factors[f'rank_{r}']['completion_free_check']
            pc1_v = factors[f'rank_{r}']['components'][0]['variance_share']
            pc2_v = factors[f'rank_{r}']['components'][1]['variance_share']
            print(
                f"  factors r={r} ({time.time()-t0:.1f}s): PC1={pc1_v*100:.1f}%, "
                f"PC2={pc2_v*100:.1f}%, cf_pos={cf['n_positive']}/{cf['n_benchmarks']} "
                f"(median rho={cf['quartiles'][2]:.3f})",
                flush=True,
            )
        results['snapshots'][key] = {
            'label': label,
            'meta': meta,
            'domains': domains,
            'factors': factors,
        }

    if not args.skip_ablations:
        aug_df, aug_M = loaded['august_2026']
        dec_df, dec_M = loaded['december_2026']
        aug_models = set(aug_df.index)
        aug_benches = set(aug_df.columns)
        aug_n_obs = int(np.isfinite(aug_M).sum())

        # 1. Backfilled overlap: August models x August benchmarks using December observations
        inter_df = dec_df.loc[dec_df.index.isin(aug_models), dec_df.columns.isin(aug_benches)]
        # 2. Fixed August models + new December benchmarks (keeping canonical b_threshold=8)
        aug_m_df = dec_df.loc[dec_df.index.isin(aug_models)]
        aug_m_df = aug_m_df.loc[:, aug_m_df.notna().sum(axis=0) >= B_THRESHOLD]
        # 3. Fixed August benchmarks + new December models (keeping canonical m_threshold=15)
        aug_b_df = dec_df.loc[:, dec_df.columns.isin(aug_benches)]
        aug_b_df = aug_b_df.loc[aug_b_df.notna().sum(axis=1) >= M_THRESHOLD, :]
        # 4. Full December shape subsampled down to August's exact observation count
        dec_sub_M = _subsample_connected(dec_M, target_obs=aug_n_obs, seed=SEED)

        ablation_specs = [
            (
                'dec_aug_intersection',
                'December matrix restricted to August models and August benchmarks (backfilled observations only)',
                inter_df.to_numpy(dtype=float),
            ),
            (
                'dec_aug_models_only',
                'December matrix restricted to August models with all December benchmarks reaching >=8 observations',
                aug_m_df.to_numpy(dtype=float),
            ),
            (
                'dec_aug_benchmarks_only',
                'December matrix restricted to August benchmarks with all December models reaching >=15 observations',
                aug_b_df.to_numpy(dtype=float),
            ),
            (
                'dec_subsample_aug_obs',
                f'Full December shape ({dec_M.shape[0]}x{dec_M.shape[1]}) subsampled to August observation count ({aug_n_obs})',
                dec_sub_M,
            ),
        ]
        for ab_key, desc, ab_M in ablation_specs:
            results['causal_rank_ablations'][ab_key] = _run_soft_impute_sweep(
                ab_key, desc, ab_M, args.max_iter, args.workers, ABLATION_RANKS
            )

    write_json(args.output, results)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
