#!/usr/bin/env python3
"""Soft-Impute SVD rank sweep across the April, August, and December 2026 snapshots.

Runs the same raw-space and logit-space Soft-Impute rank-sweep protocol as
experiments/sec3_low_rank/low_rank_structure/rank_sweep/run.py (10 seeds x
3 per-model folds, ranks 1..10) on each snapshot JSON. Defaults to max_iter=500
so that the sparser December 2026 matrix (8.3% fill) reaches its converged
rank-error curve alongside the denser April (23.3%) and August (15.0%) matrices.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

# Prevent BLAS thread oversubscription across ProcessPoolExecutor workers.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchpress.build_benchmark_matrix import load_score_matrix
from benchpress.evaluation_harness import (
    compute_prediction_error,
    make_score_predictor,
)
from benchpress.io_utils import write_json
from benchpress.methods.completers import complete_soft_impute

SEED = 42
N_SEEDS = 10
N_FOLDS = 3
MIN_SCORES = 1
RANKS = list(range(1, 11))
M_THRESHOLD = 15
B_THRESHOLD = 8


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _generate_per_model_folds(M_full, n_seeds=N_SEEDS, n_folds=N_FOLDS,
                              base_seed=SEED, min_scores=MIN_SCORES):
    """Match benchpress.evaluation.folds.generate_folds per-model splitting."""
    n_models, n_bench = M_full.shape
    obs_mask = np.isfinite(M_full)
    folds = []
    for seed_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + seed_idx)
        model_bins = {}
        for i in range(n_models):
            obs_cols = np.where(obs_mask[i])[0]
            if len(obs_cols) < min_scores:
                continue
            perm = rng.permutation(obs_cols)
            model_bins[i] = np.array_split(perm, n_folds)
        for fold_idx in range(n_folds):
            test_cells = []
            for i, bins in model_bins.items():
                for j in bins[fold_idx]:
                    test_cells.append((int(i), int(j)))
            folds.append((seed_idx, fold_idx, test_cells))
    return folds


def _eval_one_fold(args):
    M_full, test_cells, method_key, rank, max_iter = args
    M_train = M_full.copy()
    for i, j in test_cells:
        M_train[i, j] = np.nan
    if method_key == 'identity_svd':
        M_pred = complete_soft_impute(M_train, rank=rank, max_iter=max_iter)
    elif method_key == 'logit_svd':
        predictor = make_score_predictor(
            complete_soft_impute,
            'logit',
            rank=rank,
            normalize=False,
            max_iter=max_iter,
        )
        M_pred = predictor(M_train)
    else:
        raise ValueError(f'Unknown method: {method_key}')
    trues, preds = [], []
    for i, j in test_cells:
        t, p = M_full[i, j], M_pred[i, j]
        if np.isfinite(t) and np.isfinite(p):
            trues.append(float(t))
            preds.append(float(p))
    return trues, preds


def _load_snapshot_matrix(json_path):
    with open(json_path, 'r', encoding='utf-8') as handle:
        raw = json.load(handle)
    df = load_score_matrix(
        json_path=json_path,
        m_threshold=M_THRESHOLD,
        b_threshold=B_THRESHOLD,
    )
    M_full = df.to_numpy(dtype=float)
    n_obs = int(np.isfinite(M_full).sum())
    fill_rate = float(n_obs / M_full.size)
    verified_scores = [
        s for s in raw.get('scores', [])
        if s.get('audit_status') in ('verified', 'verified_third_party')
        and s.get('score') is not None
    ]
    n_candidates = sum(len(s.get('candidates') or []) for s in raw.get('scores', []))
    meta = {
        'json_filename': os.path.basename(json_path),
        'sha256': _sha256(json_path),
        'raw_models': len(raw.get('models', [])),
        'raw_benchmarks': len(raw.get('benchmarks', [])),
        'raw_score_records': len(raw.get('scores', [])),
        'verified_primary_scores': len(verified_scores),
        'alternative_candidates': int(n_candidates),
        'n_models': int(M_full.shape[0]),
        'n_benchmarks': int(M_full.shape[1]),
        'n_obs': n_obs,
        'fill_rate': fill_rate,
    }
    return M_full, meta


def run_snapshot(name, label, json_path, max_iter, workers, ranks):
    t0 = time.time()
    M_full, meta = _load_snapshot_matrix(json_path)
    folds = _generate_per_model_folds(M_full)
    print(
        f"[{name}] {meta['n_models']}x{meta['n_benchmarks']} "
        f"({meta['n_obs']} obs, {meta['fill_rate']*100:.2f}% fill), "
        f"{len(folds)} folds, max_iter={max_iter}",
        flush=True,
    )
    out = {
        'label': label,
        'meta': meta,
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
        description='Run Soft-Impute SVD rank sweep across score-matrix snapshots.'
    )
    parser.add_argument('--april-json', required=True, help='Path to April 2026 snapshot JSON.')
    parser.add_argument('--august-json', required=True, help='Path to August 2026 snapshot JSON.')
    parser.add_argument('--december-json', required=True, help='Path to December 2026 snapshot JSON.')
    parser.add_argument('--max-iter', type=int, default=500, help='Soft-Impute max iterations (default: 500).')
    parser.add_argument('--workers', type=int, default=16, help='Parallel worker count (default: 16).')
    parser.add_argument(
        '--output',
        default=os.path.join(HERE, 'results.json'),
        help='Output JSON path (default: %(default)s).',
    )
    args = parser.parse_args()

    snapshot_specs = [
        ('april_2026', 'April 2026', args.april_json),
        ('august_2026', 'August 2026', args.august_json),
        ('december_2026', 'December 2026', args.december_json),
    ]
    results = {
        'config': {
            'seed': SEED,
            'n_seeds': N_SEEDS,
            'n_folds': N_FOLDS,
            'min_scores': MIN_SCORES,
            'm_threshold': M_THRESHOLD,
            'b_threshold': B_THRESHOLD,
            'max_iter': int(args.max_iter),
            'ranks': RANKS,
            'methods': ['identity_svd', 'logit_svd'],
        },
        'ranks': RANKS,
        'snapshots': {},
    }
    for key, label, path in snapshot_specs:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Snapshot JSON not found for {key}: {path}')
        results['snapshots'][key] = run_snapshot(
            key, label, path, args.max_iter, args.workers, RANKS
        )
    write_json(args.output, results)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
