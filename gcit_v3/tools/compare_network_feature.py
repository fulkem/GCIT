#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, FINAL_SEEDS, HEADLINE_HORIZONS, HEADLINE_Q, INTERACTOMES, FrozenConfig
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.eval_utils import (
    union_mask,
    cell_arrays,
    pooled_real_neighbor_mean_abs_z12,
    pooled_neighbor_mean_abs_z12_from_graphs,
    require_confirmatory_predictions_complete,
    residualize_score_on_origin_covariates,
    edge_endpoint_pearson,
    real_graphs,
)
from kras_gcit.metrics import conditional_auc, bh_fdr
from common import multigraph_for_variant


def _auc(y, score, a, st, cfg):
    if (y == 1).sum() < cfg.min_class or (y == 0).sum() < cfg.min_class:
        return np.nan
    return conditional_auc(y, score, a, strata=st, n_bins=cfg.rank_bins)[0]


def _stratified_bootstrap_indices(st, rng):
    pieces = []
    for b in np.unique(st):
        ii = np.flatnonzero(st == b)
        if len(ii):
            pieces.append(rng.choice(ii, size=len(ii), replace=True))
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=int)


def _adjust(score, log_cpm, abs12):
    return residualize_score_on_origin_covariates(score, log_cpm, abs12)


def _source_only_adjusted_sign(obs, rows, target, horizon, q, task, cfg):
    """Choose +/- direction using only the two source lines after covariate adjustment."""
    vals = {1.0: [], -1.0: []}
    for line in obs.by_line:
        if str(line) == str(target):
            continue
        umask = union_mask(rows, obs, line)
        _, _, _, elig, y, aa, st = cell_arrays(obs, line, horizon, q, task, cfg)
        m = umask[elig]
        yy = y[m]
        if (yy == 1).sum() < cfg.min_class or (yy == 0).sum() < cfg.min_class:
            continue
        raw = pooled_real_neighbor_mean_abs_z12(obs, rows, line)[elig][m]
        f12 = obs.frame(line, 12)
        cpm = np.log1p(np.maximum(f12['mean_pair_cpm'].to_numpy(float), 0.0))[elig][m]
        adj = _adjust(raw, cpm, aa[m])
        for sign in (1.0, -1.0):
            a = _auc(yy, sign * adj, aa[m], st[m], cfg)
            if np.isfinite(a):
                vals[sign].append(a)
    mp = np.mean(vals[1.0]) if vals[1.0] else -np.inf
    mn = np.mean(vals[-1.0]) if vals[-1.0] else -np.inf
    return 1.0 if mp >= mn else -1.0


def _assortativity_rows(obs, rows, target, rewired_by_seed):
    log_cpm = np.log1p(np.maximum(obs.frame(target, 12)['mean_pair_cpm'].to_numpy(float), 0.0))
    out = []
    real = real_graphs(rows, obs, target)
    for inter, e in zip(INTERACTOMES, real):
        out.append({
            'cell_line': target, 'variant': 'real', 'rewired_seed': np.nan,
            'interactome': inter, 'n_edges': int(e.shape[1]),
            'log_cpm_endpoint_pearson': edge_endpoint_pearson(log_cpm, e),
        })
    pooled = np.concatenate(real, axis=1) if real else np.empty((2, 0), dtype=np.int64)
    out.append({
        'cell_line': target, 'variant': 'real', 'rewired_seed': np.nan,
        'interactome': 'POOLED', 'n_edges': int(pooled.shape[1]),
        'log_cpm_endpoint_pearson': edge_endpoint_pearson(log_cpm, pooled),
    })
    for seed, graphs in rewired_by_seed.items():
        for inter, e in zip(INTERACTOMES, graphs):
            out.append({
                'cell_line': target, 'variant': 'rewired', 'rewired_seed': int(seed),
                'interactome': inter, 'n_edges': int(e.shape[1]),
                'log_cpm_endpoint_pearson': edge_endpoint_pearson(log_cpm, e),
            })
        pooled = np.concatenate(graphs, axis=1) if graphs else np.empty((2, 0), dtype=np.int64)
        out.append({
            'cell_line': target, 'variant': 'rewired', 'rewired_seed': int(seed),
            'interactome': 'POOLED', 'n_edges': int(pooled.shape[1]),
            'log_cpm_endpoint_pearson': edge_endpoint_pearson(log_cpm, pooled),
        })
    return out


def main():
    ap = argparse.ArgumentParser(
        description='Covariate-adjusted model-free topology comparator: pooled REAL neighbour-|z12| versus 12 degree-preserving rewires.'
    )
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--rewired-root', required=True)
    ap.add_argument('--predictions-root')
    ap.add_argument('--targets', nargs='+', required=True, choices=CELL_LINES)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20260928)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    if any(t in ('LS174T', 'SW480') for t in a.targets):
        if not a.predictions_root:
            raise RuntimeError('--predictions-root is required for confirmatory targets so the 72-fit blind can be enforced')
        require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    obs = load_observed(a.observed_gene_table)
    rows = load_manifest(a.processed_manifest)
    cfg = FrozenConfig()
    rng = np.random.default_rng(a.seed)

    long_rows = []
    summary = []
    assortativity = []

    for target in a.targets:
        umask = union_mask(rows, obs, target)
        abs12 = obs.frame(target, 12)['abs_z'].to_numpy(float)
        log_cpm12 = np.log1p(np.maximum(obs.frame(target, 12)['mean_pair_cpm'].to_numpy(float), 0.0))
        real_feature = pooled_real_neighbor_mean_abs_z12(obs, rows, target)

        rewired_features = {}
        rewired_graphs = {}
        for seed in FINAL_SEEDS:
            graphs, _, _ = multigraph_for_variant(
                rows, obs, target, 'rewired', seed, a.rewired_root, 'final'
            )
            rewired_graphs[seed] = graphs
            rewired_features[seed] = pooled_neighbor_mean_abs_z12_from_graphs(abs12, graphs)
        assortativity.extend(_assortativity_rows(obs, rows, target, rewired_graphs))

        for h in HEADLINE_HORIZONS:
            for q in HEADLINE_Q:
                for task in ('onset', 'transient'):
                    _, _, _, elig, yfull, aa_full, st_full = cell_arrays(obs, target, h, q, task, cfg)
                    m = umask[elig]
                    y = yfull[m]
                    aa = aa_full[m]
                    st = st_full[m]
                    cpm = log_cpm12[elig][m]

                    sign = _source_only_adjusted_sign(obs, rows, target, h, q, task, cfg)
                    real_raw = sign * real_feature[elig][m]
                    rew_raw = {s: sign * v[elig][m] for s, v in rewired_features.items()}
                    real = _adjust(real_raw, cpm, aa)
                    rew = {s: _adjust(v, cpm, aa) for s, v in rew_raw.items()}

                    real_auc_raw = _auc(y, real_raw, aa, st, cfg)
                    real_auc = _auc(y, real, aa, st, cfg)
                    rew_auc_raw = {s: _auc(y, v, aa, st, cfg) for s, v in rew_raw.items()}
                    rew_auc = {s: _auc(y, v, aa, st, cfg) for s, v in rew.items()}
                    finite_rew = np.array([v for v in rew_auc.values() if np.isfinite(v)], dtype=float)
                    finite_rew_raw = np.array([v for v in rew_auc_raw.values() if np.isfinite(v)], dtype=float)
                    mean_rew = float(np.mean(finite_rew)) if len(finite_rew) else np.nan
                    mean_rew_raw = float(np.mean(finite_rew_raw)) if len(finite_rew_raw) else np.nan
                    d_obs = real_auc - mean_rew if np.isfinite(real_auc) and np.isfinite(mean_rew) else np.nan

                    for seed, auc in rew_auc.items():
                        long_rows.append({
                            'cell_line': target, 'target_time_h': h, 'q': q, 'task': task,
                            'source_only_sign': sign,
                            'real_auc_raw': real_auc_raw, 'real_auc_adjusted': real_auc,
                            'rewired_seed': seed,
                            'rewired_auc_raw': rew_auc_raw[seed], 'rewired_auc_adjusted': auc,
                            'real_minus_rewired_adjusted': real_auc - auc if np.isfinite(real_auc) and np.isfinite(auc) else np.nan,
                        })

                    diffs = []
                    if np.isfinite(real_auc) and len(finite_rew):
                        for _ in range(int(a.bootstrap)):
                            bi = _stratified_bootstrap_indices(st, rng)
                            if len(bi) == 0:
                                continue
                            ra = _auc(y[bi], real[bi], aa[bi], st[bi], cfg)
                            if not np.isfinite(ra):
                                continue
                            vals = []
                            for seed in FINAL_SEEDS:
                                x = _auc(y[bi], rew[seed][bi], aa[bi], st[bi], cfg)
                                if np.isfinite(x):
                                    vals.append(x)
                            if vals:
                                diffs.append(ra - float(np.mean(vals)))
                    diffs = np.asarray(diffs, dtype=float)
                    lo = float(np.quantile(diffs, 0.025)) if len(diffs) >= 50 else np.nan
                    hi = float(np.quantile(diffs, 0.975)) if len(diffs) >= 50 else np.nan
                    p = float((1.0 + np.sum(diffs <= 0.0)) / (len(diffs) + 1.0)) if len(diffs) >= 50 else np.nan

                    summary.append({
                        'cell_line': target, 'target_time_h': h, 'q': q, 'task': task,
                        'source_only_sign': sign,
                        'real_neighbor_auc_raw': real_auc_raw,
                        'mean_rewired_neighbor_auc_raw': mean_rew_raw,
                        'real_neighbor_auc_adjusted': real_auc,
                        'mean_rewired_neighbor_auc_adjusted': mean_rew,
                        'real_minus_mean_rewired_adjusted': d_obs,
                        'n_rewired_finite': int(len(finite_rew)),
                        'bootstrap_ci_low': lo,
                        'bootstrap_ci_high': hi,
                        'bootstrap_tail_p_one_sided': p,
                        'bootstrap_replicates_valid': int(len(diffs)),
                        'adjustment': 'score ~ intercept + log1p(mean_pair_cpm_12h) + abs_z12; conditional AUROC then residualizes within abs_z12 strata',
                    })

    pd.DataFrame(long_rows).to_csv(out / 'network_feature_rewired_long.tsv', sep='\t', index=False)
    pd.DataFrame(assortativity).to_csv(out / 'expression_assortativity.tsv', sep='\t', index=False)
    s = pd.DataFrame(summary)
    s['bh_q'] = bh_fdr(s['bootstrap_tail_p_one_sided'].to_numpy(float))
    s['topology_signal_supported'] = (
        (s['real_minus_mean_rewired_adjusted'] > 0) &
        (s['bootstrap_ci_low'] > 0) &
        (s['bh_q'] <= 0.05)
    )
    s.to_csv(out / 'network_feature_summary.tsv', sep='\t', index=False)
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()
