#!/usr/bin/env python
"""Horizon-collapse diagnostics computed directly from refit predictions.

For each target line, compares forecasts across horizons with the observed
states and the source-mean reference:
  * horizon_similarity.tsv  - Spearman between horizons (24-48, 48-72, 24-72)
  * horizon_change.tsv      - Spearman of predicted vs observed change (|z|_h2 - |z|_h1)
GCIT scores are the across-seed mean of `abs_score_pred` (as in the manuscript).
Uses only finished predictions and the observed table; it never feeds training.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import sources_for_target
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.config import FINAL_SEEDS
from kras_gcit.eval_utils import union_mask

PAIRS = [(24, 48), (48, 72), (24, 72)]


def diagnostics(obs, pred, target, genes=None):
    """pred: rows with gene, target_time_h, abs_score_pred (any number of seeds)."""
    required = {'gene','target_time_h','abs_score_pred'}
    if not required.issubset(pred.columns):
        raise ValueError(f'missing prediction columns: {required-set(pred.columns)}')
    if 'cell_line' in pred and set(pred.cell_line.astype(str)) != {target}:
        raise ValueError('unexpected prediction target')
    if 'variant' in pred and pred.variant.nunique() != 1:
        raise ValueError('mixed graph variants')
    keys = ['target_time_h','gene']
    if 'seed' in pred: keys.insert(0,'seed')
    if pred.duplicated(keys).any(): raise ValueError('duplicate prediction rows')
    for _, frame in pred.groupby(keys[:-1]):
        if set(frame.gene) != set(obs.genes):
            raise ValueError('prediction gene universe differs from observed table')
    if set(pred.target_time_h) != {24,48,72}:
        raise ValueError('incorrect horizons')
    if 'seed' in pred and any(set(f.target_time_h)!={24,48,72} for _,f in pred.groupby('seed')):
        raise ValueError('missing horizon within a seed')
    if not np.isfinite(pred.abs_score_pred).all(): raise ValueError('nonfinite scores')
    gcit = pred.groupby(['target_time_h', 'gene']).abs_score_pred.mean().unstack(0)
    gcit = gcit.reindex(obs.genes)
    srcs = sources_for_target(target)
    series = {
        'observed': {h: obs.frame(target, h)['abs_z'].to_numpy(float) for h in (24, 48, 72)},
        'source_mean': {h: np.mean([obs.frame(s, h)['abs_z'].to_numpy(float) for s in srcs], axis=0)
                        for h in (24, 48, 72)},
        'gcit': {h: gcit[h].to_numpy(float) for h in (24, 48, 72)},
    }
    mask = np.ones(len(obs.genes), bool) if genes is None else np.isin(obs.genes, list(genes))
    if mask.sum() < 3: raise ValueError("fewer than three selected genes")
    sim, chg = [], []
    for lab, v in series.items():
        for h1, h2 in PAIRS:
            sim.append(dict(cell_line=target, series=lab, pair=f'{h1}-{h2}',
                            spearman=spearmanr(v[h1][mask], v[h2][mask]).statistic))
    o = series['observed']
    for lab in ('gcit', 'source_mean'):
        v = series[lab]
        for h1, h2 in PAIRS:
            chg.append(dict(cell_line=target, series=lab, pair=f'{h1}-{h2}',
                            spearman_with_observed_change=spearmanr(
                                (v[h2] - v[h1])[mask], (o[h2] - o[h1])[mask]).statistic))
    return pd.DataFrame(sim), pd.DataFrame(chg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--target-line', required=True)
    ap.add_argument('--predictions', nargs='+', required=True,
                    help='predictions.tsv.gz files (one per seed) for one target/variant')
    universe=ap.add_mutually_exclusive_group(required=True)
    universe.add_argument('--gene-list', help='file with one gene per line (U_PPI)')
    universe.add_argument('--processed-manifest', help='compute union-of-REAL-scaffolds universe')
    ap.add_argument('--label', default='gcit', help='label written to the output')
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    obs = load_observed(a.observed_gene_table)
    pred = pd.concat([pd.read_csv(p, sep='\t') for p in a.predictions], ignore_index=True)
    if set(pred.seed) != set(FINAL_SEEDS) or len(a.predictions)!=len(FINAL_SEEDS):
        raise ValueError("require exactly the 12 frozen seeds")
    genes = None
    if a.gene_list:
        genes = [g.strip() for g in Path(a.gene_list).read_text().split() if g.strip()]
    if a.processed_manifest:
        genes=np.asarray(obs.genes)[union_mask(load_manifest(a.processed_manifest),obs,a.target_line)]
    sim, chg = diagnostics(obs, pred, a.target_line, genes)
    for d in (sim,chg): d["n_genes"]=len(set(genes)&set(obs.genes))
    for d in (sim, chg):
        d['series'] = d['series'].replace({'gcit': a.label})
        d['n_seeds'] = pred.seed.nunique() if 'seed' in pred else np.nan
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    sim.to_csv(out / f'horizon_similarity_{a.target_line}_{a.label}.tsv', sep='\t', index=False)
    chg.to_csv(out / f'horizon_change_{a.target_line}_{a.label}.tsv', sep='\t', index=False)
    print(sim.to_string(index=False)); print(chg.to_string(index=False))


if __name__ == '__main__':
    main()
