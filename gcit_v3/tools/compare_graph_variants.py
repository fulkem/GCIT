#!/usr/bin/env python
from __future__ import annotations
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, FINAL_SEEDS, HEADLINE_HORIZONS, HEADLINE_Q, FrozenConfig
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.eval_utils import load_seed_score, union_mask, cell_arrays, conditional_auc_for_mask, require_confirmatory_predictions_complete
from kras_gcit.metrics import bh_fdr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions-root', required=True)
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--targets', nargs='+', required=True, choices=CELL_LINES)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    obs = load_observed(a.observed_gene_table)
    rows = load_manifest(a.processed_manifest)
    cfg = FrozenConfig()

    seedrows = []
    for target in a.targets:
        umask = union_mask(rows, obs, target)
        for h in HEADLINE_HORIZONS:
            score_cache = {}
            for var, seed in itertools.product(['real','rewired','nograph'], FINAL_SEEDS):
                score_cache[(var,seed)] = load_seed_score(
                    a.predictions_root, target, var, seed, h, column='abs_score_pred'
                )[1]
            for q in HEADLINE_Q:
                for task in ('onset','transient'):
                    _,_,_,elig,yfull,aa,st = cell_arrays(obs,target,h,q,task,cfg)
                    m = umask[elig]
                    for var, seed in itertools.product(['real','rewired','nograph'], FINAL_SEEDS):
                        orient = 1.0 if task == 'onset' else -1.0
                        score = orient * score_cache[(var,seed)][elig]
                        auc,_,_,_ = conditional_auc_for_mask(yfull,score,aa,st,m,cfg)
                        seedrows.append({
                            'cell_line':target,'target_time_h':h,'q':q,'task':task,
                            'variant':var,'seed':seed,'conditional_auroc':auc,
                        })

    s = pd.DataFrame(seedrows)
    s.to_csv(out/'seed_union_metrics.tsv', sep='\t', index=False)

    contrasts = [('real','rewired'),('real','nograph'),('rewired','nograph')]
    keys = ['cell_line','target_time_h','q','task']
    res = []
    for key,g in s.groupby(keys):
        for A,B in contrasts:
            diffs = []
            for seed in FINAL_SEEDS:
                aa = g[(g.variant==A)&(g.seed==seed)].conditional_auroc
                bb = g[(g.variant==B)&(g.seed==seed)].conditional_auroc
                if len(aa)!=1 or len(bb)!=1:
                    raise RuntimeError(f'missing paired seed result {key} {A}/{B} seed={seed}')
                diffs.append(float(aa.iloc[0]-bb.iloc[0]))
            diffs = np.asarray(diffs,float)
            D = float(np.mean(diffs))
            null = []
            for bits in range(1 << len(FINAL_SEEDS)):
                signs = np.array([1 if ((bits>>i)&1) else -1 for i in range(len(FINAL_SEEDS))])
                null.append(float(np.mean(diffs*signs)))
            null = np.asarray(null)
            p = float(np.mean(null >= D))
            res.append({
                **dict(zip(keys,key)),
                'contrast':f'{A}>{B}',
                'mean_paired_seed_diff':D,
                'n_positive_seeds':int(np.sum(diffs>0)),
                'p_exact_signflip':p,
            })

    r = pd.DataFrame(res)
    r['bh_q'] = np.nan
    r['supported'] = False
    for contrast,idx in r.groupby('contrast').groups.items():
        qv = bh_fdr(r.loc[idx,'p_exact_signflip'].to_numpy())
        r.loc[idx,'bh_q'] = qv
        r.loc[idx,'supported'] = (
            (r.loc[idx,'mean_paired_seed_diff'].to_numpy()>0) & (qv<=0.05)
        )
    r.to_csv(out/'variant_comparisons.tsv', sep='\t', index=False)
    print(r[r.supported].to_string(index=False))


if __name__ == '__main__':
    main()
