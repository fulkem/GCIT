#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, HEADLINE_HORIZONS, HEADLINE_Q, TRIVIAL_BASELINES, FrozenConfig, ADDED_VALUE_PRIMARY_HORIZONS, ADDED_VALUE_PRIMARY_TASKS
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.eval_utils import mean_score, union_mask, cell_arrays, source_baseline_scores, require_confirmatory_predictions_complete
from kras_gcit.metrics import conditional_auc, bh_fdr


def _auc(y, score, a, st, cfg):
    if (y==1).sum() < cfg.min_class or (y==0).sum() < cfg.min_class:
        return np.nan
    return conditional_auc(y, score, a, strata=st, n_bins=cfg.rank_bins)[0]


def _stratified_bootstrap_indices(st, rng):
    idx=[]
    for b in np.unique(st):
        ii=np.flatnonzero(st==b)
        if len(ii):
            idx.append(rng.choice(ii,size=len(ii),replace=True))
    return np.concatenate(idx) if idx else np.empty(0,dtype=int)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions-root',required=True)
    ap.add_argument('--observed-gene-table',required=True)
    ap.add_argument('--processed-manifest',required=True)
    ap.add_argument('--variant',choices=['real','rewired','nograph'],default='real')
    ap.add_argument('--targets',nargs='+',required=True,choices=CELL_LINES)
    ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=20260927)
    ap.add_argument('--out-dir',required=True)
    a=ap.parse_args();require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=False)
    obs=load_observed(a.observed_gene_table); rows=load_manifest(a.processed_manifest); cfg=FrozenConfig(); rng=np.random.default_rng(a.seed)
    detail=[]; summary=[]

    for target in a.targets:
        umask=union_mask(rows,obs,target)
        pred_cache={h:mean_score(a.predictions_root,target,a.variant,h,column='abs_score_pred')[1] for h in HEADLINE_HORIZONS}
        for h in HEADLINE_HORIZONS:
            for q in HEADLINE_Q:
                for task in ('onset','transient'):
                    _,_,_,elig,yfull,aa_full,st_full=cell_arrays(obs,target,h,q,task,cfg)
                    m=umask[elig]
                    y=yfull[m]; aa=aa_full[m]; st=st_full[m]
                    orient=1.0 if task=='onset' else -1.0
                    gcit=orient*pred_cache[h][elig][m]
                    base_all=source_baseline_scores(obs,rows,target,h,q,task,cfg)
                    bases={k:np.asarray(v,float)[elig][m] for k,v in base_all.items()}

                    gcit_auc=_auc(y,gcit,aa,st,cfg)
                    base_auc={k:_auc(y,v,aa,st,cfg) for k,v in bases.items()}
                    finite={k:v for k,v in base_auc.items() if np.isfinite(v)}
                    best_name=max(finite,key=finite.get) if finite else None
                    best_auc=finite.get(best_name,np.nan) if best_name else np.nan

                    for k,v in base_auc.items():
                        detail.append({'cell_line':target,'target_time_h':h,'q':q,'task':task,'variant':a.variant,'comparator':k,'gcit_auc':gcit_auc,'baseline_auc':v,'difference':gcit_auc-v if np.isfinite(gcit_auc) and np.isfinite(v) else np.nan})

                    diffs=[]
                    if np.isfinite(gcit_auc) and finite:
                        for _ in range(int(a.bootstrap)):
                            bi=_stratified_bootstrap_indices(st,rng)
                            yy=y[bi]; aaa=aa[bi]; sst=st[bi]
                            ga=_auc(yy,gcit[bi],aaa,sst,cfg)
                            if not np.isfinite(ga):
                                continue
                            ba=[]
                            for k in TRIVIAL_BASELINES:
                                x=_auc(yy,bases[k][bi],aaa,sst,cfg)
                                if np.isfinite(x): ba.append(x)
                            if ba: diffs.append(ga-max(ba))
                    diffs=np.asarray(diffs,float)
                    lo=float(np.quantile(diffs,0.025)) if len(diffs)>=50 else np.nan
                    hi=float(np.quantile(diffs,0.975)) if len(diffs)>=50 else np.nan
                    p_boot=float((1.0 + np.sum(diffs <= 0.0)) / (len(diffs) + 1.0)) if len(diffs)>=50 else np.nan
                    primary = bool(int(h) in ADDED_VALUE_PRIMARY_HORIZONS and str(task) in ADDED_VALUE_PRIMARY_TASKS)
                    summary.append({
                        'cell_line':target,'target_time_h':h,'q':q,'task':task,'variant':a.variant,
                        'gcit_auc':gcit_auc,'best_baseline':best_name,'best_baseline_auc':best_auc,
                        'difference_vs_observed_best':gcit_auc-best_auc if np.isfinite(gcit_auc) and np.isfinite(best_auc) else np.nan,
                        'bootstrap_diff_vs_bestpanel_ci_low':lo,'bootstrap_diff_vs_bestpanel_ci_high':hi,
                        'bootstrap_replicates_valid':int(len(diffs)),
                        'bootstrap_tail_p_one_sided':p_boot,
                        'primary_added_value_cell':primary,
                        'bootstrap_note':'paired gene bootstrap within frozen magnitude strata; one-sided tail p is approximate and CI measures gene-level stability, not biological replicate uncertainty',
                    })

    pd.DataFrame(detail).to_csv(out/'baseline_comparisons_long.tsv',sep='\t',index=False)
    s=pd.DataFrame(summary)
    s['bh_q_all24']=bh_fdr(s['bootstrap_tail_p_one_sided'].to_numpy(float))
    s['bh_q_primary6']=np.nan
    idx=np.flatnonzero(s['primary_added_value_cell'].to_numpy(bool))
    if len(idx):
        s.loc[idx,'bh_q_primary6']=bh_fdr(s.loc[idx,'bootstrap_tail_p_one_sided'].to_numpy(float))
    s['beats_best_baseline_panel_ci']=s['bootstrap_diff_vs_bestpanel_ci_low']>0
    s['beats_best_baseline_primary_fdr']=(
        s['primary_added_value_cell'] &
        (s['difference_vs_observed_best']>0) &
        (s['bootstrap_diff_vs_bestpanel_ci_low']>0) &
        (s['bh_q_primary6']<=0.05)
    )
    s['beats_best_baseline_all24_fdr']=(
        (s['difference_vs_observed_best']>0) &
        (s['bootstrap_diff_vs_bestpanel_ci_low']>0) &
        (s['bh_q_all24']<=0.05)
    )
    s.to_csv(out/'baseline_panel_summary.tsv',sep='\t',index=False)
    print(s.to_string(index=False))


if __name__=='__main__':
    main()
