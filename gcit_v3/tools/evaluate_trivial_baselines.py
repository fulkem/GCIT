#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, HEADLINE_HORIZONS, HEADLINE_Q, FrozenConfig
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.eval_utils import union_mask, cell_arrays, source_baseline_scores, require_confirmatory_predictions_complete
from kras_gcit.metrics import conditional_auc


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--observed-gene-table',required=True)
    ap.add_argument('--processed-manifest',required=True)
    ap.add_argument('--predictions-root')
    ap.add_argument('--targets',nargs='+',required=True,choices=CELL_LINES)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    if any(t in ('LS174T','SW480') for t in a.targets):
        if not a.predictions_root:
            raise RuntimeError('--predictions-root is required for confirmatory targets so the 72-fit blind can be enforced')
        require_confirmatory_predictions_complete(a.predictions_root, a.targets)
    obs=load_observed(a.observed_gene_table); rows=load_manifest(a.processed_manifest); cfg=FrozenConfig(); out=[]
    for target in a.targets:
        umask=union_mask(rows,obs,target)
        for h in HEADLINE_HORIZONS:
            for q in HEADLINE_Q:
                for task in ('onset','transient'):
                    _,_,_,elig,y,aa,st=cell_arrays(obs,target,h,q,task,cfg);m=umask[elig]
                    bases=source_baseline_scores(obs,rows,target,h,q,task,cfg)
                    for name,score_full in bases.items():
                        yy=y[m];score=np.asarray(score_full,float)[elig][m];aaa=aa[m];sst=st[m]
                        auc=np.nan
                        if (yy==1).sum()>=cfg.min_class and (yy==0).sum()>=cfg.min_class:
                            auc=conditional_auc(yy,score,aaa,strata=sst,n_bins=cfg.rank_bins)[0]
                        out.append({'cell_line':target,'target_time_h':h,'q':q,'task':task,'baseline':name,'conditional_auroc':auc,'effect_vs_chance':auc-0.5 if np.isfinite(auc) else np.nan,'n_pos':int((yy==1).sum()),'n_neg':int((yy==0).sum())})
    d=pd.DataFrame(out);d.to_csv(a.out,sep='\t',index=False)
    print(d.sort_values(['cell_line','target_time_h','q','task','conditional_auroc'],ascending=[True,True,True,True,False]).to_string(index=False))


if __name__=='__main__':main()
