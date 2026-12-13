#!/usr/bin/env python
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm

from kras_gcit.config import CELL_LINES, HEADLINE_HORIZONS, HEADLINE_Q, FrozenConfig
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.eval_utils import mean_score, union_mask, cell_arrays, require_confirmatory_predictions_complete
from kras_gcit.metrics import residualize_within_strata, bh_fdr


def read_gmt(path):
    out={}
    with open(path) as f:
        for line in f:
            p=line.rstrip('\n').split('\t')
            if len(p)>=3: out[p[0]]=set(p[2:])
    return out


def van_elteren(member,score,strata):
    member=np.asarray(member,bool);score=np.asarray(score,float);strata=np.asarray(strata)
    U=E=V=0.0;pairs=0
    for b in np.unique(strata):
        m=strata==b;yy=member[m];n1=int(yy.sum());n0=int((~yy).sum());n=n1+n0
        if n1<2 or n0<2: continue
        ranks=rankdata(score[m],method='average');R=float(ranks[yy].sum());u=R-n1*(n1+1)/2
        U+=u;E+=n1*n0/2;V+=n1*n0*(n+1)/12;pairs+=n1*n0
    if V<=0:return np.nan,np.nan,0
    return float(U/max(pairs,1)-0.5),float(norm.sf((U-E)/math.sqrt(V))),pairs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions-root',required=True)
    ap.add_argument('--observed-gene-table',required=True)
    ap.add_argument('--processed-manifest',required=True)
    ap.add_argument('--hallmark-gmt',required=True)
    ap.add_argument('--targets',nargs='+',required=True,choices=CELL_LINES)
    ap.add_argument('--variant',choices=['real','rewired','nograph'],default='real')
    ap.add_argument('--out-dir',required=True)
    a=ap.parse_args();require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False)
    obs=load_observed(a.observed_gene_table);manifest=load_manifest(a.processed_manifest);gmt=read_gmt(a.hallmark_gmt);cfg=FrozenConfig();genes=np.asarray(obs.genes)
    rows=[]
    for target in a.targets:
        umask=union_mask(manifest,obs,target)
        for h in HEADLINE_HORIZONS:
            _,score_all=mean_score(a.predictions_root,target,a.variant,h,column='abs_score_pred')
            for q in HEADLINE_Q:
                for task in ('onset','transient'):
                    _,_,_,elig,y,aa,st=cell_arrays(obs,target,h,q,task,cfg)
                    m=umask[elig]
                    yy=y[m]; aaa=aa[m]; sst=st[m]
                    score=(score_all[elig][m] if task=='onset' else -score_all[elig][m])
                    res=residualize_within_strata(score,aaa,sst)
                    true=yy==1
                    gt=genes[elig][m][true]; gst=sst[true]; gscr=res[true]
                    for hm,hgenes in gmt.items():
                        mem=np.array([g in hgenes for g in gt],bool)
                        if mem.sum()<5 or (~mem).sum()<5:eff=p=np.nan; pairs=0
                        else:eff,p,pairs=van_elteren(mem,gscr,gst)
                        rows.append({'cell_line':target,'target_time_h':h,'q':q,'task':task,'variant':a.variant,'hallmark':hm,'aggregate_effect':eff,'p':p,'n_program_true_transition_genes':int(mem.sum()),'program_pairs':int(pairs)})
    d=pd.DataFrame(rows);d['bh_q']=np.nan;d['anticipated_program']=False
    for _,idx in d.groupby(['cell_line','target_time_h','q','task','variant']).groups.items():
        qv=bh_fdr(d.loc[idx,'p'].to_numpy());d.loc[idx,'bh_q']=qv;d.loc[idx,'anticipated_program']=(d.loc[idx,'aggregate_effect'].to_numpy()>0)&(qv<=0.05)
    d.to_csv(out/'hallmark_anticipation.tsv',sep='\t',index=False)
    print(d[d.anticipated_program].to_string(index=False))


if __name__=='__main__':main()
