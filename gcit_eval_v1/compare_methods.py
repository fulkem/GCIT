"""Direct paired comparison, using the existing topology evaluator's seed-level AUROC."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from kras_gcit.config import CELL_LINES, HEADLINE_Q, FINAL_SEEDS
from kras_gcit.metrics import bh_fdr
from paired_stats import paired_signflip

KEY = ['cell_line','target_time_h','q','task','variant','seed']
VARIANTS = ('real','rewired','nograph')

def compare(pw, st):
    expected = set(itertools.product(CELL_LINES,(24,48,72),HEADLINE_Q,('onset','transient'),VARIANTS,FINAL_SEEDS))
    for df in (pw, st):
        if df.duplicated(KEY).any() or set(df[KEY].itertuples(index=False,name=None)) != expected:
            raise ValueError('Incomplete or duplicate seed metric grid')
    d = pw[KEY+['conditional_auroc']].merge(st[KEY+['conditional_auroc']], on=KEY, validate='one_to_one',suffixes=('_pw','_st'))
    d['difference_st_minus_pw'] = d.conditional_auroc_st-d.conditional_auroc_pw
    rows=[]
    for key,g in d.groupby(KEY[:-1]):
        x=g.difference_st_minus_pw.to_numpy(); effect,p=paired_signflip(x)
        rows.append(dict(zip(KEY[:-1],key)) | dict(mean_paired_diff=effect,p_two_sided=p,n_finite_pairs=int(np.isfinite(x).sum()),n_positive_seeds=int((x>0).sum()),mean_pw=g.conditional_auroc_pw.mean() if np.isfinite(x).all() else np.nan,mean_st=g.conditional_auroc_st.mean() if np.isfinite(x).all() else np.nan))
    r=pd.DataFrame(rows)
    r['family']=np.where(r.cell_line=='HCT116','development','historical_targets')
    r['bh_q']=np.nan
    for _,idx in r.groupby(['family','variant']).groups.items():
        r.loc[idx,'bh_q']=bh_fdr(r.loc[idx,'p_two_sided'])
    r['primary_72h_onset']=(r.target_time_h==72)&(r.task=='onset')&(r.variant=='real')
    r['supported_st_improvement']=(r.mean_paired_diff>0)&(r.bh_q<=.05)
    return d,r

def main():
    p=argparse.ArgumentParser();p.add_argument('--temporal',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    root=Path(a.temporal);out=Path(a.out)
    def read(mode):
        return pd.concat([pd.read_csv(root/mode/t/'topology/seed_union_metrics.tsv',sep='\t') for t in CELL_LINES],ignore_index=True)
    d,r=compare(read('piecewise'),read('source_trajectory'))
    out.mkdir(parents=True,exist_ok=False)
    d.to_csv(out/'paired_seed_metrics.tsv',sep='\t',index=False);r.to_csv(out/'matched_method_comparison.tsv',sep='\t',index=False)
    print('METHOD_COMPARISON_PASS',len(r),'cells')
if __name__=='__main__':main()
