"""Run existing evaluators per fold on its own universe, then re-correct the 90/15 cells.
BH families: historical targets (LS174T, SW480: 60/10 cells) and development (HCT116: 30/5), never pooled.
No modification to historic evaluator code or model selection.
"""
import argparse,sys,subprocess
from pathlib import Path
import pandas as pd,numpy as np
from kras_gcit.config import CELL_LINES,CONFIRMATORY_TARGETS
from kras_gcit.metrics import bh_fdr
from audit import audit

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);p.add_argument('--permutations',type=int,default=4999);p.add_argument('--bootstrap',type=int,default=1000);a=p.parse_args();audit(a.root); tasks=pd.read_csv(Path(a.root)/'tasks.tsv',sep='\t');
 for t in CELL_LINES:
  for col,file in [('obs','observed.tsv.gz'),('manifest','manifest.json')]:
   assert set(tasks.loc[tasks.target==t,col].map(lambda x:str(Path(x).resolve())))=={str((Path(a.prepared)/t/file).resolve())},'evaluation inputs differ from training'
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 for mode in ('piecewise','source_trajectory'):
  r=Path(a.root)/mode/'runs';dst=out/mode;dst.mkdir();base=[];learn=[];topo=[]
  for t in CELL_LINES:
   d=Path(a.prepared)/t;target=dst/t;target.mkdir();common=['--predictions-root',str(r),'--observed-gene-table',str(d/'observed.tsv.gz'),'--processed-manifest',str(d/'manifest.json'),'--targets',t]
   for module,sub,extra in [('evaluate_conditional_learnability','learn',['--permutations',str(a.permutations)]),('evaluate_against_baselines','baselines',['--bootstrap',str(a.bootstrap)]),('compare_graph_variants','topology',[]),('evaluate_evolution','evolution',[])]:
    code=f'import {module} as m; m.HEADLINE_HORIZONS=(24,48,72); m.main()';subprocess.run([sys.executable,'-c',code,*common,'--out-dir',str(target/sub),*extra],check=True)
   learn.append(pd.read_csv(target/'learn/cell_metrics.tsv',sep='\t'));base.append(pd.read_csv(target/'baselines/baseline_panel_summary.tsv',sep='\t'));topo.append(pd.read_csv(target/'topology/variant_comparisons.tsv',sep='\t'))
   for v in ('real','rewired','nograph'):
    files=sorted((r/t/v).glob('seed_*/predictions.tsv.gz')); subprocess.run([sys.executable,'-m','horizon_diagnostics','--observed-gene-table',str(d/'observed.tsv.gz'),'--processed-manifest',str(d/'manifest.json'),'--target-line',t,'--predictions',*map(str,files),'--label',v,'--out-dir',str(target/'horizon')],check=True)
  l=pd.concat(learn,ignore_index=True);b=pd.concat(base,ignore_index=True);z=pd.concat(topo,ignore_index=True);assert len(l)==len(b)==90 and b.primary_added_value_cell.sum()==15
  # HCT116 was the GCIT development line (docs/ANALYSIS_PLAN.md; manuscript Methods), so it is
  # never pooled with the historical targets: BH is applied within each family separately.
  fam=lambda d:np.where(d.cell_line.astype(str).isin(CONFIRMATORY_TARGETS),'historical_targets','development')
  def bh_by(d,pcol,mask=None):
   q=pd.Series(np.nan,index=d.index)
   for f in ('historical_targets','development'):
    ii=d.index[(d.family==f)&(True if mask is None else mask)]
    if len(ii):q.loc[ii]=bh_fdr(d.loc[ii,pcol])
   return q
  l['family']=fam(l);l['bh_q']=bh_by(l,'p');l['learnable']=(l.effect_vs_chance>0)&(l.bh_q<=.05);l.to_csv(dst/'learnability_90.tsv',sep='\t',index=False)
  # drop misleading inherited column labels and recompute every affected decision.
  b=b.drop(columns=['bh_q_all24','bh_q_primary6','beats_best_baseline_primary_fdr','beats_best_baseline_all24_fdr']);b['family']=fam(b);b['bh_q_all90']=bh_by(b,'bootstrap_tail_p_one_sided');idx=b.primary_added_value_cell.astype(bool);b['bh_q_primary15']=bh_by(b,'bootstrap_tail_p_one_sided',idx);ok=(b.difference_vs_observed_best>0)&(b.bootstrap_diff_vs_bestpanel_ci_low>0);b['beats_best_baseline_primary_fdr']=idx&ok&(b.bh_q_primary15<=.05);b['beats_best_baseline_all90_fdr']=ok&(b.bh_q_all90<=.05);b.to_csv(dst/'added_value_90.tsv',sep='\t',index=False)
  z['family']=fam(z);z['bh_q']=np.nan
  for c,ii in z.groupby(['contrast','family']).groups.items():z.loc[ii,'bh_q']=bh_fdr(z.loc[ii,'p_exact_signflip'])
  z['supported']=(z.mean_paired_seed_diff>0)&(z.bh_q<=.05);z.to_csv(dst/'topology.tsv',sep='\t',index=False)
if __name__=='__main__':main()
