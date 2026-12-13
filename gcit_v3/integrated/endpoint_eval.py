"""Cross-experiment 72h concordance, evaluation-only. No endpoint training.
Same mapped, evaluable PPI gene support for every comparator within a fold.
"""
import argparse,json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
from kras_gcit.config import CELL_LINES,INTERACTOMES
from kras_gcit.data import load_observed,load_manifest,load_graph_full_universe
from kras_gcit.eval_utils import mean_score,union_mask
from audit import audit

def topk(a,genes,k):
 idx=np.lexsort((np.asarray(genes),-np.asarray(a)))[:k]; mask=np.zeros(len(a),bool);mask[idx]=True;return mask

def jaccard(a,b):
 n=np.sum(a|b);return float(np.sum(a&b)/n) if n else np.nan

def evaluate_fold(root,prep,t,endpoint,obs_path=None,manifest_path=None,mode_roots=None):
 d=Path(prep)/t; obs=load_observed(obs_path or d/'observed.tsv.gz'); rows=load_manifest(manifest_path or d/'manifest.json'); ep=pd.read_csv(endpoint,sep='\t',dtype={'gene':str});assert set(ep.cell_line)=={t} and not ep.gene.duplicated().any()
 ep=ep.set_index('gene').reindex(obs.genes); mask=union_mask(rows,obs,t)&np.isfinite(ep.log2FoldChange.to_numpy(float))&np.isfinite(ep.lfcSE.to_numpy(float));genes=np.asarray(obs.genes)[mask]; assert len(genes)>=20
 lfc=ep.log2FoldChange.to_numpy(float)[mask]; truth=np.abs(lfc); padj=ep.padj.to_numpy(float)[mask]; valid=np.isfinite(padj); y=(padj[valid]<=.05)&(truth[valid]>=1)
 vals={'persistence':obs.frame(t,12).abs_z.to_numpy(float)[mask],'source_mean':np.mean([obs.frame(s,72).abs_z.to_numpy(float) for s in CELL_LINES if s!=t],axis=0)[mask],'observed_longitudinal_72h':obs.frame(t,72).abs_z.to_numpy(float)[mask]}
 for mode in ('piecewise','source_trajectory'):
  for v in ('real','rewired','nograph'):
   g,a=mean_score(mode_roots[mode] if mode_roots else Path(root)/mode/'runs',t,v,72,column='abs_score_pred');assert list(g)==obs.genes;vals[f'{mode}_{v}']=a[mask]
 # Compare original-study observed response to endpoint signed LFC only when raw signed contrasts available.
 result=[];edges=[]; n=max(1,int(np.rint(.10*len(genes)))); active=topk(truth,genes,n); gi={g:i for i,g in enumerate(genes)}; full=np.asarray(obs.genes)
 for name,a in vals.items():
  pred=topk(a,genes,n); result.append(dict(target=t,method=name,n_genes=len(genes),n_tested=int(valid.sum()),n_deg=int(y.sum()),spearman_abs_lfc=spearmanr(a,truth).statistic,auroc=roc_auc_score(y,a[valid]) if len(np.unique(y))==2 else np.nan,auprc=average_precision_score(y,a[valid]) if len(np.unique(y))==2 else np.nan,deg_prevalence=float(y.mean()) if len(y) else np.nan,top10_gene_jaccard=jaccard(pred,active)))
  for inter in INTERACTOMES:
   e,_=load_graph_full_universe(rows,t,inter,obs.genes); pairs=[(gi[full[u]],gi[full[v]]) for u,v in e.T if full[u] in gi and full[v] in gi]; ee=np.array(pairs,dtype=int).reshape(-1,2); b=active[ee[:,0]]&active[ee[:,1]];p=pred[ee[:,0]]&pred[ee[:,1]];edges.append(dict(target=t,method=name,interactome=inter,n_common_edges=len(ee),observed_active_edges=int(b.sum()),pred_active_edges=int(p.sum()),active_edge_jaccard=jaccard(b,p)))
 return result,edges

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prepared',required=True);p.add_argument('--endpoints',required=True,help='directory HCT116.tsv LS174T.tsv SW480.tsv');p.add_argument('--out',required=True);a=p.parse_args();audit(a.root); tasks=pd.read_csv(Path(a.root)/'tasks.tsv',sep='\t');
 for t in CELL_LINES:
  for col,file in [('obs','observed.tsv.gz'),('manifest','manifest.json')]:
   assert set(tasks.loc[tasks.target==t,col].map(lambda x:str(Path(x).resolve())))=={str((Path(a.prepared)/t/file).resolve())},'evaluation inputs differ from training'
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False);m=[];e=[]
 for t in CELL_LINES:
  r,s=evaluate_fold(a.root,a.prepared,t,Path(a.endpoints)/f'{t}.tsv');m+=r;e+=s
 pd.DataFrame(m).to_csv(out/'endpoint_metrics.tsv',sep='\t',index=False);pd.DataFrame(e).to_csv(out/'endpoint_edges.tsv',sep='\t',index=False)
if __name__=='__main__':main()
