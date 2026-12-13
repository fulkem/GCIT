"""Deadline fallback: endpoint evaluation for the original TWO target-safe folds.
Use only the original selected-model predictions and matching v3.1 refits.
Does not count as the new fixed-recipe three-fold experiment.
"""
import argparse,json
from pathlib import Path
import pandas as pd,numpy as np
from kras_gcit.config import FINAL_SEEDS
from kras_gcit.data import load_observed,load_manifest
from common import real_multigraph
from prepare import sha
from endpoint_eval import evaluate_fold

def main():
 p=argparse.ArgumentParser();p.add_argument('--piecewise-root',required=True);p.add_argument('--trajectory-root',required=True);p.add_argument('--obs-ls',required=True);p.add_argument('--manifest-ls',required=True);p.add_argument('--obs-sw',required=True);p.add_argument('--manifest-sw',required=True);p.add_argument('--endpoints',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 roots={'piecewise':Path(a.piecewise_root),'source_trajectory':Path(a.trajectory_root)}; folds={'LS174T':(a.obs_ls,a.manifest_ls),'SW480':(a.obs_sw,a.manifest_sw)};report=json.loads((Path(__file__).resolve().parents[1]/'sprint/original_prep_report.json').read_text());frozen={}
 for target,(ob,man) in folds.items():
  assert sha(ob)==report[target]['observed_sha256'],'not the archived target-safe observed table';obs=load_observed(ob);rows=load_manifest(man);_,_,graphs=real_multigraph(rows,obs,target)
  frozen[str(Path(ob).resolve())]=sha(ob);frozen[str(Path(man).resolve())]=sha(man)
  for v in ('real','rewired','nograph'):
   for seed in FINAL_SEEDS:
    pm=[]
    for mode,root in roots.items():
     d=root/target/v/f'seed_{seed:02d}';m=json.loads((d/'prediction_meta.json').read_text());assert (m['target_line'],m['variant'],int(m['seed']),m.get('baseline_mode','piecewise'))==(target,v,seed,mode);assert set(m['source_lines'])==set(obs.by_line)-{target};assert all(m['graphs'][i]['real_hash']==graphs[i]['real_hash'] for i in graphs),'graph mismatch';pm.append(m)
     f=pd.read_csv(d/'predictions.tsv.gz',sep='\t');assert set(f.cell_line)=={target} and set(f.variant)=={v} and set(f.seed)=={seed} and set(f.target_time_h)=={24,48,72} and not f.duplicated(['gene','target_time_h']).any() and all(set(g.gene)==set(obs.genes) for _,g in f.groupby('target_time_h')) and np.isfinite(f.abs_score_pred).all();frozen[str((d/'predictions.tsv.gz').resolve())]=sha(d/'predictions.tsv.gz')
    for key in ('innovation_weight','rank_weight','epochs','hidden_dim','gene_embed_dim','frozen_config'):
     assert pm[0][key]==pm[1][key],f'unmatched historical recipe {target}/{v}/{seed}/{key}'
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'prediction_freeze.json').write_text(json.dumps(frozen,indent=2));m=[];e=[]
 for target,(ob,man) in folds.items():
  r,s=evaluate_fold('.', '.',target,Path(a.endpoints)/f'{target}.tsv',obs_path=ob,manifest_path=man,mode_roots=roots);m+=r;e+=s
 pd.DataFrame(m).to_csv(out/'endpoint_metrics.tsv',sep='\t',index=False);pd.DataFrame(e).to_csv(out/'endpoint_edges.tsv',sep='\t',index=False)
if __name__=='__main__':main()
