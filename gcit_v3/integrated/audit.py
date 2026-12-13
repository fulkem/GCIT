import argparse,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from kras_gcit.config import CELL_LINES,FINAL_SEEDS
from kras_gcit.data import load_observed
from prepare import sha

def audit(root):
 root=Path(root); tasks=pd.read_csv(root/'tasks.tsv',sep='\t'); expected=set(itertools.product(CELL_LINES,['real','rewired','nograph'],FINAL_SEEDS,['piecewise','source_trajectory']))
 assert len(tasks)==216 and set(zip(tasks.target,tasks.variant,tasks.seed,tasks['mode']))==expected
 obs={t:load_observed(tasks[tasks.target==t].obs.iloc[0]) for t in CELL_LINES}; hashes={}
 for r in tasks.to_dict('records'):
  d=Path(r['out']);m=json.loads((d/'prediction_meta.json').read_text()); c=json.loads((d/'COMPLETE.json').read_text()); t=r['target'];v=r['variant'];s=r['seed']; mode=r['mode']
  assert (m['target_line'],m['variant'],m['seed'],m['baseline_mode'])==(t,v,s,mode) and set(m['source_lines'])==set(CELL_LINES)-{t},str(d)
  assert c['prediction_sha256']==sha(d/'predictions.tsv.gz') and c['checkpoint_sha256']==sha(d/'final.pt'),str(d)
  for p,h in c['inputs'].items():
   if p not in hashes: hashes[p]=sha(p)
   assert hashes[p]==h, f'input changed: {p}'
  f=pd.read_csv(d/'predictions.tsv.gz',sep='\t');assert set(f.cell_line)=={t} and set(f.variant)=={v} and set(f.seed)=={s} and set(f.target_time_h)=={24,48,72} and not f.duplicated(['gene','target_time_h']).any() and all(set(g.gene)==set(obs[t].genes) for _,g in f.groupby('target_time_h')) and np.isfinite(f[['abs_score_pred','abs_z_pred','z_pred']]).all().all(),str(d)
 print('PASS: all 216 matched fits complete, input and prediction hashes verified')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();audit(a.root)
