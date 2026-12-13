"""Matched fixed recipe for NEW three-fold retrospective experiment; no selection.
Original sprint and its selected recipes remain unchanged.
"""
import argparse
from pathlib import Path
import pandas as pd
from kras_gcit.config import CELL_LINES,FINAL_SEEDS

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.out).resolve(); prep=Path(a.prepared).resolve(); cfg=Path(__file__).resolve().parents[1]/'configs/architectures/hd64_ged32.json';root.mkdir(parents=True,exist_ok=False)
 sel=[];tasks=[]
 for t in CELL_LINES:
  for n in ('observed.tsv.gz','manifest.json','prep.json'):
   if not (prep/t/n).is_file():raise FileNotFoundError(prep/t/n)
  for v in ('real','rewired','nograph'):
   sel.append(dict(target_line=t,variant=v,architecture='hd64_ged32',hidden_dim=64,gene_embed_dim=32,config_path=str(cfg),innovation_weight=1.,rank_weight=0.,epoch=200,selection_mode='fixed_retrospective_recipe_no_selection'))
   for mode in ('piecewise','source_trajectory'):
    for s in FINAL_SEEDS:
     tasks.append(dict(task_id=len(tasks),target=t,variant=v,seed=s,mode=mode,obs=str(prep/t/'observed.tsv.gz'),manifest=str(prep/t/'manifest.json'),rewired=str(prep/t/'rewired'),config=str(cfg),out=str(root/mode/'runs'/t/v/f'seed_{s:02d}')))
 pd.DataFrame(sel).to_csv(root/'selection.tsv',sep='\t',index=False);pd.DataFrame(tasks).to_csv(root/'tasks.tsv',sep='\t',index=False);print(f'{len(tasks)} tasks; fixed matched recipe, NOT original selected models')
if __name__=='__main__':main()
