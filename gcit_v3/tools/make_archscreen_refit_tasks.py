#!/usr/bin/env python
from __future__ import annotations
import argparse,itertools
from pathlib import Path
import pandas as pd
from kras_gcit.config import FINAL_SEEDS
from kras_gcit.archscreen import validate_final_selection

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--selection',required=True); ap.add_argument('--root',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
    s=pd.read_csv(a.selection,sep='\t'); validate_final_selection(s); rows=[]; i=0
    for r in s.itertuples(index=False):
        for seed in FINAL_SEEDS:
            out=Path(a.root)/str(r.target_line)/str(r.architecture)/str(r.variant)/f'seed_{seed:02d}'
            rows.append({'task_id':i,'target_line':str(r.target_line),'variant':str(r.variant),'architecture':str(r.architecture),
                'hidden_dim':int(r.hidden_dim),'gene_embed_dim':int(r.gene_embed_dim),'config_path':str(r.config_path),'seed':int(seed),'out':str(out)}); i+=1
    d=pd.DataFrame(rows); d.to_csv(a.out,sep='\t',index=False); print(d.to_string(index=False)); print(f'TASK_COUNT={len(d)}')
if __name__=='__main__': main()
