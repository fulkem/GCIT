#!/usr/bin/env python
from __future__ import annotations
import argparse,itertools
from pathlib import Path
import pandas as pd
from common import sources_for_target
from kras_gcit.config import INNOVATION_WEIGHT_GRID,RANK_WEIGHT_GRID

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--selected-architectures',required=True); ap.add_argument('--root',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
    s=pd.read_csv(a.selected_architectures,sep='\t'); rows=[]; i=0
    req={'target_line','architecture','hidden_dim','gene_embed_dim','config_path'}
    if not req.issubset(s.columns): raise SystemExit(f'missing columns: {sorted(req-set(s.columns))}')
    for r in s.itertuples(index=False):
        A,B=sources_for_target(str(r.target_line))
        for train,val in ((A,B),(B,A)):
            for variant,iw,rw in itertools.product(('rewired','nograph'),INNOVATION_WEIGHT_GRID,RANK_WEIGHT_GRID):
                out=Path(a.root)/str(r.target_line)/str(r.architecture)/variant/f'train_{train}__val_{val}'/f'iw_{iw:g}__rw_{rw:g}'
                rows.append({'task_id':i,'target_line':str(r.target_line),'train_line':train,'val_line':val,'variant':variant,
                    'architecture':str(r.architecture),'hidden_dim':int(r.hidden_dim),'gene_embed_dim':int(r.gene_embed_dim),
                    'config_path':str(r.config_path),'innovation_weight':iw,'rank_weight':rw,'out':str(out)}); i+=1
    d=pd.DataFrame(rows); d.to_csv(a.out,sep='\t',index=False); print(d.to_string(index=False)); print(f'TASK_COUNT={len(d)}')
if __name__=='__main__': main()
