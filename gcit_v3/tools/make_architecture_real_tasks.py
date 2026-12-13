#!/usr/bin/env python
from __future__ import annotations
import argparse, itertools
from pathlib import Path
import pandas as pd
from common import sources_for_target
from kras_gcit.archscreen import read_architecture_table
from kras_gcit.config import CELL_LINES, INNOVATION_WEIGHT_GRID, RANK_WEIGHT_GRID

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--architecture-table', required=True)
    ap.add_argument('--gcit-root', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--targets', nargs='+', choices=CELL_LINES, default=list(CELL_LINES))
    a=ap.parse_args()
    arch=read_architecture_table(a.architecture_table, a.gcit_root)
    rows=[]; i=0
    for target in a.targets:
        A,B=sources_for_target(target)
        for ar in arch.itertuples(index=False):
            for train,val in ((A,B),(B,A)):
                for iw,rw in itertools.product(INNOVATION_WEIGHT_GRID,RANK_WEIGHT_GRID):
                    out=Path(a.root)/target/str(ar.architecture)/'real'/f'train_{train}__val_{val}'/f'iw_{iw:g}__rw_{rw:g}'
                    rows.append({
                        'task_id':i,'target_line':target,'train_line':train,'val_line':val,'variant':'real',
                        'architecture':str(ar.architecture),'hidden_dim':int(ar.hidden_dim),'gene_embed_dim':int(ar.gene_embed_dim),
                        'config_path':str(ar.config_path),'innovation_weight':iw,'rank_weight':rw,'out':str(out)
                    }); i+=1
    d=pd.DataFrame(rows); d.to_csv(a.out,sep='\t',index=False); print(d.to_string(index=False)); print(f'TASK_COUNT={len(d)}')
if __name__=='__main__': main()
