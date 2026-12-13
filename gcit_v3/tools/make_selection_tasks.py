#!/usr/bin/env python
import argparse,itertools
from pathlib import Path
import pandas as pd
from kras_gcit.config import CELL_LINES,INNOVATION_WEIGHT_GRID,RANK_WEIGHT_GRID
from common import sources_for_target

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--root',required=True);ap.add_argument('--targets',nargs='+',choices=CELL_LINES,default=list(CELL_LINES));a=ap.parse_args();rows=[];i=0
    for target in a.targets:
        A,B=sources_for_target(target)
        for train,val in [(A,B),(B,A)]:
            for var,iw,rw in itertools.product(['real','rewired','nograph'],INNOVATION_WEIGHT_GRID,RANK_WEIGHT_GRID):
                out=Path(a.root)/target/var/f'train_{train}__val_{val}'/f'iw_{iw:g}__rw_{rw:g}'
                rows.append({'task_id':i,'target_line':target,'train_line':train,'val_line':val,'variant':var,'innovation_weight':iw,'rank_weight':rw,'out':str(out)});i+=1
    pd.DataFrame(rows).to_csv(a.out,sep='\t',index=False);print(len(rows))
if __name__=='__main__':main()
