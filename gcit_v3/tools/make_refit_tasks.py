#!/usr/bin/env python
import argparse,itertools
from pathlib import Path
import pandas as pd
from kras_gcit.config import CELL_LINES,FINAL_SEEDS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--targets',nargs='+',choices=CELL_LINES,default=list(CELL_LINES));a=ap.parse_args();rows=[];i=0
    for target,var,seed in itertools.product(a.targets,['real','rewired','nograph'],FINAL_SEEDS):
        out=Path(a.root)/target/var/f'seed_{seed:02d}';rows.append({'task_id':i,'target_line':target,'variant':var,'seed':seed,'out':str(out)});i+=1
    pd.DataFrame(rows).to_csv(a.out,sep='\t',index=False);print(len(rows))
if __name__=='__main__':main()
