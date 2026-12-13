#!/usr/bin/env python
"""Generate only the 36 frozen refits for one target (flat evaluator layout)."""
import argparse
from pathlib import Path
import pandas as pd
from kras_gcit.config import CONFIRMATORY_TARGETS, FINAL_SEEDS
from kras_gcit.archscreen import validate_final_selection

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selection',required=True)
    p.add_argument('--target',choices=CONFIRMATORY_TARGETS,required=True)
    p.add_argument('--root',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    s=pd.read_csv(a.selection,sep='\t')
    s=s[s.target_line==a.target]
    validate_final_selection(s,[a.target])
    rows=[]
    for r in s.itertuples(index=False):
        config=Path(r.config_path).resolve()
        if not config.is_file(): raise FileNotFoundError(config)
        for seed in FINAL_SEEDS:
            rows.append(dict(task_id=len(rows),target_line=a.target,variant=r.variant,seed=seed,config_path=str(config),out=str(Path(a.root).resolve()/a.target/r.variant/f'seed_{seed:02d}')))
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,sep='\t',index=False)
    print(f'{a.target}: {len(rows)} frozen refit tasks')
if __name__=='__main__': main()
