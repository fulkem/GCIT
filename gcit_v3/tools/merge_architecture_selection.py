#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from kras_gcit.archscreen import validate_final_selection

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--real',required=True); ap.add_argument('--controls',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
    d=pd.concat([pd.read_csv(a.real,sep='\t'),pd.read_csv(a.controls,sep='\t')],ignore_index=True,sort=False)
    d=d.sort_values(['target_line','variant']).reset_index(drop=True)
    validate_final_selection(d)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True); d.to_csv(a.out,sep='\t',index=False); print(d.to_string(index=False))
if __name__=='__main__': main()
