#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from kras_gcit.config import FrozenConfig
from kras_gcit.selection import EarlyStoppingRule
from kras_gcit.archscreen import (
    load_architecture_validation_records, reciprocal_architecture_curves,
    early_stop_architecture_candidates, control_final_selection,
)

def main():
    cfg=FrozenConfig(); ap=argparse.ArgumentParser()
    ap.add_argument('--tasks',required=True); ap.add_argument('--selected-architectures',required=True); ap.add_argument('--out-dir',required=True)
    ap.add_argument('--min-epoch',type=int,default=cfg.source_es_min_epoch); ap.add_argument('--patience-checks',type=int,default=cfg.source_es_patience_checks); ap.add_argument('--min-delta',type=float,default=cfg.source_es_min_delta)
    a=ap.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    _,records=load_architecture_validation_records(a.tasks); curves=reciprocal_architecture_curves(records)
    audit=early_stop_architecture_candidates(curves,EarlyStoppingRule(a.min_epoch,a.patience_checks,a.min_delta))
    selected_arch=pd.read_csv(a.selected_architectures,sep='\t')
    controls=control_final_selection(audit,selected_arch)
    curves.to_csv(out/'control_reciprocal_source_cv_curves.tsv',sep='\t',index=False)
    audit.to_csv(out/'control_candidate_early_stopping.tsv',sep='\t',index=False)
    controls.to_csv(out/'control_selection.tsv',sep='\t',index=False)
    print(controls.to_string(index=False))
if __name__=='__main__': main()
