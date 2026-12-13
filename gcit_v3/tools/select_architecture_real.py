#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
from kras_gcit.config import FrozenConfig
from kras_gcit.selection import EarlyStoppingRule
from kras_gcit.archscreen import (
    load_architecture_validation_records, reciprocal_architecture_curves,
    early_stop_architecture_candidates, best_loss_per_architecture_variant,
    choose_architecture_from_real, real_final_selection,
)

def main():
    cfg=FrozenConfig(); ap=argparse.ArgumentParser()
    ap.add_argument('--tasks',required=True); ap.add_argument('--out-dir',required=True)
    ap.add_argument('--min-epoch',type=int,default=cfg.source_es_min_epoch)
    ap.add_argument('--patience-checks',type=int,default=cfg.source_es_patience_checks)
    ap.add_argument('--min-delta',type=float,default=cfg.source_es_min_delta)
    a=ap.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    _,records=load_architecture_validation_records(a.tasks)
    curves=reciprocal_architecture_curves(records)
    rule=EarlyStoppingRule(a.min_epoch,a.patience_checks,a.min_delta)
    audit=early_stop_architecture_candidates(curves,rule)
    best=best_loss_per_architecture_variant(audit)
    ranks,selected=choose_architecture_from_real(best)
    real=real_final_selection(best,selected)
    curves.to_csv(out/'real_reciprocal_source_cv_curves.tsv',sep='\t',index=False)
    audit.to_csv(out/'real_candidate_early_stopping.tsv',sep='\t',index=False)
    best.to_csv(out/'real_best_loss_per_architecture.tsv',sep='\t',index=False)
    ranks.to_csv(out/'architecture_ranking.tsv',sep='\t',index=False)
    selected.to_csv(out/'selected_architectures.tsv',sep='\t',index=False)
    real.to_csv(out/'real_selection.tsv',sep='\t',index=False)
    print('=== SELECTED ARCHITECTURE PER TARGET (REAL source-only CV) ===')
    print(selected.to_string(index=False)); print(); print('=== RANKING ==='); print(ranks.to_string(index=False))
if __name__=='__main__': main()
