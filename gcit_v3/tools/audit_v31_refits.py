#!/usr/bin/env python
"""Validate the complete flat 72-refit matrix before target evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from kras_gcit.config import CONFIRMATORY_TARGETS,FINAL_SEEDS
from kras_gcit.data import load_observed
from common import sources_for_target

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--obs-ls174t',required=True);p.add_argument('--obs-sw480',required=True);p.add_argument('--baseline-mode',default='source_trajectory',choices=['source_trajectory','piecewise']);a=p.parse_args()
    for target,path in zip(CONFIRMATORY_TARGETS,[a.obs_ls174t,a.obs_sw480]):
        obs=load_observed(path); genes=set(obs.genes)
        for variant in ('real','rewired','nograph'):
            for seed in FINAL_SEEDS:
                d=Path(a.root)/target/variant/f'seed_{seed:02d}'
                m=json.loads((d/'prediction_meta.json').read_text())
                assert m.get('baseline_mode','piecewise')==a.baseline_mode, str(d)
                assert (m['target_line'],m['variant'],int(m['seed']))==(target,variant,seed),str(d)
                assert set(m['source_lines'])==set(sources_for_target(target)),str(d)
                assert (d/'final.pt').stat().st_size>0,str(d)
                f=pd.read_csv(d/'predictions.tsv.gz',sep='\t')
                assert set(f.cell_line)=={target} and set(f.variant)=={variant} and set(f.seed)=={seed},str(d)
                assert set(f.target_time_h)=={24,48,72} and not f.duplicated(['gene','target_time_h']).any(),str(d)
                assert all(set(g.gene)==genes for _,g in f.groupby('target_time_h')),str(d)
                assert np.isfinite(f[['z_pred','abs_z_pred','abs_score_pred','innovation_pred']]).all().all(),str(d)
        print(f'PASS {target}: 36 refits, {len(genes)} genes, mode={a.baseline_mode}')
    print('PASS: all 72 refits complete and consistent')
if __name__=='__main__': main()
