#!/usr/bin/env python
import argparse, json
from pathlib import Path
import numpy as np
from kras_gcit.config import INTERACTOMES, FINAL_SEEDS
from kras_gcit.data import load_observed, load_manifest, load_graph_full_universe, degree_from_edges
from kras_gcit.rewire import SELECTION_REWIRE_SEED, SWAP_MULTIPLIER, SURVIVAL_SLACK, MAX_ATTEMPTS, rewire_seed, rewire_degree_preserving, degree_sequence_overlap_floor
from kras_gcit.utils import edge_hash, atomic_json

def validate_existing(path,real,n):
    meta=json.loads(path.with_suffix('.json').read_text()); z=np.load(path,allow_pickle=False); rew=z['edge_index'].astype(np.int64)
    floor=degree_sequence_overlap_floor(real,n); gate=min(1.0,floor+SURVIVAL_SLACK)
    assert meta['parent_edge_hash']==edge_hash(real)
    assert float(meta['swap_multiplier'])>=SWAP_MULTIPLIER
    assert abs(float(meta['degree_overlap_floor'])-floor)<=1e-12
    assert abs(float(meta['survival_slack'])-SURVIVAL_SLACK)<=1e-12
    assert abs(float(meta['survival_gate_threshold'])-gate)<=1e-12
    assert float(meta['survival_fraction'])<=gate+1e-15
    assert bool(meta['degree_preserved'])
    assert np.array_equal(degree_from_edges(n,real),degree_from_edges(n,rew))

def build_one(real,n,inter,model_seed,phase,out):
    rew,meta=rewire_degree_preserving(real,n,rewire_seed(model_seed,inter,phase),SWAP_MULTIPLIER,SURVIVAL_SLACK,MAX_ATTEMPTS)
    meta.update({'interactome':inter,'model_seed':int(model_seed),'phase':phase,'parent_edge_hash':edge_hash(real),'rewired_edge_hash':edge_hash(rew)})
    out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(out,edge_index=rew); atomic_json(out.with_suffix('.json'),meta)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--observed-gene-table',required=True); ap.add_argument('--processed-manifest',required=True); ap.add_argument('--out-root',required=True); ap.add_argument('--selection-seed',type=int,default=SELECTION_REWIRE_SEED)
    a=ap.parse_args(); obs=load_observed(a.observed_gene_table); rows=load_manifest(a.processed_manifest); root=Path(a.out_root)
    for inter in INTERACTOMES:
        gs=[load_graph_full_universe(rows,line,inter,obs.genes)[0] for line in sorted(obs.by_line)]
        if any(g.shape!=gs[0].shape or not np.array_equal(g,gs[0]) for g in gs[1:]): raise SystemExit(f'real scaffold differs across cell lines: {inter}')
        real=gs[0]; wanted=[(a.selection_seed,'selection',root/inter/f'selection_seed_{a.selection_seed}.npz')]+[(s,'final',root/inter/f'seed_{s:02d}.npz') for s in FINAL_SEEDS]
        for seed,phase,p in wanted:
            validate_existing(p,real,len(obs.genes)) if p.exists() else build_one(real,len(obs.genes),inter,seed,phase,p)
        print(inter,'done')
if __name__=='__main__': main()
