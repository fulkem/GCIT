from __future__ import annotations
import numpy as np
import networkx as nx
from .utils import edge_hash

SWAP_MULTIPLIER=10.0
SURVIVAL_SLACK=0.01
MAX_ATTEMPTS=5
SELECTION_REWIRE_SEED=12345

def inter_offset(interactome:str)->int:
    return sum((i+1)*ord(c) for i,c in enumerate(str(interactome)))

def rewire_seed(model_seed:int,interactome:str,phase:str='final')->int:
    base=int(model_seed)*100003+inter_offset(interactome)
    return base+(10000019 if phase=='selection' else 0)

def degree_sequence_overlap_floor(edge_index,n_nodes):
    e=np.asarray(edge_index,dtype=np.int64)
    if e.size==0:return 0.0
    deg=np.zeros(int(n_nodes),dtype=np.float64)
    np.add.at(deg,e[0],1.0); np.add.at(deg,e[1],1.0)
    total=float(deg.sum())
    if total<=0:return 0.0
    return float(np.mean(np.clip((deg[e[0]]*deg[e[1]])/total,0.0,1.0)))

def rewire_degree_preserving(edge_index,n_nodes,seed,swap_multiplier=SWAP_MULTIPLIER,survival_slack=SURVIVAL_SLACK,max_attempts=MAX_ATTEMPTS):
    e=np.asarray(edge_index,dtype=np.int64)
    G=nx.Graph(); G.add_nodes_from(range(int(n_nodes))); G.add_edges_from(e.T.tolist())
    original={tuple(sorted(x)) for x in G.edges()}; E=len(original)
    if E<2: raise RuntimeError('cannot rewire fewer than 2 edges')
    d0=np.array([G.degree(i) for i in range(int(n_nodes))],dtype=np.int64)
    nswap=max(1,int(round(E*float(swap_multiplier))))
    floor=degree_sequence_overlap_floor(e,n_nodes); gate=min(1.0,floor+float(survival_slack)); best=None
    for attempt in range(int(max_attempts)):
        H=G.copy(); attempt_seed=int(seed)+attempt*1000003
        nx.double_edge_swap(H,nswap=nswap,max_tries=max(1000,nswap*50),seed=attempt_seed)
        pairs=sorted(tuple(sorted(x)) for x in H.edges())
        d1=np.array([H.degree(i) for i in range(int(n_nodes))],dtype=np.int64)
        if not np.array_equal(d0,d1): raise RuntimeError('degree sequence changed')
        survival=len(original & set(pairs))/E
        out=np.asarray(pairs,np.int64).T
        meta={'seed':int(seed),'attempt_seed':attempt_seed,'attempt':attempt,'swap_multiplier':float(swap_multiplier),
              'requested_successful_swaps':int(nswap),'n_edges':int(E),'survival_fraction':float(survival),
              'degree_overlap_floor':float(floor),'survival_slack':float(survival_slack),'survival_gate_threshold':float(gate),
              'degree_preserved':True,'n_components_before':int(nx.number_connected_components(G)),
              'n_components_after':int(nx.number_connected_components(H)),'edge_hash':edge_hash(out)}
        if best is None or survival<best[1]['survival_fraction']: best=(out,meta)
        if survival<=gate:
            meta['survival_gate_passed']=True
            return out,meta
    raise RuntimeError(f'rewire survival {best[1]["survival_fraction"]:.4%} above gate {gate:.4%}')
