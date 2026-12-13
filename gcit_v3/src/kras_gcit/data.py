from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .config import TIMES, SOURCE_PAIRS, INTERACTOMES

REQUIRED_OBS={"cell_line","time_h","gene","robust_z","abs_z","mean_pair_cpm"}

@dataclass
class ObservedMatrix:
    genes:list[str]
    by_line:dict[str,dict[int,pd.DataFrame]]
    def frame(self,line:str,time_h:int)->pd.DataFrame:
        return self.by_line[str(line)][int(time_h)]

def load_observed(path:str|Path)->ObservedMatrix:
    d=pd.read_csv(path,sep='\t')
    miss=REQUIRED_OBS-set(d.columns)
    if miss: raise ValueError(f"observed table missing columns: {sorted(miss)}")
    d=d.copy(); d['time_h']=d['time_h'].astype(int); d['gene']=d['gene'].astype(str)
    if d.duplicated(['cell_line','time_h','gene']).any(): raise ValueError('duplicate cell_line/time_h/gene rows')
    lines=sorted(d.cell_line.astype(str).unique()); genes0=None; by={}
    for line in lines:
        by[line]={}
        for t in TIMES:
            x=d[(d.cell_line.astype(str)==line)&(d.time_h==t)].copy().set_index('gene',drop=False).sort_index()
            if x.empty: raise ValueError(f'missing {line} {t}h')
            genes=list(x.index)
            if genes0 is None: genes0=genes
            elif genes!=genes0: raise ValueError(f'gene universe/order differs for {line} {t}h')
            if not np.isfinite(x['robust_z']).all() or not np.isfinite(x['mean_pair_cpm']).all():
                raise ValueError(f'nonfinite observed values {line} {t}h')
            by[line][t]=x
    return ObservedMatrix(genes=genes0 or [],by_line=by)

def load_manifest(path:str|Path)->list[dict]:
    x=json.loads(Path(path).read_text()); rows=x.get('datasets',x if isinstance(x,list) else [])
    if not isinstance(rows,list): raise ValueError('manifest has no datasets list')
    return [dict(r) for r in rows]

def domain_record(rows,line,interactome)->dict:
    z=[r for r in rows if str(r.get('cell_line'))==str(line) and str(r.get('interactome'))==str(interactome)]
    if len(z)!=1: raise ValueError(f'expected one manifest row for {line}/{interactome}, got {len(z)}')
    return z[0]

def load_prepared_scaffold(path:str|Path):
    p=Path(path)
    nodes_path=p/'nodes.tsv'; npz_path=p/'dataset.npz'; meta_path=p/'meta.json'
    for q in (nodes_path,npz_path,meta_path):
        if not q.is_file(): raise FileNotFoundError(q)
    nodes=pd.read_csv(nodes_path,sep='\t')
    if 'node_name' not in nodes.columns: raise ValueError(f'{nodes_path} missing node_name column')
    names=nodes['node_name'].astype(str).tolist()
    z=np.load(npz_path,allow_pickle=False)
    if 'static_edges' not in z.files: raise ValueError(f'{npz_path} missing static_edges')
    static_edges=np.asarray(z['static_edges'],dtype=np.int64)
    if static_edges.ndim!=2 or static_edges.shape[0]!=2: raise ValueError('static_edges must have shape [2,E]')
    if static_edges.size and (static_edges.min()<0 or static_edges.max()>=len(names)):
        raise ValueError('static_edges index outside nodes.tsv range')
    meta=json.loads(meta_path.read_text())
    if 'num_nodes' in meta and int(meta['num_nodes'])!=len(names):
        raise ValueError('meta num_nodes does not match nodes.tsv')
    return names,static_edges,meta

def load_graph_full_universe(manifest_rows,line,interactome,genes):
    r=domain_record(manifest_rows,line,interactome)
    names,static_edges,meta=load_prepared_scaffold(r['path'])
    gi={g:i for i,g in enumerate(genes)}; pairs=[]; missing=0
    for u,v in static_edges.T:
        a,b=names[int(u)],names[int(v)]
        if a not in gi or b not in gi:
            missing+=1; continue
        ia,ib=gi[a],gi[b]
        if ia!=ib: pairs.append((min(ia,ib),max(ia,ib)))
    pairs=sorted(set(pairs)); e=np.asarray(pairs,np.int64).T if pairs else np.empty((2,0),np.int64)
    return e,{'dataset_path':str(r['path']),'n_dataset_nodes':len(names),'n_edges':int(e.shape[1]),'edges_missing_full_universe':int(missing),'dataset_metadata':meta}

def degree_from_edges(n,edge_index):
    d=np.zeros(n,dtype=np.float32)
    if edge_index.size:
        np.add.at(d,edge_index[0],1); np.add.at(d,edge_index[1],1)
    return d

def undirected_message_edges(edge_index):
    e=np.asarray(edge_index,dtype=np.int64)
    if e.size==0:return e.reshape(2,0)
    return np.concatenate([e,e[::-1]],axis=1)

def multigraph_real(manifest_rows,line,genes):
    graphs=[]; degrees=[]; meta={}
    for inter in INTERACTOMES:
        e,m=load_graph_full_universe(manifest_rows,line,inter,genes)
        graphs.append(e); degrees.append(degree_from_edges(len(genes),e)); meta[inter]=m
    return graphs,np.stack(degrees,axis=1),meta

def make_node_features(obs,line,time_h,degree_matrix):
    x=obs.frame(line,time_h); z=x['robust_z'].to_numpy(np.float32); az=np.abs(z)
    cpm=np.maximum(x['mean_pair_cpm'].to_numpy(np.float32),0)
    deg=np.asarray(degree_matrix,np.float32)
    # Three state features + one normalized degree feature per interactome.
    feats=[np.clip(z,-8,8)/8.0,np.clip(az,0,8)/8.0,np.log1p(cpm)/np.log1p(1e5)]
    for j in range(deg.shape[1]):
        denom=max(np.log1p(float(deg[:,j].max()) if len(deg) else 0.0),1.0)
        feats.append(np.log1p(deg[:,j])/denom)
    return np.column_stack(feats).astype(np.float32)

def temporal_examples(obs,line,degree_matrix,pairs=SOURCE_PAIRS):
    out=[]
    for t0,t1 in pairs:
        o=obs.frame(line,t0); f=obs.frame(line,t1)
        out.append({'line':line,'origin_h':int(t0),'future_h':int(t1),'delta_h':int(t1-t0),
                    'x':make_node_features(obs,line,t0,degree_matrix),
                    'z_origin':o['robust_z'].to_numpy(np.float32),
                    'abs_origin':o['abs_z'].to_numpy(np.float32),
                    'z_future':f['robust_z'].to_numpy(np.float32),
                    'abs_future':f['abs_z'].to_numpy(np.float32)})
    return out

def frozen_q_threshold(abs_values,q):
    vals=np.sort(np.asarray(abs_values,float))[::-1]; n=len(vals); k=int(np.rint(float(q)*n)); k=max(1,min(k,n-1))
    return float((vals[k-1]+vals[k])/2.0)

def q_thresholds_for_line(obs,line,qs=(0.10,0.20,0.25,0.30,0.50),reference_h=12):
    a=obs.frame(line,reference_h)['abs_z'].to_numpy(float)
    return {float(q):frozen_q_threshold(a,float(q)) for q in qs}
