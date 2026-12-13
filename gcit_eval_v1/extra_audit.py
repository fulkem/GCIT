import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from audit import audit
from common import load_cfg
from check_fresh import verify_stamp
from kras_gcit.config import CELL_LINES, INTERACTOMES, FINAL_SEEDS
from kras_gcit.data import load_observed,load_manifest,load_graph_full_universe
from kras_gcit.utils import edge_hash
from kras_gcit.rewire import SELECTION_REWIRE_SEED
from common import rewired_path

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok,msg):
    if not ok:raise ValueError(msg)

def validate_history(history,epochs):
    require(history.epoch.tolist()==list(range(1,epochs+1)),'Invalid epoch history')
    require('train_loss' in history and np.isfinite(history.select_dtypes(include='number').to_numpy()).all(),'Nonfinite training history')
    require(np.isfinite(pd.to_numeric(history.train_loss,errors='raise')).all(),'Invalid loss')

def edge_keys(e,n):
    require(e.ndim==2 and e.shape[0]==2 and np.issubdtype(e.dtype,np.integer),'Invalid graph array')
    require(np.all((e>=0)&(e<n)) and np.all(e[0]!=e[1]),'Out-of-range node or self-loop')
    k=np.minimum(e[0],e[1]).astype(np.int64)*n+np.maximum(e[0],e[1]);require(len(np.unique(k))==len(k),'Duplicate edges');return k

def graph_audit(prep):
    results=[]
    for t in CELL_LINES:
        d=prep/t;obs=load_observed(d/'observed.tsv.gz');m=load_manifest(d/'manifest.json');n=len(obs.genes)
        for inter in INTERACTOMES:
            real,_=load_graph_full_universe(m,t,inter,obs.genes);k=edge_keys(real,n);degree=np.bincount(real.ravel(),minlength=n)
            for phase,s in [('selection',SELECTION_REWIRE_SEED)]+[('final',s) for s in FINAL_SEEDS]:
                p=rewired_path(d/'rewired',inter,s,phase);meta=json.loads(p.with_suffix('.json').read_text())
                with np.load(p,allow_pickle=False) as z:e=z['edge_index']
                r=edge_keys(e,n);survival=len(np.intersect1d(k,r,assume_unique=True))/len(k)
                require(len(k)==len(r) and np.array_equal(degree,np.bincount(e.ravel(),minlength=n)),f'Degree mismatch {p}')
                require(meta['parent_edge_hash']==edge_hash(real) and meta['rewired_edge_hash']==edge_hash(e),f'Edge hash mismatch {p}')
                require(abs(meta['survival_fraction']-survival)<1e-12 and survival<=meta['survival_gate_threshold']+1e-12,f'Survival mismatch {p}')
                results.append(dict(target=t,interactome=inter,phase=phase,seed=s,n_edges=len(k),survival=survival))
    require(len(results)==195,'Wrong graph count');return pd.DataFrame(results)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prepared',required=True);p.add_argument('--endpoints',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.root);prep=Path(a.prepared);ep=Path(a.endpoints);out=Path(a.out)
    require((root/'PREFLIGHT_PASS').is_file(),'Missing preflight');require(not (root/'NO_REWIRED_INPUT').exists(),'Unexpected rewired path')
    subprocess.run(['sha256sum','-c','PLAN.sha256'],cwd=root,check=True);verify_stamp(prep);audit(root)
    tasks=pd.read_csv(root/'tasks.tsv',sep='\t');sel=pd.read_csv(root/'selection.tsv',sep='\t'); require(tasks.out.is_unique,'Duplicate outputs')
    for r in tasks.to_dict('records'):
        d=Path(r['out']);m=json.loads((d/'prediction_meta.json').read_text());s=sel[(sel.target_line==r['target'])&(sel.variant==r['variant'])];require(len(s)==1,'Selection mismatch');s=s.iloc[0]
        require(int(s.epoch)==200 and m['epochs']==200,'Epoch config mismatch')
        for k in ('architecture','hidden_dim','gene_embed_dim','innovation_weight','rank_weight','selection_mode'):
            require(m[k]==s[k],f'{d}: {k} mismatch')
        require(m['frozen_config']==json.loads(json.dumps(load_cfg(r['config']).to_dict())),f'{d}: frozen configuration mismatch')
        validate_history(pd.read_csv(d/'train_history.tsv',sep='\t'),200)
    qpath=ep/'endpoint_mapping_qc.json';q=json.loads(qpath.read_text());require((ep/'ENDPOINT_MAPPING_PASS').read_text().strip()==sha(qpath),'Endpoint stamp mismatch')
    for f,h in q['inputs'].items():require(sha(f)==h,'Endpoint input changed: '+f)
    for f,h in q['output_hashes'].items():require(sha(ep/f)==h,'Endpoint output changed: '+f)
    g=graph_audit(prep);out.mkdir(parents=True,exist_ok=False);g.to_csv(out/'rewiring_audit.tsv',sep='\t',index=False);(out/'EXTRA_AUDIT_PASS').write_text('216 histories and 195 graph arrays checked; endpoint hashes verified\n');print('EXTRA_AUDIT_PASS')
if __name__=='__main__':main()
