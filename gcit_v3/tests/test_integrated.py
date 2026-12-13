import sys, subprocess, os
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'integrated'))
from prepare import prepare_fold,sample_map,build_graphs
from endpoint_eval import topk,jaccard
from kras_gcit.config import CELL_LINES,TIMES,INTERACTOMES
from kras_gcit.data import load_observed,load_manifest
from common import real_multigraph

def fixture():
 rng=np.random.default_rng(42); m=pd.DataFrame([dict(sample=f'{l}_{t}_{c}',gsm=f'GSM{i+100}',cell_line=l,time_h=t,condition=c,accession=dict(HCT116='GSE249954',LS174T='GSE250117',SW480='GSE250118')[l]) for i,(l,t,c) in enumerate((l,t,c) for l in CELL_LINES for t in TIMES for c in ('siControl','siKRAS'))]); x=pd.DataFrame(rng.integers(20,500,(32,24)),index=[f'g{i:02d}' for i in range(32)],columns=m['sample']);return x,m
@pytest.mark.parametrize('target',CELL_LINES)
def test_future_invariance_raw(target):
 x,m=fixture();a,allowed=prepare_fold(x,m,target); b=x.copy(); future=m[(m.cell_line==target)&(m.time_h>12)]['sample']; b[future]=b[future]*100+2000; c,allowed2=prepare_fold(b,m,target);assert allowed==allowed2;mask=(a.cell_line!=target)|(a.time_h==12);pd.testing.assert_frame_equal(a[mask],c[mask]);assert set(a.gene)==set(c.gene)

def test_metadata_rejects_wrong_accession(tmp_path):
 x,m=fixture();m.loc[0,'accession']='GSE254832';p=tmp_path/'samples.tsv';m.to_csv(p,sep='\t',index=False)
 with pytest.raises(ValueError):sample_map(p,x)

def test_matched_task_and_training(tmp_path):
 x,m=fixture(); prep=tmp_path/'prep';prep.mkdir(); edges=tmp_path/'edges';edges.mkdir()
 for inter in INTERACTOMES:pd.DataFrame(dict(gene_a=x.index[:-1],gene_b=x.index[1:])).to_csv(edges/f'{inter}.tsv',sep='\t',index=False)
 import json
 for t in CELL_LINES:
  d=prep/t;d.mkdir();obs,_=prepare_fold(x,m,t);obs.to_csv(d/'observed.tsv.gz',sep='\t',index=False);(d/'manifest.json').write_text(json.dumps(build_graphs(edges,sorted(obs.gene.unique()),d)));(d/'prep.json').write_text('{}')
 env=dict(os.environ,PYTHONPATH=f'{ROOT}/src:{ROOT}/tools:{ROOT}/integrated',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');out=tmp_path/'runs'
 subprocess.run([sys.executable,str(ROOT/'integrated/make_tasks.py'),'--prepared',str(prep),'--out',str(out)],env=env,check=True)
 tasks=pd.read_csv(out/'tasks.tsv',sep='\t');assert len(tasks)==216 and not tasks.out.duplicated().any();sel=pd.read_csv(out/'selection.tsv',sep='\t');sel['epoch']=1;sel.to_csv(out/'selection.tsv',sep='\t',index=False) # smoke-test only
 row=tasks[(tasks.target=='HCT116')&(tasks.variant=='real')&(tasks['mode']=='source_trajectory')].iloc[0];cmd=[sys.executable,str(ROOT/'integrated/run_task.py'),'--root',str(out),'--task-id',str(row.task_id),'--device','cpu'];subprocess.run(cmd,env=env,check=True);subprocess.run(cmd,env=env,check=True);p=pd.read_csv(Path(row.out)/'predictions.tsv.gz',sep='\t');assert set(p.cell_line)=={'HCT116'} and set(p.target_time_h)=={24,48,72} and len(p)==96

def test_endpoint_topk_ties():
 a=topk([1,1,1],['C','A','B'],1);assert a.tolist()==[False,True,False] and jaccard(a,a)==1
