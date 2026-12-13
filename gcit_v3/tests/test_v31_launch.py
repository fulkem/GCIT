from pathlib import Path
import subprocess, os, sys
import pandas as pd
import pytest
from test_source_trajectory import make_obs
from horizon_diagnostics import diagnostics

ROOT=Path(__file__).resolve().parents[1]

def test_archscreen_wrapper_forwards_mode(tmp_path):
    (tmp_path/'tools').mkdir()
    (tmp_path/'tools/refit_two_sources.py').write_text('import sys,json\nprint(json.dumps(sys.argv[1:]))\n')
    tasks=tmp_path/'tasks.tsv'
    pd.DataFrame([dict(target_line='LS174T',variant='real',seed=0,config_path='cfg.json',out='out')]).to_csv(tasks,sep='\t',index=False)
    env=dict(os.environ,GCIT_ROOT=str(tmp_path),TASK_TSV=str(tasks),TASK_ID='0',OBS='obs',MANIFEST='manifest',SELECTION='sel',BASELINE_MODE='source_trajectory',PYTHON_BIN=sys.executable)
    import json
    args=json.loads(subprocess.check_output(['bash',str(ROOT/'scripts/run_archscreen_refit_task.sh')],env=env,text=True))
    assert args[args.index('--baseline-mode')+1]=='source_trajectory'
    assert args[args.index('--config')+1]=='cfg.json'

def test_diagnostics_rejects_incomplete_gene_universe():
    o=make_obs(10)
    d=pd.DataFrame([dict(gene=g,target_time_h=h,abs_score_pred=1.0,seed=0) for h in (24,48,72) for g in o.genes[:-1]])
    with pytest.raises(ValueError,match='gene universe'): diagnostics(o,d,'SW480')

def test_diagnostics_rejects_duplicate_rows():
    o=make_obs(10)
    d=pd.DataFrame([dict(gene=g,target_time_h=h,abs_score_pred=1.0,seed=0) for h in (24,48,72) for g in o.genes])
    with pytest.raises(ValueError,match='duplicate'): diagnostics(o,pd.concat([d,d]),'SW480')

def test_refit_tasks_flat_layout(tmp_path):
    cfg=tmp_path/'config.json';cfg.write_text('{}')
    selection=tmp_path/'sel.tsv'
    pd.DataFrame([dict(target_line='LS174T',variant=v,architecture='a',config_path=str(cfg),epoch=50,innovation_weight=1,rank_weight=0) for v in ('real','rewired','nograph')]).to_csv(selection,sep='\t',index=False)
    dest=tmp_path/'tasks.tsv'
    subprocess.check_call([sys.executable,str(ROOT/'tools/make_v3_refit_tasks.py'),'--selection',str(selection),'--target','LS174T','--root',str(tmp_path/'runs'),'--out',str(dest)])
    d=pd.read_csv(dest,sep='\t'); assert len(d)==36
    assert d.out.nunique()==36
    assert d.iloc[0].out.endswith('/LS174T/real/seed_00')
