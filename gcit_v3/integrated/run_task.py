import argparse,subprocess,sys,json
from pathlib import Path
import pandas as pd
from prepare import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--task-id',required=True,type=int);p.add_argument('--device',default='cuda');a=p.parse_args();root=Path(a.root);t=pd.read_csv(root/'tasks.tsv',sep='\t');r=t.iloc[a.task_id]; assert r.task_id==a.task_id and a.task_id>=0
 d=Path(r.out); files=[r.obs,r.manifest,r.config,str(root/'selection.tsv'),str(root/'tasks.tsv')]; manifest=json.loads(Path(r.manifest).read_text());files+=sorted({str(Path(x['path'])/n) for x in manifest['datasets'] for n in ('nodes.tsv','dataset.npz','meta.json')});files+=sorted(str(x) for x in Path(r.rewired).rglob('*') if x.is_file()); files+=sorted(str(x) for x in (Path(__file__).resolve().parents[1]/'src').rglob('*.py')); files += [str(Path(__file__).resolve()), str(Path(__file__).resolve().parents[1]/'tools/refit_two_sources.py'), str(Path(__file__).resolve().parents[1]/'tools/common.py')]; fingerprint={str(x):sha(x) for x in files}
 if (d/'COMPLETE.json').is_file():
  old=json.loads((d/'COMPLETE.json').read_text()); assert old['inputs']==fingerprint and old['prediction_sha256']==sha(d/'predictions.tsv.gz') and old['checkpoint_sha256']==sha(d/'final.pt'),'incompatible previous result';print('verified existing',d);return
 cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/'tools/refit_two_sources.py'),'--observed-gene-table',r.obs,'--processed-manifest',r.manifest,'--selection',str(root/'selection.tsv'),'--target-line',r.target,'--variant',r.variant,'--seed',str(r.seed),'--config',r.config,'--rewired-root',r.rewired,'--device',a.device,'--baseline-mode',r['mode'],'--out',r.out]
 subprocess.run(cmd,check=True);(d/'COMPLETE.json').write_text(json.dumps(dict(inputs=fingerprint,prediction_sha256=sha(d/'predictions.tsv.gz'),checkpoint_sha256=sha(d/'final.pt')),indent=2))
if __name__=='__main__':main()
