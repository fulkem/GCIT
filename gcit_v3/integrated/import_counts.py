"""Explicit sample-column import. Mapping file: source_id, gene (GENCODE v43).
Samples TSV: sample,gsm,cell_line,time_h,condition,accession,file,gene_column,count_column.
Use exact column headers as inspected in downloaded files. No automatic guessing.
"""
import argparse
from pathlib import Path
import pandas as pd,numpy as np

def read(p):
 p=Path(p);return pd.read_excel(p,dtype=str) if p.suffix=='.xlsx' else pd.read_csv(p,sep='\t' if '.tsv' in p.name or '.txt' in p.name else ',',dtype=str)

def main():
 p=argparse.ArgumentParser();p.add_argument('--samples',required=True);p.add_argument('--mapping',required=True,help='TSV source_id,gene; explicit verified identifiers, no version stripping');p.add_argument('--out',required=True);a=p.parse_args();m=pd.read_csv(a.samples,sep='\t',dtype=str);mp=pd.read_csv(a.mapping,sep='\t',dtype=str);assert not mp.source_id.duplicated().any() and not mp[['source_id','gene']].isna().any().any(); mapper=mp.set_index('source_id').gene; cols=[];reports=[];cache={}
 assert not m['sample'].duplicated().any() and not m.gsm.duplicated().any()
 for r in m.itertuples():
  path=str(Path(r.file).resolve())
  if path not in cache:cache[path]=read(path)
  d=cache[path]; ids=d[r.gene_column]; assert not ids.isna().any() and not ids.duplicated().any(),path
  x=pd.to_numeric(d[r.count_column],errors='raise');assert np.isfinite(x).all() and (x>=0).all();g=ids.map(mapper);mapped=x[g.notna()].sum();assert x.sum()>0 and mapped/x.sum()>=.90,f'low mapping coverage {r.sample}'
  z=pd.DataFrame({'gene':g,'count':x}).dropna().groupby('gene')['count'].sum().rename(r.sample);cols.append(z);reports.append({'sample':r.sample,'mapped_count_fraction':mapped/x.sum(),'mapped_genes':len(z)})
 # Missing entries are not silently replaced with zero. All samples must have same mapped gene support.
 if any(set(z.index)!=set(cols[0].index) for z in cols):raise ValueError('sample gene supports differ; verify missing-vs-zero semantics before constructing common count matrix')
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);pd.concat(cols,axis=1).sort_index().to_csv(out,sep='\t',index_label='gene');pd.DataFrame(reports).to_csv(str(out)+'.mapping_qc.tsv',sep='\t',index=False)
if __name__=='__main__':main()
