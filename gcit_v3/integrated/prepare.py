"""Fresh fold construction from mapped *unfiltered* RSEM counts and static edges.
No endpoint experiment enters this program. No across-sample normalization.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from kras_gcit.config import CELL_LINES, TIMES, INTERACTOMES

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def read_counts(path):
    x=pd.read_csv(path,sep='\t',dtype={'gene':str})
    if 'gene' not in x or x.gene.isna().any() or x.gene.duplicated().any() or (x.gene.str.strip()!=x.gene).any(): raise ValueError('need unique nonmissing mapped gene symbols')
    x=x.set_index('gene').sort_index().apply(pd.to_numeric,errors='raise')
    if not np.isfinite(x).all().all() or (x<0).any().any() or (x.sum()==0).any(): raise ValueError('invalid counts')
    return x

def sample_map(path, counts):
    m=pd.read_csv(path,sep='\t',dtype={'sample':str,'gsm':str}); required={'sample','gsm','cell_line','time_h','condition','accession'}
    if not required<=set(m) or m[list(required)].isna().any().any() or m['sample'].duplicated().any() or m.gsm.duplicated().any() or set(m['sample'])!=set(counts.columns): raise ValueError('sample manifest must map all and only count columns to unique GEO GSM IDs')
    if not m.gsm.str.fullmatch(r'GSM\d+').all(): raise ValueError('invalid GSM')
    if m.duplicated(['cell_line','time_h','condition']).any() or set(zip(m.cell_line,m.time_h,m.condition))!={(l,t,c) for l in CELL_LINES for t in TIMES for c in ('siControl','siKRAS')}: raise ValueError('need exactly one sample per context/time/condition')
    acc={'HCT116':'GSE249954','LS174T':'GSE250117','SW480':'GSE250118'}
    if not (m.cell_line.map(acc)==m.accession).all(): raise ValueError('wrong longitudinal accession')
    return m

def prepare_fold(counts,m,target):
    cpm=counts.div(counts.sum(axis=0),axis=1)*1e6
    allowed=m.loc[(m.cell_line!=target)|(m.time_h==12),'sample'].tolist()
    keep=((cpm[allowed]>=1).sum(axis=1)>=3)&(counts[allowed].sum(axis=1)>=10)
    c=cpm.loc[keep]; out=[]
    if len(c)<3: raise ValueError('too few retained genes')
    for line in CELL_LINES:
        for h in TIMES:
            p=m[(m.cell_line==line)&(m.time_h==h)].set_index('condition')['sample']
            a,b=c[p['siKRAS']],c[p['siControl']]; d=np.log2(a+1)-np.log2(b+1); med=np.median(d); scale=max(1e-6,1.4826*np.median(np.abs(d-med))); z=np.clip((d-med)/scale,-8,8)
            out.append(pd.DataFrame(dict(cell_line=line,time_h=h,gene=c.index,robust_z=z,abs_z=np.abs(z),mean_pair_cpm=(a+b)/2,log2_cpm_difference=d)))
    return pd.concat(out,ignore_index=True),allowed

def build_graphs(edges_dir, genes, dest):
    gi={g:i for i,g in enumerate(genes)}; rows=[]
    for inter in INTERACTOMES:
        f=Path(edges_dir)/f'{inter}.tsv'; e=pd.read_csv(f,sep='\t',dtype=str)
        if not {'gene_a','gene_b'}<=set(e): raise ValueError(f'{f}: expected gene_a,gene_b')
        pairs=set()
        for a,b in zip(e.gene_a,e.gene_b):
            if a in gi and b in gi and a!=b: pairs.add(tuple(sorted((gi[a],gi[b]))))
        if not pairs: raise ValueError(f'{inter}: no edges after mapping')
        p=(dest/'graphs'/inter).resolve(); p.mkdir(parents=True)
        pd.DataFrame({'node_name':genes}).to_csv(p/'nodes.tsv',sep='\t',index=False)
        np.savez_compressed(p/'dataset.npz',static_edges=np.array(sorted(pairs),dtype=np.int64).T)
        (p/'meta.json').write_text(json.dumps({'num_nodes':len(genes),'num_edges':len(pairs),'source_sha256':sha(f),'static_only':True}))
        rows.extend(dict(cell_line=l,interactome=inter,path=str(p)) for l in CELL_LINES)
    return {'datasets':rows}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--counts',required=True);p.add_argument('--samples',required=True);p.add_argument('--edges-dir',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    x=read_counts(a.counts);m=sample_map(a.samples,x); root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
    for t in CELL_LINES:
        d=root/t;d.mkdir(); obs,allowed=prepare_fold(x,m,t); genes=sorted(obs.gene.unique()); obs.to_csv(d/'observed.tsv.gz',sep='\t',index=False); man=build_graphs(a.edges_dir,genes,d);(d/'manifest.json').write_text(json.dumps(man,indent=2));(d/'prep.json').write_text(json.dumps({'target':t,'n_genes':len(genes),'filter_samples':allowed,'counts_sha256':sha(a.counts),'samples_sha256':sha(a.samples),'observed_sha256':sha(d/'observed.tsv.gz')},indent=2));print(t,len(genes))
if __name__=='__main__':main()
