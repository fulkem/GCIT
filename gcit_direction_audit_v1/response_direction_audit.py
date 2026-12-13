#!/usr/bin/env python3
"""Read-only descriptive audit of observed responses; never infers signs from GCIT predictions."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LINES=('HCT116','LS174T','SW480'); TIMES=(12,24,48,72)
LAYERS=('STRING','HIPPIE','BioGRID','OmniPath','IntAct'); QS=(.1,.2,.25,.3,.5)
def require(cond,msg):
    if not cond: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rho(a,b):
    return float(spearmanr(a,b).statistic) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
def agreement(a,b,mask):
    a,b=a[mask],b[mask]; nz=(a!=0)&(b!=0); n=int(nz.sum()); same=int((np.sign(a[nz])==np.sign(b[nz])).sum())
    return dict(n_selected=len(a),n_both_nonzero=n,n_same_sign=same,n_opposite_sign=n-same,sign_agreement=same/n if n else np.nan,spearman_signed=rho(a,b),spearman_absolute=rho(abs(a),abs(b)))
def threshold(a,q):
    a=np.sort(a)[::-1]; k=max(1,min(int(np.rint(q*len(a))),len(a)-1));return (a[k-1]+a[k])/2

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args(); root=a.project; data=root/'data'; out=a.out
    require(not out.exists(),f'output exists: {out}')
    hashes={}
    def record(path,expected=None):
        h=sha(path);hashes[str(path.relative_to(root))]=h
        if expected is not None:require(h==expected,f'hash mismatch: {path}')
    def read(path,expected=None):
        record(path,expected);return pd.read_csv(path,sep='\t')
    def js(path):
        record(path);return json.loads(path.read_text())
    counts_path=data/'imported/longitudinal_counts.tsv'; samples_path=root/'gcit_fresh_metadata/longitudinal_samples.tsv'
    counts=read(counts_path).set_index('gene').sort_index(); samples=read(samples_path)
    require(counts.index.is_unique and np.isfinite(counts).all().all() and (counts>=0).all().all() and (counts.sum()>0).all(),'invalid counts')
    require(samples['sample'].is_unique and set(samples['sample'])==set(counts.columns) and len(samples)==24 and set(zip(samples.cell_line,samples.time_h,samples.condition))=={(l,t,c) for l in LINES for t in TIMES for c in ('siControl','siKRAS')},'sample grid mismatch')
    cpm=counts.div(counts.sum(axis=0),axis=1)*1e6
    ann=read(data/'edges_fresh_v1/gene_annotation.tsv'); kras=ann.loc[ann.symbol.eq('KRAS') & ann.gene.isin(counts.index),'gene'].unique(); require(len(kras)==1,'KRAS mapping not unique'); kras=kras[0]
    epdir=data/'endpoints_eval_v1'; eqc=js(epdir/'endpoint_mapping_qc.json')
    ref=read(root/'results/fresh_evaluation_v2/endpoint/endpoint_metrics.tsv')
    state=[];changes=[];endpoints=[];kras_rows=[];qc=[]
    for line in LINES:
        fold=data/'prepared_threefold'/line; prep=js(fold/'prep.json');require(prep['target']==line,'target mismatch')
        require(hashes[str(counts_path.relative_to(root))]==prep['counts_sha256'] and hashes[str(samples_path.relative_to(root))]==prep['samples_sha256'],'frozen counts or sample hash mismatch')
        allowed=samples.loc[(samples.cell_line!=line)|(samples.time_h==12),'sample'].tolist();require(set(allowed)==set(prep['filter_samples']) and len(allowed)==18,'filter mismatch')
        keep=((cpm[allowed]>=1).sum(axis=1)>=3)&(counts[allowed].sum(axis=1)>=10); genes=counts.index[keep];require(len(genes)==prep['n_genes'],'gene count mismatch')
        obs=read(fold/'observed.tsv.gz',prep['observed_sha256']);require(not obs.duplicated(['cell_line','time_h','gene']).any() and len(obs)==len(genes)*12,'observed grid mismatch')
        union=np.zeros(len(genes),bool)
        for layer in LAYERS:
            d=fold/'graphs'/layer; ns=read(d/'nodes.tsv').node_name; require(ns.is_unique and set(ns)==set(genes),f'{line}/{layer} node universe mismatch'); path=d/'dataset.npz';record(path)
            with np.load(path,allow_pickle=False) as f:e=f['static_edges']
            require(e.ndim==2 and e.shape[0]==2 and np.issubdtype(e.dtype,np.integer) and e.size>0 and e.min()>=0 and e.max()<len(ns),'invalid edges');union[genes.get_indexer(ns.iloc[np.unique(e)])]=True
        raw={};z={};maxdiff=0.
        for l in LINES:
            for t in TIMES:
                s=samples.loc[(samples.cell_line==l)&(samples.time_h==t)].set_index('condition')['sample']; ctrl=cpm.loc[genes,s.siControl];kd=cpm.loc[genes,s.siKRAS]; d=np.log2(kd+1)-np.log2(ctrl+1);med=np.median(d); scale=max(1e-6,1.4826*np.median(abs(d-med))); zz=np.clip((d-med)/scale,-8,8)
                o=obs.loc[(obs.cell_line==l)&(obs.time_h==t)].set_index('gene').reindex(genes)
                for col,expect in [('log2_cpm_difference',d),('robust_z',zz),('abs_z',abs(zz)),('mean_pair_cpm',(kd+ctrl)/2)]:
                    got=o[col].to_numpy();require(np.allclose(got,expect,rtol=1e-9,atol=1e-10),f'{line}/{l}/{t} {col} differs from frozen preprocessing');maxdiff=max(maxdiff,float(np.max(abs(got-expect))))
                if l==line:
                    raw[t]=d.to_numpy();z[t]=zz
                    for label,m in [('fold_all',np.ones(len(genes),bool)),('network_union',union)]:
                        for typ,v in [('raw_log2_cpm_ratio',raw[t]),('centered_robust_z',z[t])]:
                            x=v[m];state.append(dict(target=line,time_h=t,universe=label,quantity=typ,n=len(x),positive=int((x>0).sum()),negative=int((x<0).sum()),zero=int((x==0).sum()),median=float(np.median(x)),n_abs_ge_1=int((abs(x)>=1).sum())))
                    # KRAS QC is observed expression only, not a model prediction.
                    cs=float(cpm.loc[kras,s.siControl]);ks=float(cpm.loc[kras,s.siKRAS]); kr=float(np.log2(ks+1)-np.log2(cs+1));kras_rows.append(dict(target=line,time_h=t,gene=kras,control_cpm=cs,siKRAS_cpm=ks,log2_cpm_ratio=kr,retained_in_fold=kras in genes))
        for t1,t2 in [(12,24),(24,48),(48,72),(12,48),(12,72)]:
            for label,m in [('network_union_all',union),('network_union_both_abs_raw_ge_1',union&(abs(raw[t1])>=1)&(abs(raw[t2])>=1))]:
                changes.append(dict(target=line,from_h=t1,to_h=t2,subset=label,**agreement(raw[t1],raw[t2],m)))
            for q in QS:
                tau=threshold(abs(z[12]),q);m=union&(abs(z[t1])>=tau)&(abs(z[t2])>=tau)
                changes.append(dict(target=line,from_h=t1,to_h=t2,subset=f'both_active_origin_q_{q:g}',**agreement(raw[t1],raw[t2],m)))
        ep=read(epdir/f'{line}.tsv',eqc['output_hashes'][f'{line}.tsv']);require(ep.gene.is_unique and set(ep.cell_line)=={line},'endpoint identity mismatch');ep=ep.set_index('gene').reindex(genes);lfc=ep.log2FoldChange.to_numpy(float); se=ep.lfcSE.to_numpy(float);padj=ep.padj.to_numpy(float);mask=union&np.isfinite(lfc)&np.isfinite(se);tested=mask&np.isfinite(padj);deg=tested&(padj<=.05)&(abs(lfc)>=1)
        r=ref.loc[(ref.target==line)&(ref.method=='observed_longitudinal_72h')];require(len(r)==1,'endpoint reference missing');r=r.iloc[0]; require((int(mask.sum()),int(tested.sum()),int(deg.sum()))==(r.n_genes,r.n_tested,r.n_deg),'endpoint support mismatch'); require(np.isclose(rho(abs(z[72][mask]),abs(lfc[mask])),r.spearman_abs_lfc,atol=1e-10),'endpoint magnitude correlation mismatch')
        for t in TIMES:
            for label,m in [('all_endpoint_evaluable',mask),('endpoint_deg',deg),('both_abs_raw_ge_1',mask&(abs(raw[t])>=1)&(abs(lfc)>=1))]:
                endpoints.append(dict(target=line,time_h=t,subset=label,**agreement(raw[t],lfc,m)))
        qc.append(dict(target=line,n_fold=len(genes),n_network_union=int(union.sum()),n_endpoint=int(mask.sum()),n_endpoint_tested=int(tested.sum()),n_endpoint_deg=int(deg.sum()),max_abs_preprocessing_difference=maxdiff))
        print('PASS',line,'frozen preprocessing and endpoint support',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('observed_direction_counts',state),('observed_direction_changes',changes),('observed_endpoint_direction',endpoints),('kras_observed_response',kras_rows),('direction_qc',qc)]:pd.DataFrame(rows).to_csv(out/f'{name}.tsv',sep='\t',index=False)
    (out/'direction_audit.json').write_text(json.dumps(dict(status='PASS',scope='observed-only descriptive audit; deposited LFC signs as provided, no signed model predictions or inferential tests',input_sha256=hashes),indent=2)+'\n')
    print('RESPONSE_DIRECTION_AUDIT_PASS')
if __name__=='__main__':main()
