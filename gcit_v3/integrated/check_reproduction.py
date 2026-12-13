"""Verify complete archived expression tables and lock prepared inputs before LOCO."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import read_counts, sha, sample_map, prepare_fold
from kras_gcit.config import CELL_LINES, TIMES, INTERACTOMES
from kras_gcit.data import load_manifest, load_graph_full_universe

# Historical reproduction contract, not user-adjustable at the CLI.
EXPECTED_FULL = 18038
EXPECTED_TARGETS = {"LS174T": 17079, "SW480": 17094}


def full_universe(counts):
    cpm = counts.div(counts.sum(axis=0), axis=1) * 1e6
    return set(counts.index[((cpm >= 1).sum(axis=1) >= 3) & (counts.sum(axis=1) >= 10)])


def table(path):
    d = pd.read_csv(path, sep='\t', dtype={'gene':str})
    k = ['cell_line','time_h','gene']; cols=['robust_z','abs_z','mean_pair_cpm']
    if d[k].isna().any().any() or d.duplicated(k).any():
        raise ValueError(f'{path}: missing or duplicate keys')
    if set(d.cell_line)!=set(CELL_LINES) or set(d.time_h)!=set(TIMES):
        raise ValueError(f'{path}: incorrect context/time support')
    genes=set(d.gene)
    if len(d)!=len(genes)*len(CELL_LINES)*len(TIMES) or any(set(g.gene)!=genes for _,g in d.groupby(k[:2])):
        raise ValueError(f'{path}: incomplete context/time/gene grid')
    if not np.isfinite(d[cols].to_numpy(float)).all() or not np.allclose(d.abs_z,np.abs(d.robust_z),atol=1e-6,rtol=1e-6):
        raise ValueError(f'{path}: invalid values')
    return d.set_index(k).sort_index()[cols]


def compare(fresh_path, archived_path, label, tol):
    f,a=table(fresh_path),table(archived_path)
    if not f.index.equals(a.index):
        print(f'{label}: key sets differ'); return False
    ok=True
    for col in f:
        d=np.abs(f[col]-a[col]); print(f'{label}: max |diff| {col}: {d.max():.3g}')
        ok &= bool(np.allclose(f[col],a[col],atol=tol,rtol=tol if col=='mean_pair_cpm' else 0))
    return ok


def prepared_hashes(root):
    root=Path(root).resolve(); paths=[]
    for t in CELL_LINES:
        d=root/t; paths += [d/'observed.tsv.gz',d/'manifest.json',d/'prep.json']
        for row in load_manifest(d/'manifest.json'):
            paths.extend(Path(row['path']).resolve()/n for n in ('nodes.tsv','dataset.npz','meta.json'))
    return {str(p):sha(p) for p in sorted(set(paths))}


def verify_stamp(root):
    root=Path(root).resolve(); stamp=json.loads((root/'REPRODUCTION_PASS.json').read_text())
    if stamp.get('contract')!='historical_reproduction_v2':
        raise ValueError('obsolete reproduction stamp; run full gate again')
    if stamp['prepared_hashes']!=prepared_hashes(root):
        raise ValueError('prepared inputs changed since reproduction check')
    print('REPRODUCTION PASS: prepared hashes match')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepared',required=True); p.add_argument('--verify-only',action='store_true')
    for n in ('counts','samples','original-genes','original-manifest','archived-ls','archived-sw','archived-manifest-ls','archived-manifest-sw'):p.add_argument('--'+n)
    p.add_argument('--tol',type=float,default=1e-4); a=p.parse_args(); root=Path(a.prepared).resolve()
    if a.verify_only: verify_stamp(root); return
    stamp=root/'REPRODUCTION_PASS.json'; stamp.unlink(missing_ok=True)
    if not all(getattr(a,n) for n in ('counts','samples','original_genes','original_manifest','archived_ls','archived_sw','archived_manifest_ls','archived_manifest_sw')):p.error('all archive inputs and counts are required')
    if not 0<a.tol<=1e-4:p.error('tolerance must be positive and <= 1e-4')
    x=read_counts(a.counts); og=Path(a.original_genes); orig=set(pd.read_csv(og,sep='\t',dtype={'gene':str}).gene) if og.suffix in ('.gz','.tsv') else set(og.read_text().split())
    fu=full_universe(x); ok=fu==orig and len(orig)==EXPECTED_FULL
    print(f'full universe: fresh {len(fu)}, archive {len(orig)}, symmetric difference {len(fu^orig)}')
    for t,ap,am,n in [('LS174T',a.archived_ls,a.archived_manifest_ls,EXPECTED_TARGETS['LS174T']),('SW480',a.archived_sw,a.archived_manifest_sw,EXPECTED_TARGETS['SW480'])]:
        fp=root/t/'observed.tsv.gz'; ok &= compare(fp,ap,t,a.tol); genes=sorted(set(table(fp).index.get_level_values('gene')));ok &= len(genes)==n
        fresh=load_manifest(root/t/'manifest.json'); old=load_manifest(am)
        for line in CELL_LINES:
            for inter in INTERACTOMES:
                e,_=load_graph_full_universe(fresh,line,inter,genes); z,_=load_graph_full_universe(old,line,inter,genes)
                same=np.array_equal(e,z); print(t,line,inter,'archived edges match',same);ok &= same
    # Also verify the new HCT116 fold, not merely its subset relationship.
    # Recompute all fold tables from the same mapped counts and explicit metadata.
    m=sample_map(a.samples,x); original=load_manifest(a.original_manifest)
    for t in CELL_LINES:
        expected,allowed=prepare_fold(x,m,t)
        expected=expected.set_index(['cell_line','time_h','gene']).sort_index()[['robust_z','abs_z','mean_pair_cpm']]
        actual=table(root/t/'observed.tsv.gz')
        same=actual.index.equals(expected.index) and all(np.allclose(actual[c],expected[c],atol=a.tol,rtol=a.tol if c=='mean_pair_cpm' else 0) for c in actual)
        print(t,'recomputed expression match',same);ok &= same
        genes=sorted(set(actual.index.get_level_values('gene')));ok &= set(genes)<=fu
        fresh=load_manifest(root/t/'manifest.json')
        for line in CELL_LINES:
            for inter in INTERACTOMES:
                e,_=load_graph_full_universe(fresh,line,inter,genes);z,_=load_graph_full_universe(original,line,inter,genes)
                same=np.array_equal(e,z);print(t,line,inter,'full-universe restricted edges match',same);ok &= same
        meta=json.loads((root/t/'prep.json').read_text())
        ok &= (meta['counts_sha256']==sha(a.counts) and meta['samples_sha256']==sha(a.samples) and meta['filter_samples']==allowed and meta['target']==t and meta['n_genes']==len(genes) and meta['observed_sha256']==sha(root/t/'observed.tsv.gz'))
    if not ok:raise SystemExit('REPRODUCTION FAIL: do not launch LOCO')
    stamp.write_text(json.dumps({'prepared_hashes':prepared_hashes(root),'tolerance':a.tol,'counts_sha256':sha(a.counts),'samples_sha256':sha(a.samples),'contract':'historical_reproduction_v2'},indent=2));print('REPRODUCTION PASS')

if __name__=='__main__':main()
