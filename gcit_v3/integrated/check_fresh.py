"""Validate a new study against its own count matrix, manifest and edge inputs.
No historic expression tables, graph files or expected gene counts are required.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import read_counts, sample_map, prepare_fold, sha
from check_reproduction import table, full_universe, prepared_hashes
from kras_gcit.config import CELL_LINES, INTERACTOMES
from kras_gcit.data import load_manifest, load_graph_full_universe


def require(ok,msg):
    if not ok: raise ValueError(msg)


def verify_stamp(root):
    root=Path(root).resolve()
    s=json.loads((root/'FRESH_INPUT_PASS.json').read_text())
    require(s['contract']=='fresh_inputs_v1','wrong gate contract')
    require(s['prepared_hashes']==prepared_hashes(root),'prepared inputs changed')
    require(all(sha(p)==h for p,h in s['source_hashes'].items()),'source inputs changed')
    print('FRESH INPUT PASS: hashes verified')


def validate(counts,samples,edges_dir,prepared):
    root=Path(prepared).resolve(); stamp=root/'FRESH_INPUT_PASS.json';stamp.unlink(missing_ok=True)
    x=read_counts(counts);m=sample_map(samples,x); fu=full_universe(x)
    ef={i:Path(edges_dir).resolve()/f'{i}.tsv' for i in INTERACTOMES}
    source={str(Path(p).resolve()):sha(p) for p in [counts,samples,*ef.values()]}
    sizes={}
    for t in CELL_LINES:
        d=root/t;expected,allowed=prepare_fold(x,m,t)
        expected=expected.set_index(['cell_line','time_h','gene']).sort_index()
        actual=table(d/'observed.tsv.gz')
        require(actual.index.equals(expected.index),f'{t}: expression keys differ')
        for c in actual:
            require(np.allclose(actual[c],expected[c],atol=1e-6,rtol=1e-7),f'{t}: {c} differs')
        genes=sorted(set(actual.index.get_level_values('gene')));sizes[t]=len(genes)
        require(set(genes)<=fu,f'{t}: filter subset violation')
        meta=json.loads((d/'prep.json').read_text())
        require(meta['counts_sha256']==sha(counts) and meta['samples_sha256']==sha(samples) and meta['filter_samples']==allowed and meta['target']==t and meta['n_genes']==len(genes) and meta['observed_sha256']==sha(d/'observed.tsv.gz'),f'{t}: prep metadata mismatch')
        manifest=load_manifest(d/'manifest.json'); idx={g:j for j,g in enumerate(genes)}
        require(len(manifest)==len(CELL_LINES)*len(INTERACTOMES),f'{t}: unexpected manifest length')
        for i,p in ef.items():
            e=pd.read_csv(p,sep='\t',dtype=str)
            require({'gene_a','gene_b'}<=set(e),f'{p}: invalid edge schema')
            require(not e[['gene_a','gene_b']].isna().any().any(),f'{p}: missing edge identifiers')
            pairs=sorted({tuple(sorted((idx[a],idx[b]))) for a,b in zip(e.gene_a,e.gene_b) if a in idx and b in idx and a!=b})
            require(bool(pairs),f'{t}/{i}: empty graph')
            want=np.asarray(pairs,dtype=np.int64).T
            for l in CELL_LINES:
                got,info=load_graph_full_universe(manifest,l,i,genes)
                require(np.array_equal(want,got) and info['edges_missing_full_universe']==0,f'{t}/{l}/{i}: edges differ')
                gp=Path(info['dataset_path']); names=pd.read_csv(gp/'nodes.tsv',sep='\t',dtype=str)
                require(names.node_name.tolist()==genes,f'{t}/{l}/{i}: node universe differs')
                require(info['dataset_metadata']['source_sha256']==sha(p),f'{t}/{l}/{i}: edge hash differs')
        print(t,len(genes),'genes: expression and all graph views verified')
    require(all(sha(p)==h for p,h in source.items()),'sources changed during validation')
    stamp.write_text(json.dumps(dict(contract='fresh_inputs_v1',full_gene_count=len(fu),fold_gene_counts=sizes,source_hashes=source,prepared_hashes=prepared_hashes(root)),indent=2))
    print('FRESH INPUT PASS')


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--verify-only',action='store_true')
    for n in ('counts','samples','edges-dir'):p.add_argument('--'+n)
    a=p.parse_args()
    if a.verify_only:verify_stamp(a.prepared)
    elif not all((a.counts,a.samples,a.edges_dir)):p.error('counts, samples, edges-dir required')
    else:validate(a.counts,a.samples,a.edges_dir,a.prepared)
if __name__=='__main__':main()
