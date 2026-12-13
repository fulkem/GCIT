import sys
from pathlib import Path
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'integrated'))
from check_reproduction import compare, table
from kras_gcit.config import CELL_LINES,TIMES

@pytest.fixture
def observed():
 return pd.DataFrame([dict(cell_line=l,time_h=t,gene=g,robust_z=1.,abs_z=1.,mean_pair_cpm=10.) for l in CELL_LINES for t in TIMES for g in ['a','b','c']])

def test_complete_rows(observed,tmp_path):
 a=tmp_path/'a.tsv';b=tmp_path/'b.tsv';observed.to_csv(a,sep='\t',index=False)
 observed.iloc[:-1].to_csv(b,sep='\t',index=False)
 with pytest.raises(ValueError,match='incomplete'):compare(b,a,'test',1e-4)

def test_duplicate_rows(observed,tmp_path):
 a=tmp_path/'a.tsv';pd.concat([observed,observed.iloc[:1]]).to_csv(a,sep='\t',index=False)
 with pytest.raises(ValueError,match='duplicate'):table(a)

def test_reordered_and_changed(observed,tmp_path):
 a=tmp_path/'a.tsv';b=tmp_path/'b.tsv';observed.to_csv(a,sep='\t',index=False);observed.iloc[::-1].to_csv(b,sep='\t',index=False)
 assert compare(b,a,'test',1e-4)
 observed.loc[0,'mean_pair_cpm']=11;observed.to_csv(b,sep='\t',index=False)
 assert not compare(b,a,'test',1e-4)

@pytest.fixture
def full_gate(tmp_path, monkeypatch):
    """Exercise the actual CLI entry point with tiny distinct fold universes."""
    import json
    import numpy as np
    import check_reproduction as gate
    from prepare import prepare_fold, build_graphs, sha
    from kras_gcit.config import INTERACTOMES
    rng=np.random.default_rng(98)
    m=pd.DataFrame([dict(sample=f's{i}',gsm=f'GSM{i+100}',cell_line=l,time_h=t,condition=c,accession={'HCT116':'GSE249954','LS174T':'GSE250117','SW480':'GSE250118'}[l]) for i,(l,t,c) in enumerate((l,t,c) for l in CELL_LINES for t in TIMES for c in ('siControl','siKRAS'))])
    x=pd.DataFrame(rng.integers(10,100,(6,24)),index=list('abcdef'),columns=m['sample'])
    # e and f are supported only by future samples of distinct target contexts.
    for g,t in [('e','LS174T'),('f','SW480')]:
        x.loc[g,m.loc[~((m.cell_line==t)&(m.time_h>12)),'sample']]=0
    x.index.name='gene'; cp=tmp_path/'counts.tsv';sp=tmp_path/'samples.tsv';x.to_csv(cp,sep='\t');m.to_csv(sp,sep='\t',index=False)
    edges=tmp_path/'edges';edges.mkdir()
    for inter in INTERACTOMES:pd.DataFrame({'gene_a':list('abcde'),'gene_b':list('bcdef')}).to_csv(edges/f'{inter}.tsv',sep='\t',index=False)
    orig=tmp_path/'original';orig.mkdir(); (orig/'manifest.json').write_text(json.dumps(build_graphs(edges,list(x.index),orig)))
    og=orig/'genes.txt';og.write_text('\n'.join(x.index))
    prepared=tmp_path/'prepared';archive=tmp_path/'archive';expected={}
    for root in (prepared,archive):
        for t in CELL_LINES:
            d=root/t;d.mkdir(parents=True);obs,allowed=prepare_fold(x,m,t);genes=sorted(obs.gene.unique());expected[t]=len(genes)
            obs.to_csv(d/'observed.tsv.gz',sep='\t',index=False);(d/'manifest.json').write_text(json.dumps(build_graphs(edges,genes,d)))
            (d/'prep.json').write_text(json.dumps(dict(target=t,n_genes=len(genes),filter_samples=allowed,counts_sha256=sha(cp),samples_sha256=sha(sp),observed_sha256=sha(d/'observed.tsv.gz'))))
    monkeypatch.setattr(gate,'EXPECTED_FULL',6);monkeypatch.setattr(gate,'EXPECTED_TARGETS',{t:expected[t] for t in ('LS174T','SW480')})
    argv=['check_reproduction.py','--prepared',str(prepared),'--counts',str(cp),'--samples',str(sp),'--original-genes',str(og),'--original-manifest',str(orig/'manifest.json'),'--archived-ls',str(archive/'LS174T/observed.tsv.gz'),'--archived-sw',str(archive/'SW480/observed.tsv.gz'),'--archived-manifest-ls',str(archive/'LS174T/manifest.json'),'--archived-manifest-sw',str(archive/'SW480/manifest.json')]
    monkeypatch.setattr(sys,'argv',argv)
    return gate,prepared


def test_full_gate_writes_and_verifies_stamp(full_gate):
    gate,root=full_gate;gate.main();assert (root/'REPRODUCTION_PASS.json').is_file();gate.verify_stamp(root)
    with (root/'HCT116/prep.json').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='changed'):gate.verify_stamp(root)


def test_full_gate_rejects_changed_edge_and_clears_stamp(full_gate):
    import numpy as np
    gate,root=full_gate;gate.main();p=root/'HCT116/graphs/STRING/dataset.npz'
    with np.load(p) as z:e=z['static_edges'][:,1:]
    np.savez_compressed(p,static_edges=e)
    with pytest.raises(SystemExit,match='REPRODUCTION FAIL'):gate.main()
    assert not (root/'REPRODUCTION_PASS.json').exists()


def test_full_gate_rejects_wrong_expected_size(full_gate,monkeypatch):
    gate,root=full_gate;monkeypatch.setattr(gate,'EXPECTED_FULL',7)
    with pytest.raises(SystemExit,match='REPRODUCTION FAIL'):gate.main()
    assert not (root/'REPRODUCTION_PASS.json').exists()


def test_full_gate_rejects_changed_hct_expression(full_gate):
    import json
    from prepare import sha
    gate,root=full_gate;p=root/'HCT116/observed.tsv.gz';d=pd.read_csv(p,sep='\t');d.loc[0,'mean_pair_cpm']+=100;d.to_csv(p,sep='\t',index=False)
    m=root/'HCT116/prep.json';meta=json.loads(m.read_text());meta['observed_sha256']=sha(p);m.write_text(json.dumps(meta))
    with pytest.raises(SystemExit,match='REPRODUCTION FAIL'):gate.main()
    assert not (root/'REPRODUCTION_PASS.json').exists()
