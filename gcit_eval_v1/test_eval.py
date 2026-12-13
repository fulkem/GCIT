import itertools
import numpy as np
import pandas as pd
import pytest
from paired_stats import paired_signflip
from compare_methods import compare, KEY, VARIANTS
from extra_audit import edge_keys, validate_history
from kras_gcit.config import CELL_LINES, HEADLINE_Q, FINAL_SEEDS

def test_signflip():
    assert paired_signflip(np.ones(12))==(1.,2/4096)
    assert paired_signflip(np.ones(12),False)==(1.,1/4096)
    assert paired_signflip(np.zeros(12))==(0.,1.)
    assert all(np.isnan(paired_signflip([np.nan]+[1.]*11)))

def test_match():
    p=pd.DataFrame(itertools.product(CELL_LINES,(24,48,72),HEADLINE_Q,('onset','transient'),VARIANTS,FINAL_SEEDS),columns=KEY)
    p['conditional_auroc']=.5;s=p.copy();s['conditional_auroc']=.6
    d,r=compare(p,s)
    assert len(d)==3240 and len(r)==270 and np.allclose(r.mean_paired_diff,.1)
    assert r.primary_72h_onset.sum()==15
    s.loc[0,'conditional_auroc']=np.nan
    _,r=compare(p,s);assert r.p_two_sided.isna().sum()==1 and r.bh_q.isna().sum()==1
    with pytest.raises(ValueError):compare(p,s.iloc[:-1])

def test_graph():
    assert len(edge_keys(np.array([[0,1],[1,2]]),3))==2
    for e in (np.array([[0],[0]]),np.array([[0,1],[1,0]]),np.array([[0],[3]])):
        with pytest.raises(ValueError):edge_keys(e,3)

def test_history():
    h=pd.DataFrame({'epoch':range(1,201),'train_loss':1.})
    validate_history(h,200)
    with pytest.raises(ValueError):validate_history(h.iloc[:-1],200)
    h.loc[5,'train_loss']=np.nan
    with pytest.raises(ValueError):validate_history(h,200)
