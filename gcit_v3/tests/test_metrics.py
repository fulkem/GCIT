import numpy as np
from kras_gcit.metrics import eligible_strata,conditional_auc

def test_conditional_removes_linear_origin_shortcut():
    rng=np.random.default_rng(3);a=rng.uniform(0,3,4000);st=eligible_strata(a,20);p=1/(1+np.exp(-(a-1.5)));y=(rng.random(len(a))<p).astype(int);score=a.copy();auc,_,_=conditional_auc(y,score,a,st,20);assert 0.45<auc<0.55
