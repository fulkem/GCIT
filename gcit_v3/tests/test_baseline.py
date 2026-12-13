import numpy as np,pandas as pd
from kras_gcit.data import ObservedMatrix
from kras_gcit.baseline import fit_baseline_bank,bank_to_dict,bank_from_dict

def obs(n=120):
    genes=[f'g{i}' for i in range(n)];by={'A':{}}
    for t in [12,24,48,72]:
        z=np.linspace(-2,2,n)+(t-12)/100
        by['A'][t]=pd.DataFrame({'gene':genes,'robust_z':z,'abs_z':np.abs(z),'mean_pair_cpm':np.ones(n)},index=genes)
    return ObservedMatrix(genes,by)
def test_baseline_roundtrip():
    o=obs();b=fit_baseline_bank(o,['A'],10);x=np.linspace(0,2,20);p=b[(12,72)].predict(x);bb=bank_from_dict(bank_to_dict(b));q=bb[(12,72)].predict(x);assert np.allclose(p,q);assert np.isfinite(p).all()
