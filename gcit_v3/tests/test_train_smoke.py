import numpy as np,pandas as pd
from kras_gcit.data import ObservedMatrix
from kras_gcit.config import FrozenConfig
from kras_gcit.train import fit_model,predict_target

def make_obs(n=240):
    genes=[f'g{i}' for i in range(n)];by={}
    rng=np.random.default_rng(1)
    for line,shift in [('A',0.0),('B',0.15),('C',-0.1)]:
        by[line]={};base=rng.normal(0,1,n)
        for t in [12,24,48,72]:
            z=base+shift+0.004*(t-12)*np.tanh(base)+rng.normal(0,0.05,n)
            by[line][t]=pd.DataFrame({'gene':genes,'robust_z':z,'abs_z':np.abs(z),'mean_pair_cpm':np.exp(np.clip(base+5,0,10))},index=genes)
    return ObservedMatrix(genes,by)
def graphs(n):
    gs=[];deg=[]
    for r in range(5):
        u=np.arange(n-1);v=u+1;e=np.stack([u,v]);gs.append(e);d=np.zeros(n,np.float32);np.add.at(d,u,1);np.add.at(d,v,1);deg.append(d)
    return gs,np.stack(deg,axis=1)
def test_fit_predict_cpu():
    o=make_obs();g,d=graphs(len(o.genes));cfg=FrozenConfig(max_epochs=2,eval_every=1,min_class=1,rank_pairs_per_transition=64,baseline_bins=5,rank_bins=5,hidden_dim=16,gene_embed_dim=8)
    f=fit_model(o,['A'],g,d,'real',1.0,0.25,1,cfg,device='cpu',validation_line='B');assert len(f.history)==2;assert np.isfinite(f.history.val_mean_conditional_auroc).any()
    p=predict_target(f.model,o,'C',g,d,f.baseline_bank);assert len(p)==len(o.genes)*3;assert {'z_pred','abs_z_pred','abs_score_pred','innovation_pred'}<=set(p.columns)
