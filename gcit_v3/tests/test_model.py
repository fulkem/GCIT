import torch
from kras_gcit.model import MultiGraphGCIT


def graphs(n):
    out=[]
    for _ in range(5):
        u=torch.arange(0,n-1);v=u+1
        out.append(torch.stack([torch.cat([u,v]),torch.cat([v,u])]))
    return out


def test_shapes_and_gates():
    n=32;x=torch.randn(n,8);g=graphs(n);b=torch.ones(n)
    m=MultiGraphGCIT(n,8,variant='real');o=m(x,g,12,36,b)
    assert o['delta_z'].shape==(n,)
    assert o['innovation'].shape==(n,)
    assert o['abs_score'].shape==(n,)
    assert o['abs_hat'].shape==(n,)
    assert o['graph_gate'].shape==(n,1)
    assert len(o['relation_use_gates'])==5
    assert 0<float(o['graph_scale'])<1


def test_nograph_ignores_edges():
    n=12;x=torch.randn(n,8);g=graphs(n);b=torch.ones(n)
    m=MultiGraphGCIT(n,8,variant='nograph');m.eval()
    a=m(x,g,12,36,b)['delta_z']
    z=[torch.empty((2,0),dtype=torch.long) for _ in range(5)]
    c=m(x,z,12,36,b)['delta_z']
    assert torch.allclose(a,c)


def test_graph_gate_can_switch_context_off():
    n=20;x=torch.randn(n,8);g=graphs(n);b=torch.ones(n)
    real=MultiGraphGCIT(n,8,variant='real')
    ng=MultiGraphGCIT(n,8,variant='nograph')
    # Copy shared parameters exactly.
    sd=real.state_dict(); ngsd=ng.state_dict()
    for k in list(ngsd):
        if k in sd and ngsd[k].shape==sd[k].shape:
            ngsd[k]=sd[k].clone()
    ng.load_state_dict(ngsd)
    # Force both global and per-gene graph gates effectively off.
    with torch.no_grad():
        real.graph_scale_logit.fill_(-30)
        for mod in real.rel_use_gate:
            mod[-1].weight.zero_(); mod[-1].bias.fill_(-30)
        real.graph_gate[-1].weight.zero_(); real.graph_gate[-1].bias.fill_(-30)
    real.eval();ng.eval()
    a=real(x,g,12,36,b)['delta_z']; c=ng(x,g,12,36,b)['delta_z']
    assert torch.allclose(a,c,atol=1e-5,rtol=1e-5)


def test_nograph_uses_same_post_graph_normalization():
    n=10;x=torch.randn(n,8);b=torch.ones(n)
    m=MultiGraphGCIT(n,8,variant='nograph');m.eval()
    called=[]
    h=m.post_graph.register_forward_hook(lambda *args: called.append(True))
    _=m(x,[torch.empty((2,0),dtype=torch.long) for _ in range(5)],12,36,b)
    h.remove()
    assert called


def test_global_graph_gate_starts_half_open():
    m=MultiGraphGCIT(8,8,variant='real')
    scale=float(torch.sigmoid(m.graph_scale_logit).detach())
    assert abs(scale-0.5) < 1e-7
