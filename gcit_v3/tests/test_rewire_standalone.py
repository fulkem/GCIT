import numpy as np
from kras_gcit.data import degree_from_edges
from kras_gcit.rewire import rewire_degree_preserving

def test_rewire_degree_preserved():
    n=20; pairs=[]
    for i in range(n): pairs += [(i,(i+1)%n),(i,(i+3)%n)]
    e=np.asarray(sorted(set(tuple(sorted(x)) for x in pairs)),dtype=np.int64).T
    r,m=rewire_degree_preserving(e,n,7,swap_multiplier=2.0,survival_slack=1.0,max_attempts=1)
    assert np.array_equal(degree_from_edges(n,e),degree_from_edges(n,r)); assert m['degree_preserved']
