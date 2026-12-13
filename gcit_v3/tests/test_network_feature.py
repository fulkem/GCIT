import numpy as np
from kras_gcit.eval_utils import pooled_neighbor_mean_abs_z12_from_graphs


def test_pooled_neighbor_mean_abs_z12():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    g1 = np.array([[0, 1], [1, 2]], dtype=np.int64)
    g2 = np.array([[0, 2], [2, 3]], dtype=np.int64)
    got = pooled_neighbor_mean_abs_z12_from_graphs(x, [g1, g2])
    # node0 -> neighbours 1,2 => (2+4)/2 = 3
    # node1 -> neighbours 0,2 => (1+4)/2 = 2.5
    # node2 -> neighbours 1,0,3 => (2+1+8)/3
    # node3 -> neighbour 2 => 4
    exp = np.array([3.0, 2.5, 11.0/3.0, 4.0])
    assert np.allclose(got, exp)
