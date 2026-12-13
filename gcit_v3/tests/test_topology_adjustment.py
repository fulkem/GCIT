import numpy as np
from kras_gcit.eval_utils import residualize_score_on_origin_covariates, edge_endpoint_pearson


def test_origin_covariate_residualization_removes_linear_signal():
    n = 200
    cpm = np.linspace(0.0, 5.0, n)
    az = np.linspace(1.0, 3.0, n) ** 2
    score = 3.0 + 2.5 * cpm - 1.7 * az
    r = residualize_score_on_origin_covariates(score, cpm, az)
    assert np.nanmax(np.abs(r)) < 1e-10


def test_edge_endpoint_pearson_detects_assortativity():
    x = np.array([0., 1., 2., 10., 11., 12.])
    e = np.array([[0, 1, 3, 4], [1, 2, 4, 5]], dtype=np.int64)
    assert edge_endpoint_pearson(x, e) > 0.9
