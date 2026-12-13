import numpy as np
from kras_gcit.eval_utils import topk_mask


def test_topk_mask_exact_count_and_deterministic_ties():
    score = np.array([1., 5., 5., 4., 0.])
    universe = np.array([True, True, True, True, False])
    got = topk_mask(score, universe, 2)
    assert got.sum() == 2
    # Tie at score 5 is resolved by lower full-universe index first.
    assert got.tolist() == [False, True, True, False, False]
