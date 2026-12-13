"""Tests for the gene-specific source-trajectory baseline (revision v3)."""
import numpy as np, pandas as pd, pytest
from scipy.stats import spearmanr
from kras_gcit.data import ObservedMatrix
from kras_gcit.config import FrozenConfig
from kras_gcit.baseline import SourceTrajectoryBank, make_baseline, baseline_vector, baseline_to_dict
from kras_gcit.train import fit_model, predict_target, save_checkpoint
from horizon_diagnostics import diagnostics

LINES = ('HCT116', 'LS174T', 'SW480')


def make_obs(n=300, seed=3, target_future_shift=0.0):
    """Genes follow gene-specific trajectories shared across lines, so the
    gene ranking changes between horizons (unlike a function of |z12|)."""
    rng = np.random.default_rng(seed)
    genes = [f'g{i}' for i in range(n)]
    peak = rng.choice([24, 48, 72], n)              # gene-specific peak time
    amp = rng.gamma(2.0, 1.0, n)
    by = {}
    for line in LINES:
        by[line] = {}
        for t in (12, 24, 48, 72):
            z = amp * np.exp(-((t - peak) / 20.0) ** 2) + rng.normal(0, 0.3, n)
            if line == 'SW480' and t > 12:
                z = z + target_future_shift
            by[line][t] = pd.DataFrame({'gene': genes, 'robust_z': z, 'abs_z': np.abs(z),
                                        'mean_pair_cpm': np.full(n, 50.0)}, index=genes)
    return ObservedMatrix(genes, by)


def graphs(n):
    gs, deg = [], []
    for _ in range(5):
        u = np.arange(n - 1); v = u + 1; gs.append(np.stack([u, v]))
        d = np.zeros(n, np.float32); np.add.at(d, u, 1); np.add.at(d, v, 1); deg.append(d)
    return gs, np.stack(deg, axis=1)


CFG = FrozenConfig(max_epochs=3, eval_every=1, min_class=1, rank_pairs_per_transition=64,
                   baseline_bins=5, rank_bins=5, hidden_dim=16, gene_embed_dim=8)


def test_leave_one_source_out_for_training_lines():
    o = make_obs(); b = SourceTrajectoryBank(o, ['HCT116', 'LS174T'])
    # a training line's baseline is the OTHER source's future, never its own
    assert np.allclose(b.vector('HCT116', 48), o.frame('LS174T', 48)['abs_z'])
    assert np.allclose(b.vector('LS174T', 72), o.frame('HCT116', 72)['abs_z'])
    # a held-out target gets the mean over all sources (= source-mean comparator)
    exp = (o.frame('HCT116', 72)['abs_z'].to_numpy() + o.frame('LS174T', 72)['abs_z'].to_numpy()) / 2
    assert np.allclose(b.vector('SW480', 72), exp)


def test_requires_two_sources():
    with pytest.raises(ValueError):
        make_baseline(make_obs(), ['HCT116'], 'source_trajectory')
    with pytest.raises(ValueError):
        make_baseline(make_obs(), ['HCT116', 'LS174T'], 'nonsense')


def test_piecewise_default_is_unchanged():
    o = make_obs(); b = make_baseline(o, ['HCT116', 'LS174T'], 'piecewise', 5)
    a = np.linspace(0, 3, 10)
    assert np.allclose(baseline_vector(b, 'SW480', a, 12, 72), b[(12, 72)].predict(a))
    assert baseline_to_dict(b)['mode'] == 'piecewise'


def test_target_future_never_used():
    g, d = graphs(300)
    p = []
    for shift in (0.0, 5.0):
        o = make_obs(target_future_shift=shift)
        f = fit_model(o, ['HCT116', 'LS174T'], g, d, 'real', 1.0, 0.25, 0, CFG, device='cpu',
                      baseline_mode='source_trajectory')
        p.append(predict_target(f.model, o, 'SW480', g, d, f.baseline_bank))
    assert np.allclose(p[0].abs_score_pred, p[1].abs_score_pred)


def test_source_trajectory_reduces_horizon_collapse(tmp_path):
    o = make_obs(); g, d = graphs(300)
    res = {}
    for mode in ('piecewise', 'source_trajectory'):
        f = fit_model(o, ['HCT116', 'LS174T'], g, d, 'real', 1.0, 0.25, 0, CFG, device='cpu',
                      baseline_mode=mode)
        save_checkpoint(tmp_path / mode / 'final.pt', f, {'variant': 'real'})
        pred = predict_target(f.model, o, 'SW480', g, d, f.baseline_bank); pred['seed'] = 0
        sim, chg = diagnostics(o, pred, 'SW480')
        res[mode] = (sim.query("series=='gcit' and pair=='48-72'").spearman.item(),
                     chg.query("series=='gcit' and pair=='48-72'").spearman_with_observed_change.item())
    # synthetic sanity check only, not a performance claim
    assert res['source_trajectory'][0] < res['piecewise'][0]
    assert res['source_trajectory'][1] > res['piecewise'][1]
