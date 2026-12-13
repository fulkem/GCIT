from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from .config import FINAL_SEEDS, INTERACTOMES, TRIVIAL_BASELINES, FrozenConfig, CONFIRMATORY_TARGETS
from .baseline import fit_baseline_bank
from .data import load_graph_full_universe, degree_from_edges, q_thresholds_for_line
from .metrics import conditional_auc_diagnostics, eligible_strata, transition_labels, conditional_auc


_GRAPH_BUNDLE_CACHE = {}


def _real_graph_bundle(manifest_rows, obs, line):
    """Load each REAL interactome once per process for one cell line."""
    key = (id(manifest_rows), id(obs), str(line))
    if key not in _GRAPH_BUNDLE_CACHE:
        graphs = []
        degrees = []
        for inter in INTERACTOMES:
            e, _ = load_graph_full_universe(manifest_rows, line, inter, obs.genes)
            graphs.append(e)
            degrees.append(degree_from_edges(len(obs.genes), e))
        _GRAPH_BUNDLE_CACHE[key] = (graphs, np.stack(degrees, axis=1))
    return _GRAPH_BUNDLE_CACHE[key]


def pooled_neighbor_mean_abs_z12_from_graphs(abs_z12, graphs):
    """Mean |z12| across all incident edges pooled over the five graph views.

    An edge present in more than one interactome contributes once per graph view,
    matching the frozen multi-view interpretation. Genes with no neighbours receive 0.
    """
    x = np.asarray(abs_z12, dtype=float)
    num = np.zeros(len(x), dtype=float)
    den = np.zeros(len(x), dtype=float)
    for e in graphs:
        e = np.asarray(e, dtype=np.int64)
        if e.size == 0:
            continue
        u, v = e
        np.add.at(num, u, x[v]); np.add.at(num, v, x[u])
        np.add.at(den, u, 1.0); np.add.at(den, v, 1.0)
    out = np.zeros(len(x), dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


def pooled_real_neighbor_mean_abs_z12(obs, manifest_rows, line):
    graphs, _ = _real_graph_bundle(manifest_rows, obs, line)
    a12 = obs.frame(line, 12)['abs_z'].to_numpy(float)
    return pooled_neighbor_mean_abs_z12_from_graphs(a12, graphs)


def residualize_score_on_origin_covariates(score, log_cpm12, abs_z12):
    """Remove linear score dependence on the gene's own 12 h state.

    This is label-free: the regression uses only the candidate score and origin
    covariates (log CPM and |z12|). It is used by the model-free topology test
    before the existing within-|z12|-stratum conditional AUROC.
    """
    y = np.asarray(score, dtype=float)
    c = np.asarray(log_cpm12, dtype=float)
    a = np.asarray(abs_z12, dtype=float)
    if not (y.shape == c.shape == a.shape):
        raise ValueError('score, log_cpm12, and abs_z12 must have identical shape')
    out = np.full_like(y, np.nan, dtype=float)
    ok = np.isfinite(y) & np.isfinite(c) & np.isfinite(a)
    if not np.any(ok):
        return out
    X = np.column_stack([np.ones(int(ok.sum())), c[ok], a[ok]])
    beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    out[ok] = y[ok] - X @ beta
    return out


def edge_endpoint_pearson(values, edge_index):
    """Pearson correlation of a node covariate across graph edge endpoints."""
    x = np.asarray(values, dtype=float)
    e = np.asarray(edge_index, dtype=np.int64)
    if e.ndim != 2 or e.shape[0] != 2:
        raise ValueError('edge_index must have shape [2,E]')
    if e.shape[1] < 3:
        return np.nan
    u, v = e
    a = x[u]; b = x[v]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def topk_mask(score, universe_mask, k):
    """Deterministic top-k active call inside a fixed gene universe."""
    s = np.asarray(score, dtype=float)
    m = np.asarray(universe_mask, dtype=bool)
    if s.shape != m.shape:
        raise ValueError('score/universe_mask shape mismatch')
    idx = np.flatnonzero(m & np.isfinite(s))
    out = np.zeros(len(s), dtype=bool)
    if len(idx) == 0 or int(k) <= 0:
        return out
    kk = min(int(k), len(idx))
    # Higher score first; full-universe index is a deterministic tie breaker.
    order = np.lexsort((idx, -s[idx]))
    out[idx[order[:kk]]] = True
    return out


def source_only_active_fraction(obs, manifest_rows, target, time_h, q):
    """Mean active fraction at a time point from the two non-target lines only."""
    vals = []
    for line in obs.by_line:
        if str(line) == str(target):
            continue
        mask = _line_union_mask(manifest_rows, obs, line)
        if not np.any(mask):
            continue
        thr = q_thresholds_for_line(obs, line, (q,), 12)[float(q)]
        active = obs.frame(line, int(time_h))['abs_z'].to_numpy(float) >= thr
        vals.append(float(np.mean(active[mask])))
    return float(np.mean(vals)) if vals else np.nan


def source_only_active_k(obs, manifest_rows, target, time_h, q, target_universe_mask=None):
    """Translate source-only active prevalence into a target-universe top-k."""
    mask = _line_union_mask(manifest_rows, obs, target) if target_universe_mask is None else np.asarray(target_universe_mask, bool)
    frac = source_only_active_fraction(obs, manifest_rows, target, time_h, q)
    if not np.isfinite(frac):
        return 0
    return int(np.clip(np.rint(frac * int(mask.sum())), 0, int(mask.sum())))


def require_confirmatory_predictions_complete(root, targets):
    """Fail closed before any confirmatory target outcome is evaluated.

    If LS174T or SW480 is requested, require the full frozen 72-fit GCIT
    confirmatory matrix (2 targets x 3 variants x 12 seeds) to exist first.
    This prevents baseline/evaluation tools from partially unblinding outcomes.
    """
    targets = tuple(str(x) for x in targets)
    if not any(t in CONFIRMATORY_TARGETS for t in targets):
        return
    missing = []
    for target in CONFIRMATORY_TARGETS:
        for variant in ('real', 'rewired', 'nograph'):
            for seed in FINAL_SEEDS:
                p = Path(root) / target / variant / f'seed_{seed:02d}' / 'predictions.tsv.gz'
                if not p.exists():
                    missing.append(str(p))
    if missing:
        preview = '\n'.join(missing[:8])
        raise RuntimeError(
            f'CONFIRMATORY BLIND ACTIVE: {len(missing)} of 72 final prediction files are missing. '
            'LS174T/SW480 outcome evaluation is refused until all 72 fits exist.\n' + preview
        )


def _line_union_mask(manifest_rows, obs, line):
    return np.any(real_degree_matrix(manifest_rows, obs, line) > 0, axis=1)


def _conditional_auc_line_feature(obs, manifest_rows, line, horizon, q, task, cfg, score):
    _,_,_,elig,y,aa,st = cell_arrays(obs, line, horizon, q, task, cfg)
    m = _line_union_mask(manifest_rows, obs, line)[elig]
    yy = y[m]
    if (yy == 1).sum() < cfg.min_class or (yy == 0).sum() < cfg.min_class:
        return np.nan
    return conditional_auc(yy, np.asarray(score, float)[elig][m], aa[m], strata=st[m], n_bins=cfg.rank_bins)[0]


def _choose_source_only_sign(obs, manifest_rows, target, horizon, q, task, cfg, feature_name):
    """Choose +/- orientation using source outcomes only, never target future labels."""
    sources = [x for x in obs.by_line if x != target]
    vals = {1.0: [], -1.0: []}
    for line in sources:
        f12 = obs.frame(line, 12)
        if feature_name == 'log_cpm12':
            raw = np.log1p(np.maximum(f12['mean_pair_cpm'].to_numpy(float), 0.0))
        elif feature_name == 'signed_z12':
            raw = f12['robust_z'].to_numpy(float)
        elif feature_name == 'degree_sum':
            raw = np.log1p(real_degree_matrix(manifest_rows, obs, line)).sum(axis=1)
        elif feature_name == 'real_neighbor_mean_abs_z12':
            raw = pooled_real_neighbor_mean_abs_z12(obs, manifest_rows, line)
        else:
            raise ValueError(feature_name)
        for sign in (1.0, -1.0):
            a = _conditional_auc_line_feature(obs, manifest_rows, line, horizon, q, task, cfg, sign * raw)
            if np.isfinite(a):
                vals[sign].append(a)
    mp = np.mean(vals[1.0]) if vals[1.0] else -np.inf
    mn = np.mean(vals[-1.0]) if vals[-1.0] else -np.inf
    return 1.0 if mp >= mn else -1.0


def _retrieval_features_for_line(obs, manifest_rows, line, donor_lines, horizon, q, task, cfg):
    """Baseline feature matrix for one line using only other donor-line futures."""
    donor_future = np.mean(np.stack([obs.frame(s, horizon)['abs_z'].to_numpy(float) for s in donor_lines]), axis=0)
    bank = fit_baseline_bank(obs, donor_lines, cfg.baseline_bins)
    donor_innov = []
    donor_events = []
    for s in donor_lines:
        a0 = obs.frame(s, 12)['abs_z'].to_numpy(float)
        af = obs.frame(s, horizon)['abs_z'].to_numpy(float)
        donor_innov.append(af - bank[(12, horizon)].predict(a0))
        sthr = q_thresholds_for_line(obs, s, (q,), 12)[float(q)]
        on0 = a0 >= sthr; onf = af >= sthr
        donor_events.append(((~on0) & onf).astype(float) if task == 'onset' else (on0 & (~onf)).astype(float))
    donor_innov = np.mean(np.stack(donor_innov), axis=0)
    donor_event = np.mean(np.stack(donor_events), axis=0)
    f12 = obs.frame(line, 12)
    log_cpm = np.log1p(np.maximum(f12['mean_pair_cpm'].to_numpy(float), 0.0))
    degree = np.log1p(real_degree_matrix(manifest_rows, obs, line)).sum(axis=1)
    signed = f12['robust_z'].to_numpy(float)
    ab = f12['abs_z'].to_numpy(float)
    neighbor = pooled_real_neighbor_mean_abs_z12(obs, manifest_rows, line)
    return np.column_stack([donor_future, donor_innov, donor_event, log_cpm, degree, signed, ab, neighbor])


def ridge_source_only_score(obs, manifest_rows, target, horizon, q, task, cfg):
    """Linear source-only comparator combining the frozen trivial features.

    Train examples come from the two source lines. For each source line, future
    retrieval features are built only from the *other* source line, avoiding
    same-line future leakage. The target score uses both source lines as donors.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import RidgeClassifier

    sources = [x for x in obs.by_line if x != target]
    Xs=[]; ys=[]
    for line in sources:
        donor = [x for x in sources if x != line]
        X = _retrieval_features_for_line(obs, manifest_rows, line, donor, horizon, q, task, cfg)
        _,_,_,elig,y,_,_ = cell_arrays(obs, line, horizon, q, task, cfg)
        m = _line_union_mask(manifest_rows, obs, line)[elig]
        yy = y[m]
        if len(np.unique(yy)) < 2:
            continue
        Xs.append(X[elig][m]); ys.append(yy)
    if not Xs:
        return np.full(len(obs.genes), np.nan)
    Xtr=np.vstack(Xs); ytr=np.concatenate(ys)
    if len(np.unique(ytr)) < 2:
        return np.full(len(obs.genes), np.nan)
    clf = make_pipeline(
        StandardScaler(),
        RidgeClassifier(alpha=1.0, class_weight='balanced')
    )
    clf.fit(Xtr, ytr)
    Xt = _retrieval_features_for_line(obs, manifest_rows, target, sources, horizon, q, task, cfg)
    return np.asarray(clf.decision_function(Xt), float)


def load_seed_score(root, target, variant, seed, horizon, column='abs_score_pred'):
    p = Path(root) / target / variant / f'seed_{seed:02d}' / 'predictions.tsv.gz'
    if not p.exists():
        raise FileNotFoundError(p)
    d = pd.read_csv(p, sep='\t')
    x = d[d.target_time_h.astype(int) == int(horizon)].sort_values('gene')
    if column not in x.columns:
        raise RuntimeError(f'{column} missing from {p}; v2.1 predictions required')
    return x.gene.astype(str).tolist(), x[column].to_numpy(float)


def mean_score(root, target, variant, horizon, column='abs_score_pred'):
    arr = []
    genes = None
    for seed in FINAL_SEEDS:
        g, s = load_seed_score(root, target, variant, seed, horizon, column=column)
        if genes is None:
            genes = g
        elif genes != g:
            raise RuntimeError('gene order mismatch across seeds')
        arr.append(s)
    return genes, np.mean(np.stack(arr), axis=0)


def real_degree_matrix(manifest_rows, obs, target):
    return _real_graph_bundle(manifest_rows, obs, target)[1]


def real_graphs(manifest_rows, obs, target):
    return _real_graph_bundle(manifest_rows, obs, target)[0]


def union_mask(manifest_rows, obs, target):
    return np.any(real_degree_matrix(manifest_rows, obs, target) > 0, axis=1)


def cell_arrays(obs, target, horizon, q, task, cfg: FrozenConfig):
    abs12 = obs.frame(target, 12)['abs_z'].to_numpy(float)
    absf = obs.frame(target, horizon)['abs_z'].to_numpy(float)
    threshold = q_thresholds_for_line(obs, target, (q,), 12)[float(q)]
    eligible, y = transition_labels(abs12, absf, threshold, task)
    aa = abs12[eligible]
    strata = eligible_strata(aa, cfg.rank_bins)
    return abs12, absf, threshold, eligible, y, aa, strata


def conditional_auc_for_mask(y_full, score_full, abs_origin_full, strata_full, mask, cfg):
    y = y_full[mask]
    s = score_full[mask]
    a = abs_origin_full[mask]
    st = strata_full[mask]
    if (y == 1).sum() < cfg.min_class or (y == 0).sum() < cfg.min_class:
        return np.nan, None, 0, 0
    auc, _, residual, used, pairs = conditional_auc_diagnostics(
        y, s, a, strata=st, n_bins=cfg.rank_bins
    )
    return auc, residual, used, pairs


def source_baseline_scores(obs, manifest_rows, target, horizon, q, task, cfg: FrozenConfig):
    sources = [x for x in obs.by_line if x != target]
    if len(sources) != 2:
        raise ValueError('expected exactly two source lines')

    # Retrieval-style baselines are built only from source-line outcomes.
    source_future = np.stack([
        obs.frame(s, horizon)['abs_z'].to_numpy(float) for s in sources
    ])
    source_mean_future_abs = source_future.mean(axis=0)

    bank = fit_baseline_bank(obs, sources, cfg.baseline_bins)
    innov = []
    for s in sources:
        a0 = obs.frame(s, 12)['abs_z'].to_numpy(float)
        af = obs.frame(s, horizon)['abs_z'].to_numpy(float)
        innov.append(af - bank[(12, horizon)].predict(a0))
    source_mean_innovation = np.mean(np.stack(innov), axis=0)

    events = []
    for s in sources:
        sthr = q_thresholds_for_line(obs, s, (q,), 12)[float(q)]
        a0 = obs.frame(s, 12)['abs_z'].to_numpy(float)
        af = obs.frame(s, horizon)['abs_z'].to_numpy(float)
        on0 = a0 >= sthr
        onf = af >= sthr
        ev = ((~on0) & onf).astype(float) if task == 'onset' else (on0 & (~onf)).astype(float)
        events.append(ev)
    source_event_rate = np.mean(np.stack(events), axis=0)

    target12 = obs.frame(target, 12)
    log_cpm12 = np.log1p(np.maximum(target12['mean_pair_cpm'].to_numpy(float), 0.0))
    signed_z12 = target12['robust_z'].to_numpy(float)
    abs_z12 = target12['abs_z'].to_numpy(float)
    deg = real_degree_matrix(manifest_rows, obs, target)
    degree_sum = np.log1p(deg).sum(axis=1)

    log_sign = _choose_source_only_sign(obs, manifest_rows, target, horizon, q, task, cfg, 'log_cpm12')
    degree_sign = _choose_source_only_sign(obs, manifest_rows, target, horizon, q, task, cfg, 'degree_sum')
    signed_sign = _choose_source_only_sign(obs, manifest_rows, target, horizon, q, task, cfg, 'signed_z12')
    neighbor = pooled_real_neighbor_mean_abs_z12(obs, manifest_rows, target)
    neighbor_sign = _choose_source_only_sign(obs, manifest_rows, target, horizon, q, task, cfg, 'real_neighbor_mean_abs_z12')
    ridge = ridge_source_only_score(obs, manifest_rows, target, horizon, q, task, cfg)

    return {
        'source_mean_future_abs': source_mean_future_abs if task == 'onset' else -source_mean_future_abs,
        'source_mean_innovation': source_mean_innovation if task == 'onset' else -source_mean_innovation,
        'source_event_rate': source_event_rate,
        'log_cpm12': log_sign * log_cpm12,
        'degree_sum': degree_sign * degree_sum,
        'signed_z12': signed_sign * signed_z12,
        'abs_z12_sanity': abs_z12 if task == 'onset' else -abs_z12,
        'real_neighbor_mean_abs_z12': neighbor_sign * neighbor,
        'ridge_source_features': ridge,
    }
