from __future__ import annotations
import numpy as np
from scipy.stats import rankdata


def eligible_strata(abs_origin_eligible, n_bins: int = 20) -> np.ndarray:
    """Equal-frequency magnitude strata on the *eligible full-universe* genes.

    The returned labels are created once per biological cell before any scaffold
    mask is applied, so every interactome uses common conditioning boundaries.
    """
    a = np.asarray(abs_origin_eligible, float)
    if a.ndim != 1:
        raise ValueError("abs_origin_eligible must be 1D")
    if len(a) == 0:
        return np.empty(0, dtype=np.int16)
    r = rankdata(a, method="ordinal") - 1
    return np.minimum(r * int(n_bins) // len(a), int(n_bins) - 1).astype(np.int16)


def residualize_within_strata(score, abs_origin, strata) -> np.ndarray:
    """Remove the remaining linear |z_origin| trend within each magnitude stratum."""
    s = np.asarray(score, float)
    a = np.asarray(abs_origin, float)
    st = np.asarray(strata)
    if not (s.shape == a.shape == st.shape):
        raise ValueError("score, abs_origin, and strata must have identical shape")
    out = s.copy()
    for b in np.unique(st):
        m = st == b
        if m.sum() >= 3 and np.ptp(a[m]) > 0:
            # Equivalent to the calibrated v1.1 correction supplied in the audit.
            coef = np.polyfit(a[m], s[m], 1)
            out[m] = s[m] - np.polyval(coef, a[m])
        else:
            out[m] = s[m] - s[m].mean()
    return out


def _stratified_auc(y, s, st):
    """Pair-weighted AUROC over strata using exact Mann-Whitney rank sums."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    st = np.asarray(st)
    num = den = 0.0
    for b in np.unique(st):
        m = st == b
        n1 = int(y[m].sum())
        n0 = int(m.sum()) - n1
        if n1 and n0:
            r = rankdata(s[m], method="average")
            num += r[y[m] == 1].sum() - n1 * (n1 + 1) / 2
            den += n1 * n0
    return (num / den) if den else np.nan


def stratified_auc(y, score, strata, min_class=1):
    """Legacy/raw-score stratified AUROC retained only for low-level tests.

    Primary selection/evaluation MUST use conditional_auc instead.
    """
    y = np.asarray(y, int); s = np.asarray(score, float); st = np.asarray(strata)
    num = den = 0.0; used = 0
    for b in np.unique(st):
        m = st == b; yy = y[m]
        n1 = int((yy == 1).sum()); n0 = int((yy == 0).sum())
        if n1 < min_class or n0 < min_class:
            continue
        r = rankdata(s[m], method="average")
        num += r[yy == 1].sum() - n1 * (n1 + 1) / 2
        den += n1 * n0; used += 1
    return (float(num / den) if den else float("nan")), used, int(den)


def conditional_auc(y, score, abs_origin, strata=None, n_bins: int = 20):
    """Beyond-|z_origin| AUROC.

    Strata must be derived on the eligible full-universe genes. If a scaffold
    mask is applied, pass the corresponding subset of those precomputed strata.
    Scores are linearly residualized on |z_origin| within each stratum before
    AUROC is computed.
    """
    y = np.asarray(y, int)
    a = np.asarray(abs_origin, float)
    s = np.asarray(score, float)
    if not (y.shape == a.shape == s.shape):
        raise ValueError("y, score, and abs_origin must have identical shape")
    st = eligible_strata(a, n_bins) if strata is None else np.asarray(strata)
    if st.shape != y.shape:
        raise ValueError("strata shape mismatch")
    res = residualize_within_strata(s, a, st)
    return float(_stratified_auc(y, res, st)), st, res


def conditional_auc_diagnostics(y, score, abs_origin, strata=None, n_bins: int = 20):
    auc, st, res = conditional_auc(y, score, abs_origin, strata=strata, n_bins=n_bins)
    y = np.asarray(y, int); used = 0; pairs = 0
    for b in np.unique(st):
        m = st == b; n1 = int(y[m].sum()); n0 = int(m.sum()) - n1
        if n1 and n0:
            used += 1; pairs += n1 * n0
    return auc, st, res, used, int(pairs)


def permutation_null(y, residual, strata, n_perm: int, rng) -> np.ndarray:
    """Vectorized single-score null, preserving labels within eligible strata."""
    y = np.asarray(y, int); s = np.asarray(residual, float); st = np.asarray(strata)
    num = np.zeros(int(n_perm), dtype=float); den = 0.0
    for b in np.unique(st):
        m = st == b; n1 = int(y[m].sum()); n0 = int(m.sum()) - n1
        if not (n1 and n0):
            continue
        r = rankdata(s[m], method="average"); den += n1 * n0
        pick = np.argsort(rng.random((int(n_perm), len(r))), axis=1)[:, :n1]
        num += r[pick].sum(axis=1) - n1 * (n1 + 1) / 2
    return num / den if den else np.full(int(n_perm), np.nan)


def permutation_label_matrix(y, strata, n_perm: int, rng) -> np.ndarray:
    """One synchronized set of within-stratum label permutations.

    Returns uint8 [n_perm, n_eligible]. The same matrix can be subset by each
    interactome's REAL-scaffold mask, preserving cross-scaffold dependence.
    """
    y = np.asarray(y, int); st = np.asarray(strata)
    if y.shape != st.shape:
        raise ValueError("y/strata shape mismatch")
    out = np.zeros((int(n_perm), len(y)), dtype=np.uint8)
    for b in np.unique(st):
        idx = np.flatnonzero(st == b); n1 = int(y[idx].sum())
        if n1 == 0:
            continue
        if n1 == len(idx):
            out[:, idx] = 1; continue
        # Random continuous keys induce a uniform random subset of size n1.
        keys = rng.random((int(n_perm), len(idx)))
        pick_local = np.argpartition(keys, kth=n1 - 1, axis=1)[:, :n1]
        rows = np.arange(int(n_perm))[:, None]
        out[rows, idx[pick_local]] = 1
    return out


def stratified_auc_many(y_matrix, residual, strata) -> np.ndarray:
    """AUROC for many synchronized permuted label vectors against one score.

    Class counts are allowed to vary after scaffold subsetting, so numerator and
    denominator are accumulated separately for every permutation.
    """
    Y = np.asarray(y_matrix, dtype=np.uint8)
    s = np.asarray(residual, float); st = np.asarray(strata)
    if Y.ndim != 2 or Y.shape[1] != len(s) or s.shape != st.shape:
        raise ValueError("permutation matrix/score/strata shape mismatch")
    num = np.zeros(Y.shape[0], float); den = np.zeros(Y.shape[0], float)
    for b in np.unique(st):
        m = st == b; msize = int(m.sum())
        if msize < 2:
            continue
        YY = Y[:, m]
        n1 = YY.sum(axis=1).astype(float); n0 = msize - n1
        valid = (n1 > 0) & (n0 > 0)
        if not np.any(valid):
            continue
        ranks = rankdata(s[m], method="average")
        rsum = YY @ ranks
        num[valid] += rsum[valid] - n1[valid] * (n1[valid] + 1.0) / 2.0
        den[valid] += n1[valid] * n0[valid]
    out = np.full(Y.shape[0], np.nan, float)
    ok = den > 0; out[ok] = num[ok] / den[ok]
    return out


def transition_labels(abs_origin, abs_future, threshold, task):
    a0 = np.asarray(abs_origin, float); a1 = np.asarray(abs_future, float)
    on0 = a0 >= threshold; on1 = a1 >= threshold
    if task == "onset":
        eligible = ~on0; y = on1[eligible].astype(np.int8)
    elif task == "transient":
        eligible = on0; y = (~on1[eligible]).astype(np.int8)
    else:
        raise ValueError(task)
    return eligible, y


def oriented_score(z_pred, task):
    a = np.abs(np.asarray(z_pred, float))
    return a if task == "onset" else -a


def bh_fdr(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.isfinite(p)
    pv = p[ok]; m = len(pv)
    if not m:
        return out
    order = np.argsort(pv); r = pv[order] * m / np.arange(1, m + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]; r = np.clip(r, 0, 1)
    back = np.empty(m); back[order] = r; out[ok] = back
    return out
