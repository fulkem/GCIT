from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def sample_rank_pairs(abs_origin, abs_future, n_bins, margin, n_pairs, rng):
    a = np.asarray(abs_origin, float)
    f = np.asarray(abs_future, float)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a), int)
    ranks[order] = np.arange(len(a))
    bins = np.minimum((ranks * n_bins) // max(len(a), 1), n_bins - 1)
    I, J, Y = [], [], []
    per = max(1, int(np.ceil(n_pairs / n_bins)))
    for b in range(n_bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) < 2:
            continue
        made = 0
        tries = 0
        cap = max(per * 30, 100)
        while made < per and tries < cap:
            i, j = rng.choice(idx, size=2, replace=False)
            tries += 1
            diff = f[i] - f[j]
            if abs(diff) < margin:
                continue
            I.append(int(i))
            J.append(int(j))
            Y.append(1.0 if diff > 0 else -1.0)
            made += 1
    if not I:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int64),
            np.empty(0, np.float32),
        )
    if len(I) > n_pairs:
        keep = rng.choice(len(I), size=n_pairs, replace=False)
        I = np.asarray(I)[keep]
        J = np.asarray(J)[keep]
        Y = np.asarray(Y)[keep]
    return np.asarray(I, np.int64), np.asarray(J, np.int64), np.asarray(Y, np.float32)


def gcit_loss(
    z_signed,
    z_future,
    innovation_hat,
    innovation_target,
    abs_score,
    abs_hat,
    pairs,
    innovation_weight,
    rank_weight,
    consistency_weight=0.25,
    huber_delta=1.0,
):
    state = F.huber_loss(z_signed, z_future, delta=huber_delta)
    innov = F.huber_loss(innovation_hat, innovation_target, delta=huber_delta)
    consist = F.huber_loss(z_signed.abs(), abs_hat, delta=huber_delta)
    i, j, y = pairs
    if rank_weight <= 0 or i.numel() == 0:
        rank = state.new_zeros(())
    else:
        # Use the unclamped magnitude score. Clamping at zero creates avoidable ties.
        rank = F.softplus(-y * (abs_score[i] - abs_score[j])).mean()
    total = (
        state
        + float(innovation_weight) * innov
        + float(consistency_weight) * consist
        + float(rank_weight) * rank
    )
    return total, state.detach(), innov.detach(), consist.detach(), rank.detach()
