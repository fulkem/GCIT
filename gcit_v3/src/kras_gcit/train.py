from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .config import FrozenConfig, HEADLINE_HORIZONS, HEADLINE_Q
from .data import temporal_examples, make_node_features, undirected_message_edges, q_thresholds_for_line
from .baseline import make_baseline, baseline_vector, baseline_to_dict
from .model import MultiGraphGCIT
from .losses import sample_rank_pairs, gcit_loss
from .metrics import eligible_strata, conditional_auc_diagnostics, transition_labels
from .utils import set_seed, atomic_json


@dataclass
class FitResult:
    model: MultiGraphGCIT
    history: pd.DataFrame
    baseline_bank: dict


def _device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def _tensor(x, dev, dtype=torch.float32):
    return torch.as_tensor(x, device=dev, dtype=dtype)


def make_model(n_genes, node_dim, variant, cfg, device):
    return MultiGraphGCIT(
        n_genes,
        node_dim,
        5,
        cfg.hidden_dim,
        cfg.gene_embed_dim,
        cfg.dropout,
        variant,
        cfg.initial_graph_gate_logit,
    ).to(device)


def _messages(graphs, variant, dev):
    if variant == 'nograph':
        return [torch.empty((2, 0), dtype=torch.long, device=dev) for _ in graphs]
    return [_tensor(undirected_message_edges(e), dev, dtype=torch.long) for e in graphs]


def _predict_one(model, x, z0, graphs, origin_h, future_h, baseline_abs, dev):
    b = _tensor(baseline_abs, dev)
    out = model(_tensor(x, dev), graphs, origin_h, future_h - origin_h, b)
    signed = z0 + out['delta_z'].detach().cpu().numpy()
    mag = out['abs_hat'].detach().cpu().numpy()
    score = out['abs_score'].detach().cpu().numpy()
    sign = np.sign(signed)
    sign[sign == 0] = 1.0
    zfinal = sign * mag
    return zfinal, mag, score, out


def evaluate_line(model, obs, line, graphs, degree_matrix, baseline_bank, cfg):
    model.eval()
    dev = next(model.parameters()).device
    msgs = _messages(graphs, model.variant, dev)
    z12 = obs.frame(line, 12)['robust_z'].to_numpy(np.float32)
    abs12 = np.abs(z12)
    rows = []
    thresholds = q_thresholds_for_line(obs, line, HEADLINE_Q, 12)

    with torch.no_grad():
        x = make_node_features(obs, line, 12, degree_matrix)
        preds = {}
        for h in HEADLINE_HORIZONS:
            # Selection uses the unclamped conditional magnitude score.
            preds[h] = _predict_one(
                model, x, z12, msgs, 12, h,
                baseline_vector(baseline_bank, line, abs12, 12, h), dev
            )[2]

    for h in HEADLINE_HORIZONS:
        absf = obs.frame(line, h)['abs_z'].to_numpy(float)
        for q, z0q in thresholds.items():
            for task in ('onset', 'transient'):
                elig, y = transition_labels(abs12, absf, z0q, task)
                aa_full = abs12[elig]
                st_full = eligible_strata(aa_full, cfg.rank_bins)
                score_full = preds[h][elig] if task == 'onset' else -preds[h][elig]
                # Selection uses the same union-of-REAL-scaffolds gene universe as
                # confirmatory evaluation, avoiding a train/evaluation support mismatch.
                umask = np.any(np.asarray(degree_matrix) > 0, axis=1)[elig]
                y_eval = y[umask]
                aa = aa_full[umask]
                st = st_full[umask]
                score = score_full[umask]
                if (y_eval == 1).sum() < cfg.min_class or (y_eval == 0).sum() < cfg.min_class:
                    auc = np.nan
                else:
                    auc, _, _, _, _ = conditional_auc_diagnostics(
                        y_eval, score, aa, strata=st, n_bins=cfg.rank_bins
                    )
                rows.append({
                    'cell_line': line,
                    'target_time_h': h,
                    'q': q,
                    'task': task,
                    'conditional_auroc': auc,
                })

    d = pd.DataFrame(rows)
    return d, float(d.conditional_auroc.mean(skipna=True))


def fit_model(
    obs,
    train_lines,
    graphs,
    degree_matrix,
    variant,
    innovation_weight,
    rank_weight,
    seed,
    cfg,
    epochs=None,
    device='auto',
    validation_line=None,
    baseline_mode='piecewise',
):
    set_seed(seed)
    dev = _device(device)
    node_dim = 3 + degree_matrix.shape[1]
    model = make_model(len(obs.genes), node_dim, variant, cfg, dev)
    msgs = _messages(graphs, variant, dev)
    baseline = make_baseline(obs, train_lines, baseline_mode, cfg.baseline_bins)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    examples = []
    for line in train_lines:
        examples.extend(temporal_examples(obs, line, degree_matrix))

    n_epochs = int(epochs or cfg.max_epochs)
    rng = np.random.default_rng(seed + 7919)
    hist = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        order = rng.permutation(len(examples))
        vals, svals, ivals, cvals, rvals, pcs = [], [], [], [], [], []
        scales, ggates, rgates = [], [], []

        for k in order:
            ex = examples[int(k)]
            x = _tensor(ex['x'], dev)
            zo = _tensor(ex['z_origin'], dev)
            zf = _tensor(ex['z_future'], dev)
            bnp = baseline_vector(
                baseline, ex['line'], ex['abs_origin'], ex['origin_h'], ex['future_h']
            )
            bt = _tensor(bnp, dev)
            innov_target = _tensor(ex['abs_future'] - bnp, dev)

            out = model(x, msgs, ex['origin_h'], ex['delta_h'], bt)
            zsigned = zo + out['delta_z']

            i, j, y = sample_rank_pairs(
                ex['abs_origin'],
                ex['abs_future'],
                cfg.rank_bins,
                cfg.rank_margin,
                cfg.rank_pairs_per_transition,
                rng,
            )
            pcs.append(len(i))
            pairs = (
                _tensor(i, dev, dtype=torch.long),
                _tensor(j, dev, dtype=torch.long),
                _tensor(y, dev),
            )

            loss, ls, li, lc, lr = gcit_loss(
                zsigned,
                zf,
                out['innovation'],
                innov_target,
                out['abs_score'],
                out['abs_hat'],
                pairs,
                innovation_weight,
                rank_weight,
                cfg.consistency_weight,
                cfg.huber_delta,
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            vals.append(float(loss.detach()))
            svals.append(float(ls))
            ivals.append(float(li))
            cvals.append(float(lc))
            rvals.append(float(lr))
            scales.append(float(out['graph_scale'].detach()))
            if model.variant != 'nograph':
                ggates.append(float(out['graph_gate'].detach().mean()))
                if out['relation_use_gates']:
                    rgates.append(float(torch.cat(out['relation_use_gates'], dim=1).detach().mean()))

        row = {
            'epoch': epoch,
            'train_loss': np.mean(vals),
            'state_loss': np.mean(svals),
            'innovation_loss': np.mean(ivals),
            'consistency_loss': np.mean(cvals),
            'rank_loss': np.mean(rvals),
            'rank_pairs_total': int(np.sum(pcs)),
            'graph_scale': float(np.mean(scales)),
            'graph_gate_mean': float(np.mean(ggates)) if ggates else 0.0,
            'relation_use_gate_mean': float(np.mean(rgates)) if rgates else 0.0,
        }

        if validation_line and (
            epoch % cfg.eval_every == 0 or epoch == 1 or epoch == n_epochs
        ):
            _, m = evaluate_line(
                model, obs, validation_line, graphs, degree_matrix, baseline, cfg
            )
            row['val_mean_conditional_auroc'] = m
        hist.append(row)

    return FitResult(model, pd.DataFrame(hist), baseline)


def save_checkpoint(path, fit, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bd = baseline_to_dict(fit.baseline_bank)
    # Piecewise checkpoints keep the original layout; source-trajectory ones
    # record the mode and source lines (the vectors are recomputed from data).
    meta = {**meta, 'baseline_bank': bd['bank'] if bd['mode'] == 'piecewise' else bd,
            'baseline_mode': bd['mode']}
    torch.save({'state_dict': fit.model.state_dict(), 'meta': meta}, path)
    atomic_json(path.with_suffix('.json'), meta)


def predict_target(model, obs, line, graphs, degree_matrix, baseline_bank, horizons=(24, 48, 72)):
    dev = next(model.parameters()).device
    model.eval()
    msgs = _messages(graphs, model.variant, dev)
    z12 = obs.frame(line, 12)['robust_z'].to_numpy(np.float32)
    abs12 = np.abs(z12)
    x = make_node_features(obs, line, 12, degree_matrix)
    rows = []

    with torch.no_grad():
        for h in horizons:
            z, mag, score, out = _predict_one(
                model, x, z12, msgs, 12, h,
                baseline_vector(baseline_bank, line, abs12, 12, h), dev
            )
            rows.append(pd.DataFrame({
                'cell_line': line,
                'target_time_h': h,
                'gene': obs.genes,
                'z_pred': z,
                'abs_z_pred': mag,
                'abs_score_pred': score,
                'innovation_pred': out['innovation'].detach().cpu().numpy(),
            }))
    return pd.concat(rows, ignore_index=True)
