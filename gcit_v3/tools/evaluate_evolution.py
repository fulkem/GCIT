#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, INTERACTOMES, TRAJECTORY_HORIZONS, HEADLINE_Q, TRAJECTORY_ACTIVITY_RULES
from kras_gcit.data import load_observed, load_manifest, load_graph_full_universe, q_thresholds_for_line
from kras_gcit.eval_utils import (
    mean_score,
    union_mask,
    require_confirmatory_predictions_complete,
    source_only_active_k,
    topk_mask,
)

TIMES = (12,) + tuple(TRAJECTORY_HORIZONS)
INTERVALS = tuple(zip(TIMES[:-1], TIMES[1:]))
REFERENCES = ('gcit', 'persistence_12h', 'source_mean_future_abs')


def safe_div(a, b):
    return float(a / b) if b else np.nan


def transition_stats(prev_true, next_true, prev_pred, next_pred):
    true_on = (~prev_true) & next_true
    pred_on = (~prev_pred) & next_pred
    true_off = prev_true & (~next_true)
    pred_off = prev_pred & (~next_pred)

    def prf(t, p):
        tp = int(np.sum(t & p)); fp = int(np.sum((~t) & p)); fn = int(np.sum(t & (~p)))
        return {
            'tp': tp, 'fp': fp, 'fn': fn,
            'precision': safe_div(tp, tp + fp),
            'recall': safe_div(tp, tp + fn),
            'f1': safe_div(2 * tp, 2 * tp + fp + fn),
        }

    on = prf(true_on, pred_on); off = prf(true_off, pred_off)
    inter = int(np.sum(next_true & next_pred)); union = int(np.sum(next_true | next_pred))
    return {
        'true_onset': int(true_on.sum()), 'pred_onset': int(pred_on.sum()),
        'onset_precision': on['precision'], 'onset_recall': on['recall'], 'onset_f1': on['f1'],
        'true_deactivation': int(true_off.sum()), 'pred_deactivation': int(pred_off.sum()),
        'deactivation_precision': off['precision'], 'deactivation_recall': off['recall'], 'deactivation_f1': off['f1'],
        'next_state_jaccard': safe_div(inter, union),
        'next_state_true_active': int(next_true.sum()), 'next_state_pred_active': int(next_pred.sum()),
    }


def first_transition_time(states, kind):
    out = np.full(states.shape[0], np.nan)
    for j, (_, t1) in enumerate(INTERVALS):
        if kind == 'onset':
            hit = (~states[:, j]) & states[:, j + 1]
        else:
            hit = states[:, j] & (~states[:, j + 1])
        out[np.isnan(out) & hit] = float(t1)
    return out


def _state_bundle(obs, rows, predictions_root, target, variant, q, threshold, umask):
    """Observed and predicted/reference states under both frozen calling rules."""
    sources = [x for x in obs.by_line if x != target]
    obs_abs = {t: obs.frame(target, t)['abs_z'].to_numpy(float) for t in TIMES}
    gcit_abs = {12: obs_abs[12]}
    gcit_score = {12: obs_abs[12]}
    for h in TRAJECTORY_HORIZONS:
        gcit_abs[h] = mean_score(predictions_root, target, variant, h, column='abs_z_pred')[1]
        gcit_score[h] = mean_score(predictions_root, target, variant, h, column='abs_score_pred')[1]
    source_mean = {12: obs_abs[12]}
    for h in TRAJECTORY_HORIZONS:
        source_mean[h] = np.mean(np.stack([obs.frame(s, h)['abs_z'].to_numpy(float) for s in sources]), axis=0)

    truth = np.column_stack([obs_abs[t] >= threshold for t in TIMES])
    result = {}
    source_k = {t: source_only_active_k(obs, rows, target, t, q, umask) for t in TIMES}

    # Rule 1: historical fixed target threshold, kept for continuity with the q-based analysis.
    fixed = {
        'gcit': np.column_stack([obs_abs[12] >= threshold] + [gcit_abs[h] >= threshold for h in TRAJECTORY_HORIZONS]),
        'persistence_12h': np.column_stack([obs_abs[12] >= threshold for _ in TIMES]),
        'source_mean_future_abs': np.column_stack([obs_abs[12] >= threshold] + [source_mean[h] >= threshold for h in TRAJECTORY_HORIZONS]),
    }
    result['fixed_threshold'] = fixed

    # Rule 2: target future outcomes never set k. The two source lines determine the
    # active prevalence at each future time; scores only rank target genes within the
    # frozen REAL-scaffold union. The observed target 12 h state remains the known origin.
    origin = obs_abs[12] >= threshold
    topk = {'gcit': [origin], 'persistence_12h': [origin], 'source_mean_future_abs': [origin]}
    for h in TRAJECTORY_HORIZONS:
        k = source_k[h]
        topk['gcit'].append(topk_mask(gcit_score[h], umask, k))
        topk['persistence_12h'].append(origin.copy())
        topk['source_mean_future_abs'].append(topk_mask(source_mean[h], umask, k))
    result['source_prevalence_topk'] = {name: np.column_stack(states) for name, states in topk.items()}
    return truth, result, source_k


def main():
    ap = argparse.ArgumentParser(description='Evaluate the full reconstructed active-network trajectory 12→24→48→72 h with frozen references.')
    ap.add_argument('--predictions-root', required=True)
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--variant', choices=['real', 'rewired', 'nograph'], default='real')
    ap.add_argument('--targets', nargs='+', required=True, choices=CELL_LINES)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=False)
    obs = load_observed(a.observed_gene_table); rows = load_manifest(a.processed_manifest)
    gene_rows = []; edge_rows = []; timing_rows = []; prevalence_rows = []

    for target in a.targets:
        umask = union_mask(rows, obs, target)
        thresholds = q_thresholds_for_line(obs, target, HEADLINE_Q, 12)

        for q, thr in thresholds.items():
            truth, bundles, source_k = _state_bundle(obs, rows, a.predictions_root, target, a.variant, q, thr, umask)
            for t in TIMES:
                prevalence_rows.append({
                    'cell_line': target, 'q': q, 'time_h': t,
                    'source_only_k': int(source_k[t]),
                    'target_union_n': int(umask.sum()),
                    'source_only_fraction_implied': safe_div(source_k[t], int(umask.sum())),
                    'target_observed_active_count_descriptive_only': int(np.sum(truth[:, TIMES.index(t)] & umask)),
                })

            for activity_rule in TRAJECTORY_ACTIVITY_RULES:
                pred_by_ref = bundles[activity_rule]
                for reference in REFERENCES:
                    pred_state = pred_by_ref[reference]

                    for j, (t0, t1) in enumerate(INTERVALS):
                        m = umask
                        stats = transition_stats(truth[m, j], truth[m, j + 1], pred_state[m, j], pred_state[m, j + 1])
                        gene_rows.append({
                            'cell_line': target, 'variant': a.variant, 'reference': reference,
                            'activity_rule': activity_rule, 'q': q, 'from_h': t0, 'to_h': t1,
                            'source_only_k_to_h': int(source_k[t1]), **stats, 'n_genes': int(m.sum())
                        })

                    for kind in ('onset', 'deactivation'):
                        ot = first_transition_time(truth, kind)
                        pt = first_transition_time(pred_state, kind)
                        for i, g in enumerate(obs.genes):
                            if not umask[i]:
                                continue
                            timing_rows.append({
                                'cell_line': target, 'variant': a.variant, 'reference': reference,
                                'activity_rule': activity_rule, 'q': q, 'gene': g, 'transition': kind,
                                'observed_time_h': ot[i], 'predicted_time_h': pt[i],
                                'exact': bool(np.isfinite(ot[i]) and np.isfinite(pt[i]) and ot[i] == pt[i]),
                                'missed': bool(np.isfinite(ot[i]) and not np.isfinite(pt[i])),
                                'spurious': bool(not np.isfinite(ot[i]) and np.isfinite(pt[i])),
                                'timing_error_h': abs(pt[i] - ot[i]) if np.isfinite(ot[i]) and np.isfinite(pt[i]) else np.nan,
                            })

                    for inter in INTERACTOMES:
                        e, _ = load_graph_full_universe(rows, target, inter, obs.genes); u, v = e
                        oedge = np.column_stack([truth[u, j] & truth[v, j] for j in range(len(TIMES))])
                        pedge = np.column_stack([pred_state[u, j] & pred_state[v, j] for j in range(len(TIMES))])
                        for j, (t0, t1) in enumerate(INTERVALS):
                            stats = transition_stats(oedge[:, j], oedge[:, j + 1], pedge[:, j], pedge[:, j + 1])
                            edge_rows.append({
                                'cell_line': target, 'interactome': inter, 'variant': a.variant,
                                'reference': reference, 'activity_rule': activity_rule,
                                'q': q, 'from_h': t0, 'to_h': t1,
                                'source_only_k_to_h': int(source_k[t1]), **stats, 'n_edges': int(e.shape[1])
                            })

    pd.DataFrame(gene_rows).to_csv(out / 'gene_transition_accuracy.tsv', sep='\t', index=False)
    pd.DataFrame(edge_rows).to_csv(out / 'edge_transition_accuracy.tsv', sep='\t', index=False)
    pd.DataFrame(timing_rows).to_csv(out / 'gene_transition_timing.tsv.gz', sep='\t', index=False, compression='gzip')
    pd.DataFrame(prevalence_rows).to_csv(out / 'source_only_activity_prevalence.tsv', sep='\t', index=False)
    print(f'wrote {len(gene_rows)} gene-transition rows, {len(edge_rows)} edge-transition rows, {len(timing_rows)} timing rows')


if __name__ == '__main__':
    main()
