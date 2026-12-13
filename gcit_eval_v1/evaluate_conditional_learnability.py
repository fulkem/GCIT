#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from kras_gcit.config import CELL_LINES, HEADLINE_HORIZONS, HEADLINE_Q, FrozenConfig
from kras_gcit.data import load_observed, load_manifest, load_graph_full_universe, degree_from_edges
from kras_gcit.eval_utils import mean_score, union_mask, cell_arrays, conditional_auc_for_mask, require_confirmatory_predictions_complete
from kras_gcit.metrics import permutation_label_matrix, stratified_auc_many, bh_fdr, residualize_within_strata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions-root', required=True)
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--variant', choices=['real','rewired','nograph'], default='real')
    ap.add_argument('--targets', nargs='+', required=True, choices=CELL_LINES)
    ap.add_argument('--permutations', type=int, default=4999)
    ap.add_argument('--seed', type=int, default=20260926)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    require_confirmatory_predictions_complete(a.predictions_root, a.targets)

    cfg = FrozenConfig()
    obs = load_observed(a.observed_gene_table)
    rows = load_manifest(a.processed_manifest)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)

    cells = []
    scaffold_rows = []

    for target in a.targets:
        umask = union_mask(rows, obs, target)
        scaffold_masks = {}
        for inter in ('STRING','HIPPIE','BioGRID','OmniPath','IntAct'):
            e,_ = load_graph_full_universe(rows, target, inter, obs.genes)
            scaffold_masks[inter] = degree_from_edges(len(obs.genes), e) > 0

        score_cache = {
            h: mean_score(a.predictions_root, target, a.variant, h, column='abs_score_pred')[1]
            for h in HEADLINE_HORIZONS
        }

        for h in HEADLINE_HORIZONS:
            for q in HEADLINE_Q:
                for task in ('onset','transient'):
                    _, _, _, elig, y_full, aa_full, st_full = cell_arrays(
                        obs, target, h, q, task, cfg
                    )
                    orient = 1.0 if task == 'onset' else -1.0
                    score_full = orient * score_cache[h][elig]
                    m = umask[elig]
                    y = y_full[m]
                    aa = aa_full[m]
                    st = st_full[m]
                    score = score_full[m]

                    if (y == 1).sum() < cfg.min_class or (y == 0).sum() < cfg.min_class:
                        auc = np.nan; used = pairs = 0; p = np.nan
                    else:
                        auc, residual, used, pairs = conditional_auc_for_mask(
                            y_full, score_full, aa_full, st_full, m, cfg
                        )
                        # Synchronized label permutations are generated on the full eligible
                        # universe, then subset to the declared union-of-scaffolds universe.
                        yperm_full = permutation_label_matrix(y_full, st_full, a.permutations, rng)
                        null = stratified_auc_many(yperm_full[:, m], residual, st)
                        ok = np.isfinite(null)
                        p = float((1 + np.sum(null[ok] >= auc)) / (ok.sum() + 1)) if np.isfinite(auc) and ok.any() else np.nan

                    cells.append({
                        'cell_line': target,
                        'target_time_h': h,
                        'q': q,
                        'task': task,
                        'variant': a.variant,
                        'conditional_auroc': auc,
                        'effect_vs_chance': auc - 0.5 if np.isfinite(auc) else np.nan,
                        'n_pos': int((y == 1).sum()),
                        'n_neg': int((y == 0).sum()),
                        'n_strata_used': int(used),
                        'comparable_pairs': int(pairs),
                        'p': p,
                        'primary_gene_universe': 'union_real_scaffolds',
                    })

                    # Per-interactome subsets are descriptive robustness only; they are not
                    # treated as independent biological replicates and do not enter the gate.
                    for inter, sm in scaffold_masks.items():
                        mm = sm[elig]
                        a_scaf, _, u_scaf, p_scaf = conditional_auc_for_mask(
                            y_full, score_full, aa_full, st_full, mm, cfg
                        )
                        scaffold_rows.append({
                            'cell_line': target,
                            'target_time_h': h,
                            'q': q,
                            'task': task,
                            'variant': a.variant,
                            'interactome': inter,
                            'conditional_auroc': a_scaf,
                            'n_genes': int(mm.sum()),
                            'n_strata_used': int(u_scaf),
                            'comparable_pairs': int(p_scaf),
                            'inferential_role': 'descriptive_only',
                        })

    c = pd.DataFrame(cells)
    expected = len(a.targets) * len(HEADLINE_HORIZONS) * len(HEADLINE_Q) * 2
    if len(c) != expected:
        raise RuntimeError(f'expected {expected} biological cells, got {len(c)}')
    c['bh_q'] = bh_fdr(c['p'].to_numpy(float))
    c['learnable'] = (c.effect_vs_chance > 0) & (c.bh_q <= 0.05)

    pd.DataFrame(scaffold_rows).to_csv(out/'scaffold_metrics_descriptive.tsv', sep='\t', index=False)
    c.to_csv(out/'cell_metrics.tsv', sep='\t', index=False)
    print(c.to_string(index=False))


if __name__ == '__main__':
    main()
