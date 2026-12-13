#!/usr/bin/env python3
"""Results-only verification helper; not an original evaluator or training program.

Checks stored seed-level effects/tests, BH adjustments, baseline maxima and
edge-error arithmetic. It neither reconstructs gene-level predictions nor reruns
permutation/bootstrap draws. Requires NumPy, pandas and SciPy.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import itertools
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'gcit_eval_v1'), str(HERE / 'gcit_v3/src')]
from paired_stats import paired_signflip
from kras_gcit.metrics import bh_fdr

KEY = ['cell_line', 'target_time_h', 'q', 'task']
MODES = ['piecewise', 'source_trajectory']
TARGETS = ['HCT116', 'LS174T', 'SW480']
VARIANTS = ['real', 'rewired', 'nograph']
CONTRASTS = ['real>rewired', 'real>nograph', 'rewired>nograph']
LEVELS = [TARGETS, [24, 48, 72], [.1, .2, .25, .3, .5], ['onset', 'transient']]

def need(condition, message):
    if not condition:
        raise ValueError(message)

def same(a, b, label):
    need(np.allclose(a, b, rtol=1e-9, atol=1e-10, equal_nan=True), label)

def grid(frame, keys, levels):
    actual = list(frame[keys].itertuples(index=False, name=None))
    expected = set(itertools.product(*levels))
    need(len(actual) == len(expected) and set(actual) == expected, f'Incomplete or duplicate grid: {keys}')

def aligned(a, b, keys):
    c = a.merge(b, on=keys, validate='one_to_one', suffixes=('_stored', '_computed'))
    need(len(c) == len(a) == len(b), f'Incomplete join: {keys}')
    return c

def check_bh(frame, groups, p, q):
    for _, part in frame.groupby(groups):
        same(part[q], bh_fdr(part[p].to_numpy(float)), f'BH adjustment: {q}')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='Extracted aggregate-results dataset root')
    root = ap.parse_args().root
    manifest = pd.read_csv(HERE / 'provenance/original_evaluation_manifest.tsv', sep='\t')
    need(len(manifest) == 110 and manifest.file.is_unique, 'Original evaluation manifest')
    omitted = {'results/fresh_evaluation_v2/audit/EXTRA_AUDIT_PASS'} | {
        f'results/fresh_evaluation_v2/temporal/{mode}/{target}/evolution/gene_transition_timing.tsv.gz'
        for mode in MODES for target in TARGETS
    }
    missing = set()
    for row in manifest.itertuples(index=False):
        path = root / row.file
        if not path.is_file():
            missing.add(row.file)
            continue
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        need(digest == row.sha256 and path.stat().st_size == row.bytes,
             f'Original evaluator file mismatch: {row.file}')
    need(missing == omitted, 'Unexpected original evaluation omissions')
    print('PASS 103 original evaluation files; seven documented omissions')
    supp = root / 'results/publication_tables_v1/supplementary'
    def read(name):
        return pd.read_csv(supp / (name + '.tsv'), sep='\t')
    seeds = read('seed_metrics')
    pairs = read('paired_seed_metrics')
    methods = read('matched_methods')
    topo = read('topology_contrasts')
    learn = read('learnability')
    added = read('added_value')
    panel = read('baseline_comparisons')
    seed_keys = KEY + ['variant', 'seed']
    method_keys = KEY + ['variant']
    graph_keys = ['mode'] + KEY + ['contrast']
    cell_keys = ['mode'] + KEY
    grid(seeds, ['mode'] + seed_keys, [MODES] + LEVELS + [VARIANTS, range(12)])
    grid(pairs, seed_keys, LEVELS + [VARIANTS, range(12)])
    grid(methods, method_keys, LEVELS + [VARIANTS])
    grid(topo, graph_keys, [MODES] + LEVELS + [CONTRASTS])
    grid(learn, cell_keys, [MODES] + LEVELS)
    grid(added, cell_keys, [MODES] + LEVELS)
    for frame in [methods, topo, learn, added]:
        need((frame.family == np.where(frame.cell_line == 'HCT116', 'development', 'historical_targets')).all(), 'Wrong context family')
    for mode, col in [('piecewise', 'conditional_auroc_pw'), ('source_trajectory', 'conditional_auroc_st')]:
        j = aligned(pairs, seeds[seeds['mode'] == mode][seed_keys + ['conditional_auroc']], seed_keys)
        same(j[col], j.conditional_auroc, 'Paired seed alignment')
    same(pairs.difference_st_minus_pw, pairs.conditional_auroc_st - pairs.conditional_auroc_pw, 'PW–ST seed differences')
    rows = []
    for key, g in pairs.groupby(method_keys):
        effect, p = paired_signflip(g.sort_values('seed').difference_st_minus_pw.to_numpy(), two_sided=True)
        rows.append((*key, effect, p))
    j = aligned(methods, pd.DataFrame(rows, columns=method_keys+['effect','p']), method_keys)
    same(j.mean_paired_diff, j.effect, 'PW–ST paired effects')
    same(j.p_two_sided, j.p, 'PW–ST exact tests')
    check_bh(methods, ['family','variant'], 'p_two_sided', 'bh_q')
    rows = []
    for key, g in seeds.groupby(cell_keys):
        pvt = g.pivot(index='seed', columns='variant', values='conditional_auroc').sort_index()
        for contrast in CONTRASTS:
            a,b = contrast.split('>')
            effect,p = paired_signflip((pvt[a]-pvt[b]).to_numpy(), two_sided=False)
            rows.append((*key,contrast,effect,p))
    j = aligned(topo, pd.DataFrame(rows,columns=graph_keys+['effect','p']), graph_keys)
    same(j.mean_paired_seed_diff,j.effect,'Graph paired effects')
    same(j.p_exact_signflip,j.p,'Graph exact tests')
    check_bh(topo,['mode','family','contrast'],'p_exact_signflip','bh_q')
    print('PASS 810 exact paired sign-flip tests and paired-effect checks')
    check_bh(learn,['mode','family'],'p','bh_q')
    check_bh(added,['mode','family'],'bootstrap_tail_p_one_sided','bh_q_all90')
    primary = added[added.primary_added_value_cell]
    need(len(primary)==30 and (primary.target_time_h==72).all() and (primary.task=='onset').all(),'Primary cell definition')
    check_bh(primary,['mode','family'],'bootstrap_tail_p_one_sided','bh_q_primary15')
    comps = ['source_mean_future_abs','source_mean_innovation','source_event_rate','log_cpm12','degree_sum','signed_z12','abs_z12_sanity','real_neighbor_mean_abs_z12','ridge_source_features']
    grid(panel,cell_keys+['comparator'],[MODES]+LEVELS+[comps])
    best = panel.groupby(cell_keys).baseline_auc.max().rename('computed_best').reset_index()
    j = aligned(added,best,cell_keys)
    same(j.best_baseline_auc,j.computed_best,'Baseline maxima')
    same(added.gcit_auc-added.best_baseline_auc,added.difference_vs_observed_best,'Baseline differences')
    j = aligned(added,learn[cell_keys+['conditional_auroc']],cell_keys)
    same(j.gcit_auc,j.conditional_auroc,'Ensemble AUROC alignment')
    print('PASS BH adjustments, nine-baseline maxima and score alignment')
    z=pd.read_csv(root/'results/topological_excess_v1/topological_excess.tsv',sep='\t')
    keys=['target','horizon','q','activity_rule','method','variant','layer']
    need(len(z)==3600 and not z.duplicated(keys).any(),'Topological-excess row identity')
    m=z.n_edges; f=z.false_negative_degree; p=z.false_positive_degree; c=z.common_degree
    need((m>0).all(),'Nonpositive layer edge count')
    same(z.missed_edges+z.spurious_edges,z.observed_edge_error,'Edge-error identity')
    same((c*f+f*(f-1)/2)/(2*m-1),z.expected_missed_cm,'CM expected missed')
    same((c*p+p*(p-1)/2)/(2*m-1),z.expected_spurious_cm,'CM expected spurious')
    same(z.expected_missed_cm+z.expected_spurious_cm,z.expected_edge_error_cm,'CM expected total')
    same(z.observed_edge_error/m,z.observed_error_fraction,'Observed error fraction')
    same(z.expected_edge_error_cm/m,z.expected_error_fraction_cm,'Expected error fraction')
    same((z.observed_edge_error-z.expected_edge_error_cm)/m,z.xi_cm,'Xi arithmetic')
    need((z.observed_edge_error<=f+p).all(),'Edge-error degree bound')
    print('PASS 3600 aggregate edge-error arithmetic rows')
    print('DEPOSITED_STATISTICS_PASS (saved-output checks only)')

if __name__=='__main__':
    main()
