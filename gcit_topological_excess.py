#!/usr/bin/env python3
"""Secondary, outcome-blind protocol addendum: edge-state error on fixed REAL layers.
Run only after the full evaluation and 216-fit audit pass. Does not train models.
Configuration-model expectations count multiedges and loops with multiplicity.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def edge_diagnostic(edges, truth, pred, degree=None):
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    edges = np.asarray(edges)
    n = len(truth)
    if truth.ndim != 1 or pred.shape != truth.shape or edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError('invalid dimensions')
    u, v = edges
    m = len(u)
    if m == 0:
        raise ValueError('empty graph')
    if np.any(u == v) or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError('invalid simple graph')
    if degree is None:
        degree = np.bincount(edges.ravel(), minlength=n)
    c = truth & pred
    fn = truth & ~pred
    fp = ~truth & pred
    def count_between(a, b):
        return int(np.sum((a[u] & b[v]) | (b[u] & a[v])))
    def count_inside(a):
        return int(np.sum(a[u] & a[v]))
    missed = count_between(fn, c) + count_inside(fn)
    spurious = count_between(fp, c) + count_inside(fp)
    observed = missed + spurious
    if observed != int(np.sum((truth[u] & truth[v]) != (pred[u] & pred[v]))):
        raise RuntimeError('edge error decomposition failed')
    dc, dn, dp = (int(degree[x].sum()) for x in (c, fn, fp))
    den = 2*m - 1
    exp_missed = (dc*dn + dn*(dn-1)/2)/den
    exp_spurious = (dc*dp + dp*(dp-1)/2)/den
    expected = exp_missed + exp_spurious
    return dict(n_edges=m, common_active_nodes=int(c.sum()), false_negative_nodes=int(fn.sum()),
                false_positive_nodes=int(fp.sum()), common_degree=dc, false_negative_degree=dn,
                false_positive_degree=dp, missed_edges=missed, spurious_edges=spurious,
                observed_edge_error=observed, expected_missed_cm=exp_missed,
                expected_spurious_cm=exp_spurious, expected_edge_error_cm=expected,
                observed_error_fraction=observed/m, expected_error_fraction_cm=expected/m,
                xi_cm=(observed-expected)/m)


def main():
    from audit import audit
    from kras_gcit.config import CELL_LINES, INTERACTOMES, HEADLINE_Q, TRAJECTORY_HORIZONS
    from kras_gcit.data import load_observed, load_manifest, load_graph_full_universe, q_thresholds_for_line
    from kras_gcit.eval_utils import mean_score, source_only_active_k, topk_mask
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--prepared', required=True, type=Path)
    p.add_argument('--evaluation', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if not (a.evaluation/'audit/EXTRA_AUDIT_PASS').is_file():
        raise RuntimeError('Enhanced audit stamp missing')
    if a.out.exists():
        raise FileExistsError(a.out)
    audit(a.root)
    tasks = pd.read_csv(a.root/'tasks.tsv', sep='\t')
    rows = []
    for t in CELL_LINES:
        d = a.prepared/t
        for col, file in [('obs','observed.tsv.gz'),('manifest','manifest.json')]:
            if {Path(x).resolve() for x in tasks.loc[tasks.target == t, col]} != {(d/file).resolve()}:
                raise RuntimeError('Prepared input differs from training')
        obs = load_observed(d/'observed.tsv.gz')
        manifest = load_manifest(d/'manifest.json')
        graphs = {r:load_graph_full_universe(manifest,t,r,obs.genes)[0] for r in INTERACTOMES}
        degrees = {r:np.bincount(e.ravel(),minlength=len(obs.genes)) for r,e in graphs.items()}
        umask = np.any(np.stack([x>0 for x in degrees.values()]),axis=0)
        sources = [x for x in CELL_LINES if x != t]
        origin = obs.frame(t,12).abs_z.to_numpy(float)
        thresholds = q_thresholds_for_line(obs,t,HEADLINE_Q,12)
        for h in TRAJECTORY_HORIZONS:
            actual = obs.frame(t,h).abs_z.to_numpy(float)
            source = np.mean([obs.frame(s,h).abs_z.to_numpy(float) for s in sources],axis=0)
            preds = [('persistence_12h','reference',origin,origin),('source_mean_future_abs','reference',source,source)]
            for mode in ('piecewise','source_trajectory'):
                for variant in ('real','rewired','nograph'):
                    predroot = a.root/mode/'runs'
                    g,x = mean_score(predroot,t,variant,h,column='abs_z_pred')
                    g2,s = mean_score(predroot,t,variant,h,column='abs_score_pred')
                    if list(g)!=list(obs.genes) or list(g2)!=list(obs.genes) or not np.isfinite(x).all() or not np.isfinite(s).all():
                        raise RuntimeError('prediction alignment/finite check failed')
                    preds.append((mode,variant,x,s))
            for q,thr in thresholds.items():
                truth = actual>=thr
                k = source_only_active_k(obs,manifest,t,h,q,umask)
                for method,variant,x,s in preds:
                    for rule in ('fixed_threshold','source_prevalence_topk'):
                        pred = x>=thr if rule=='fixed_threshold' or method=='persistence_12h' else topk_mask(s,umask,k)
                        for layer,e in graphs.items():
                            rows.append(dict(target=t,horizon=h,q=q,threshold=thr,activity_rule=rule,
                                method=method,variant=variant,layer=layer,source_only_k=k,
                                **edge_diagnostic(e,truth,pred,degrees[layer])))
        print('PASS',t,flush=True)
    expected_rows=len(CELL_LINES)*len(TRAJECTORY_HORIZONS)*len(HEADLINE_Q)*8*2*len(INTERACTOMES)
    if len(rows)!=expected_rows:
        raise RuntimeError('incomplete diagnostic grid')
    a.out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(a.out/'topological_excess.tsv',sep='\t',index=False)
    (a.out/'protocol.json').write_text(json.dumps(dict(rows=len(rows),
        status='secondary diagnostic; no significance or causal inference',
        null='uniform stub-pairing multigraph, loops and multiplicities counted',
        sign='positive Xi means more observed edge errors than expected conditional on degree and node calls',
        scoring='12-seed mean, all five REAL layers, both existing activity rules; 3 horizons; all frozen thresholds; persistence and source-mean references'),indent=2)+'\n')
    print('TOPOLOGICAL_EXCESS_PASS',len(rows))

if __name__=='__main__':
    main()
