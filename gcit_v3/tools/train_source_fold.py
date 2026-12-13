#!/usr/bin/env python
from __future__ import annotations
import argparse
import shutil
import numpy as np
from pathlib import Path

from common import load_cfg, multigraph_for_variant
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.train import fit_model
from kras_gcit.utils import atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--train-line', required=True)
    ap.add_argument('--val-line', required=True)
    ap.add_argument('--variant', choices=['real', 'rewired', 'nograph'], required=True)
    ap.add_argument('--innovation-weight', type=float, required=True)
    ap.add_argument('--rank-weight', type=float, required=True)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--rewired-root')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--config')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # A partial directory is resumable: rerun the task from scratch and atomically
    # replace final artifacts. Never fail merely because the directory exists.
    for stale in ('history.tsv.tmp', 'meta.json.tmp'):
        p = out / stale
        if p.exists():
            p.unlink()

    obs = load_observed(a.observed_gene_table)
    rows = load_manifest(a.processed_manifest)

    g, d, meta = multigraph_for_variant(
        rows, obs, a.train_line, a.variant, a.seed, a.rewired_root, 'selection'
    )
    gv, dv, _ = multigraph_for_variant(
        rows, obs, a.val_line, a.variant, a.seed, a.rewired_root, 'selection'
    )
    if d.shape != dv.shape or not np.array_equal(d, dv):
        raise SystemExit('degree matrices differ between source lines')
    for x, y in zip(g, gv):
        if x.shape != y.shape or not np.array_equal(x, y):
            raise SystemExit('graph differs between source lines')

    fit = fit_model(
        obs,
        [a.train_line],
        g,
        d,
        a.variant,
        a.innovation_weight,
        a.rank_weight,
        a.seed,
        cfg,
        device=a.device,
        validation_line=a.val_line,
    )

    tmp = out / 'history.tsv.tmp'
    fit.history.to_csv(tmp, sep='\t', index=False)
    tmp.replace(out / 'history.tsv')

    atomic_json(out / 'meta.json', {
        'train_line': a.train_line,
        'val_line': a.val_line,
        'variant': a.variant,
        'innovation_weight': a.innovation_weight,
        'rank_weight': a.rank_weight,
        'seed': a.seed,
        'frozen_config': cfg.to_dict(),
        'graphs': meta,
    })


if __name__ == '__main__':
    main()
