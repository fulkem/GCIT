#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from common import load_cfg, multigraph_for_variant, sources_for_target
from kras_gcit.data import load_observed, load_manifest
from kras_gcit.train import fit_model, save_checkpoint, predict_target
from kras_gcit.utils import atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observed-gene-table', required=True)
    ap.add_argument('--processed-manifest', required=True)
    ap.add_argument('--selection', required=True)
    ap.add_argument('--target-line', required=True)
    ap.add_argument('--variant', choices=['real', 'rewired', 'nograph'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rewired-root')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--config')
    ap.add_argument('--out', required=True)
    ap.add_argument('--baseline-mode', choices=['piecewise', 'source_trajectory'],
                    default='piecewise',
                    help='piecewise = original GCIT; source_trajectory = gene-specific '
                         'leave-one-source-out baseline (revision v3). The selected '
                         'recipe/epochs are reused unchanged; no target-dependent tuning.')
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(a.config)
    obs = load_observed(a.observed_gene_table)
    rows = load_manifest(a.processed_manifest)

    sel = pd.read_csv(a.selection, sep='\t')
    s = sel[(sel.target_line == a.target_line) & (sel.variant == a.variant)]
    if len(s) != 1:
        raise SystemExit('selection row missing/duplicated')

    selection_row = s.iloc[0].to_dict()
    iw = float(s.iloc[0].innovation_weight)
    rw = float(s.iloc[0].rank_weight)
    epochs = int(s.iloc[0].epoch)

    # Architecture-screen selections carry the exact config used for this
    # target/variant. Fail closed if the caller supplies a different config.
    selected_config = selection_row.get('config_path')
    if selected_config is not None and pd.notna(selected_config):
        if not a.config:
            raise SystemExit('selection specifies config_path but --config was not supplied')
        if Path(str(selected_config)).resolve() != Path(str(a.config)).resolve():
            raise SystemExit(
                f'config mismatch: selection={selected_config} caller={a.config}'
            )
    if 'hidden_dim' in selection_row and pd.notna(selection_row['hidden_dim']):
        if int(selection_row['hidden_dim']) != int(cfg.hidden_dim):
            raise SystemExit('hidden_dim mismatch between selection and loaded config')
    if 'gene_embed_dim' in selection_row and pd.notna(selection_row['gene_embed_dim']):
        if int(selection_row['gene_embed_dim']) != int(cfg.gene_embed_dim):
            raise SystemExit('gene_embed_dim mismatch between selection and loaded config')

    src = sources_for_target(a.target_line)

    bundles = [
        multigraph_for_variant(rows, obs, line, a.variant, a.seed, a.rewired_root, 'final')
        for line in src + [a.target_line]
    ]
    g, d, meta = bundles[0]
    for gg, dd, _ in bundles[1:]:
        if d.shape != dd.shape or not np.array_equal(d, dd):
            raise SystemExit('degree matrix differs among lines')
        for x, y in zip(g, gg):
            if x.shape != y.shape or not np.array_equal(x, y):
                raise SystemExit('graph differs among lines')

    fit = fit_model(
        obs, src, g, d, a.variant, iw, rw, a.seed, cfg,
        epochs=epochs, device=a.device, baseline_mode=a.baseline_mode
    )

    tmp_hist = out / 'train_history.tsv.tmp'
    fit.history.to_csv(tmp_hist, sep='\t', index=False)
    tmp_hist.replace(out / 'train_history.tsv')

    meta_out = {
        'target_line': a.target_line,
        'source_lines': src,
        'variant': a.variant,
        'seed': a.seed,
        'innovation_weight': iw,
        'rank_weight': rw,
        'epochs': epochs,
        'architecture': (str(selection_row.get('architecture')) if pd.notna(selection_row.get('architecture')) else None),
        'hidden_dim': int(cfg.hidden_dim),
        'gene_embed_dim': int(cfg.gene_embed_dim),
        'config_path': (str(selection_row.get('config_path')) if pd.notna(selection_row.get('config_path')) else a.config),
        'architecture_source_cv': (float(selection_row['architecture_source_cv']) if 'architecture_source_cv' in selection_row and pd.notna(selection_row['architecture_source_cv']) else None),
        'selection_mode': str(selection_row.get('selection_mode', 'legacy_unspecified')),
        'selection_stop_epoch': (
            int(selection_row['stop_epoch'])
            if 'stop_epoch' in selection_row and pd.notna(selection_row['stop_epoch'])
            else None
        ),
        'selection_es_min_epoch': (
            int(selection_row['es_min_epoch'])
            if 'es_min_epoch' in selection_row and pd.notna(selection_row['es_min_epoch'])
            else None
        ),
        'selection_es_patience_checks': (
            int(selection_row['es_patience_checks'])
            if 'es_patience_checks' in selection_row and pd.notna(selection_row['es_patience_checks'])
            else None
        ),
        'selection_es_min_delta': (
            float(selection_row['es_min_delta'])
            if 'es_min_delta' in selection_row and pd.notna(selection_row['es_min_delta'])
            else None
        ),
        'selection_note': 'epoch count is reused after refitting on two sources; examples per epoch double, but passes per example remain equal',
        'baseline_mode': a.baseline_mode,
        'frozen_config': cfg.to_dict(),
        'graphs': meta,
    }
    save_checkpoint(out / 'final.pt', fit, meta_out)

    pred = predict_target(fit.model, obs, a.target_line, g, d, fit.baseline_bank)
    pred['variant'] = a.variant
    pred['seed'] = a.seed
    tmp_pred = out / 'predictions.tsv.gz.tmp'
    pred.to_csv(tmp_pred, sep='\t', index=False, compression='gzip')
    tmp_pred.replace(out / 'predictions.tsv.gz')
    atomic_json(out / 'prediction_meta.json', meta_out)


if __name__ == '__main__':
    main()
