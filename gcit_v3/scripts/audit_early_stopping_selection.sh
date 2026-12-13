#!/usr/bin/env bash
set -euo pipefail

: "${SELECTION:?set SELECTION to selected_early_stopping.tsv or selected.tsv}"
PYTHON_BIN=${PYTHON_BIN:-python}

"$PYTHON_BIN" - "$SELECTION" <<'PY'
import sys
import numpy as np
import pandas as pd

p=sys.argv[1]
d=pd.read_csv(p,sep='\t')
required={
    'target_line','variant','innovation_weight','rank_weight','epoch',
    'source_cv_mean_conditional_auroc','n_source_folds','selection_mode',
    'stop_epoch','stopped_early','es_min_epoch','es_patience_checks','es_min_delta',
    'global_best_epoch','global_best_source_cv_mean_conditional_auroc',
}
missing=sorted(required-set(d.columns))
if missing:
    raise SystemExit(f'FAIL: missing columns: {missing}')
if d.empty:
    raise SystemExit('FAIL: empty selection')
if d.duplicated(['target_line','variant']).any():
    raise SystemExit('FAIL: duplicate target/variant rows')
if set(d.variant.astype(str))-{'real','rewired','nograph'}:
    raise SystemExit('FAIL: unknown graph variant')
if not (d.n_source_folds.astype(int)==2).all():
    raise SystemExit('FAIL: every selected candidate must use exactly two reciprocal source folds')
if not (d.selection_mode.astype(str)=='source_cv_early_stopping').all():
    raise SystemExit('FAIL: selection_mode is not source_cv_early_stopping')
if not (d.epoch.astype(int)>=d.es_min_epoch.astype(int)).all():
    raise SystemExit('FAIL: selected epoch before warm-up minimum')
if not (d.epoch.astype(int)<=d.stop_epoch.astype(int)).all():
    raise SystemExit('FAIL: selected epoch occurs after stop epoch')
if not np.isfinite(pd.to_numeric(d.source_cv_mean_conditional_auroc,errors='coerce')).all():
    raise SystemExit('FAIL: non-finite source-CV metric')
if (pd.to_numeric(d.es_min_delta,errors='coerce')<0).any():
    raise SystemExit('FAIL: negative min_delta')
if (pd.to_numeric(d.es_patience_checks,errors='coerce')<1).any():
    raise SystemExit('FAIL: invalid patience')
print(d.to_string(index=False))
print('\nPASS: source-only early-stopping selection is structurally valid')
PY
