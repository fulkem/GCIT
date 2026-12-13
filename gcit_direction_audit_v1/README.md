# Observed perturbation-response direction audit

This read-only secondary analysis evaluates the directions of observed RNA-seq contrasts. It uses the original mapped count matrix, sample metadata, frozen fold preparation and REAL graph arrays, endpoint tables and saved evaluation. These inputs are not all supplied by the aggregate-results deposit. The stored outputs are available for inspection if the accompanying dataset is accessible: `results/response_direction_v1/` (dataset identifier [10.5281/zenodo.25163898](https://doi.org/10.5281/zenodo.25163898)).

## Original input-dependent workflow

Run with Python 3.11, NumPy, pandas and SciPy:

```bash
python gcit_direction_audit_v1/response_direction_audit.py \
  --project /absolute/path/to/complete/experiment \
  --out /absolute/path/to/new-direction-audit
```

The input workspace must contain `data/imported/longitudinal_counts.tsv`, `gcit_fresh_metadata/longitudinal_samples.tsv`, the gene annotation under `data/edges_fresh_v1/`, `data/prepared_threefold/`, `data/endpoints_eval_v1/` and the saved endpoint evaluation under `results/fresh_evaluation_v2/`. The output directory must not exist. The original execution produced `RESPONSE_DIRECTION_AUDIT_PASS`. This command is not executable with the distributed aggregate data alone; the original inputs and graphs remain private.

The script reconstructs fold filtering, CPM normalization using column sums of the complete imported mapped count matrix, raw log2(CPM+1) contrasts, median/MAD standardization and clipping across the 12 line-time pairs per fold. It checks count/sample/observed hashes against each `prep.json`, endpoint hashes against endpoint mapping QC, and endpoint support and observed magnitude correlation against saved evaluation. Graph arrays reproduce the union of nonisolated genes.

## Interpretation

- Raw contrast: log2(siKRAS CPM + 1) minus log2(siControl CPM + 1). Centered robust z need not preserve this direction. The model includes a signed robust-state head, but these results are **observed-direction QC**, not signed model-prediction accuracy.
- Sign agreement excludes pairs where either contrast is exactly zero. Spearman correlations include zeros within the selected subset. Undefined correlations are missing values.
- Raw magnitude ≥ 1 and both-active subsets are descriptive secondary strata. The latter conditions on observed future activity, not a forecasting input.
- Endpoint direction uses deposited LFC signs. See [endpoint contrast verification](../provenance/ENDPOINT_ORIENTATION.md). Endpoint DEG calls use adjusted p ≤ 0.05 and absolute LFC ≥ 1 with finite LFC and SE, on network-union support. SW837 has no temporal trajectory and is excluded here.
- The positive SW480 KRAS contrast at 24 h is a QC observation. RNA expression alone does not establish protein knockdown, and the sample was retained.

