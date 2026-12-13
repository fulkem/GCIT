# Numerical tables and cell-level provenance

This renderer reads summary tables, not raw measurements or trained models. The accompanying results dataset ([reserved DOI 10.5281/zenodo.25163898](https://doi.org/10.5281/zenodo.25163898)) contains the required inputs under `results/publication_tables_v1/` and `results/response_direction_v1/`.

Run in a Python 3.11 environment with pandas:

```bash
export RESULTS_DIR=/absolute/path/to/extracted/results-deposit
python gcit_manuscript_numbers_v2/build_numbers.py \
  --publication "$RESULTS_DIR/results/publication_tables_v1" \
  --direction "$RESULTS_DIR/results/response_direction_v1" \
  --out ./replayed_manuscript_numbers
```

The output directory must not exist. The expected marker is `MANUSCRIPT_NUMBERS_PASS 349 numeric cells`. The renderer verifies 11 source files: exact hashes for ten and, where necessary, numerical equivalence of the KRAS response table with the bundled reference (absolute tolerance 1e-10, relative tolerance 1e-12). The bundle includes a 12-row observed KRAS QC reference, not gene-level model predictions.

Outputs include `numbers.tex`, seven LaTeX tables, `claim_ledger.tsv` and `number_audit.json`. The deposit includes the existing ledger and audit, not a manuscript or the generated LaTeX files. The renderer can regenerate those files using the deposited summaries; this was tested against the preserved candidate dataset. It does not independently validate arbitrary manuscript text, reconstruct model predictions, or compile a journal submission.
