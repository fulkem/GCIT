# Original evaluation consolidation

`summarize_results.py` is the script used to consolidate the original stored evaluation artifacts. It checks a 110-file manifest, recalculates paired statistics and aggregates descriptive metrics. It does not retrain GCIT or reconstruct predictions.

## Verification using the accompanying results dataset

The results dataset identifier is [10.5281/zenodo.25163898](https://doi.org/10.5281/zenodo.25163898) (reserved at the documented stage; publication and access unconfirmed). With authorized access, follow [the results-only workflow](../REPRODUCE.md#2-results-only-verification-no-graph-inputs-or-model-weights). The dataset contains the consolidated `results/publication_tables_v1/tables/` and `supplementary/` directories, including all seed scores and comparisons needed for the stored-output statistical checks. It is not necessary to execute this consolidation script to inspect those tables or verify paired tests.

## Original archive workflow (requires nondistributed input)

The following records the original interface for an authorized holder of the complete private archive. It cannot be executed with the reduced results dataset alone.

```bash
python gcit_publication_v1/summarize_results.py \
  --archive /path/to/private/gcit_publication_results.tar.gz \
  --out /path/to/new-summary-directory
```

Run from the repository root with Python 3.11, NumPy and pandas. The output directory must not exist. The script requires the original gate report, source manifest and all 110 members; the reduced deposit contains 103. It does not accept a repackaged reduced deposit as a substitute. The original script's output directory is not included in the source repository.

## Output interpretation

| Saved summary | Meaning |
|---|---|
| `context_claim_counts.tsv` | Supported evaluation cells by context; development and historical targets remain separate |
| `primary_matched_methods.tsv` | 72 h onset REAL comparison; ensemble scores and mean paired seed effects are distinct |
| `primary_baseline_comparisons.tsv` | Strongest of nine baselines, stored bootstrap intervals and adjusted decisions |
| `horizon_change.tsv`, `horizon_similarity.tsv` | Temporal diagnostics |
| `gene_transition_summary.tsv`, `edge_transition_summary.tsv` | Descriptive averages over q settings, preserving activity rules, contexts and intervals |
| `endpoint_summary.tsv` | Endpoint metrics and equally weighted five-layer edge Jaccard |
| `topological_excess_summary.tsv`, `topological_excess_by_layer.tsv` | Descriptive averages of error fractions; Xi is a fraction, not a significance statistic |

The authoritative topological-excess table is `results/topological_excess_v1/topological_excess.tsv` in the dataset, not the redundant derived table emitted by the original consolidator. The full source manifest describes the original 110-file evaluation, including six omitted timing tables and an omitted audit stamp. Original ensemble permutation and bootstrap draws were not regenerated during consolidation. Seed-level tests characterize computational variation. The direction audit uses observed raw contrasts, not a validation of predicted expression signs. `transient` is the evaluator's label for an origin-active gene that is inactive at the specified future horizon, not a claim about the entire intermediate trajectory.
