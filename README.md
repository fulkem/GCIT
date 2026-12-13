# GCIT: gene-conditioned innovation forecasting of biological subnetworks

GCIT is a graph neural network framework for forecasting perturbation-responsive gene states and the resulting active subnetworks on fixed molecular interaction scaffolds. This repository provides the research implementation, experimental configuration, sample manifests, analysis utilities, tests and provenance for a retrospective KRAS-silencing study in human colorectal cancer cell lines.

An active edge is defined by the activity of both endpoint genes on a fixed interaction scaffold. The forecast is therefore of **expression-supported subnetwork membership**, not future experimentally measured physical interactions.

## Data and experimental design

| Role | GEO accession | Cellular context | Samples |
|---|---|---|---:|
| Temporal | [GSE249954](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE249954) | HCT116 | 8 |
| Temporal | [GSE250117](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250117) | LS174T | 8 |
| Temporal | [GSE250118](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250118) | SW480 | 8 |
| Endpoint | [GSE254832](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254832) | HCT116 | 4 |
| Endpoint | [GSE254833](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254833) | LS174T | 4 |
| Endpoint | [GSE283752](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE283752) | SW480 and SW837 | 12 |

The primary time course is [GSE250119](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250119), from [Martins et al. (2024), Research Square preprint, PMID 38410476](https://pubmed.ncbi.nlm.nih.gov/38410476/). It contains one siControl and one siKRAS sample per cell line and time (12, 24, 48 and 72 h), with no within-condition replication at each time point. The separate endpoint experiments supply 14 samples for concordance in the three modeled contexts and six SW837 samples for descriptive characterization. Endpoint data are not used to fit the temporal models. See [endpoint contrast verification](provenance/ENDPOINT_ORIENTATION.md) and [source resources](THIRD_PARTY.md).

For each target, two other cell lines provide source trajectories and only the target's 12 h state is available to the forecaster. Direct forecasts target 24, 48 and 72 h. HCT116 is a development context; LS174T and SW480 are historical evaluation contexts. The experiment is retrospective, not an independent prospective validation.

- GCIT-PW uses a source-fitted piecewise reference. GCIT-ST uses the same gene's source-trajectory magnitude reference.
- REAL uses five molecular graph layers (STRING, HIPPIE, BioGRID, OmniPath and IntAct). REWIRED uses degree-preserving controls; NOGRAPH disables message passing but retains degree features.
- A fixed architecture (64 hidden units, 32-dimensional gene embeddings) is fitted for 200 epochs. The 3 targets × 2 references x 3 variants x 12 seeds yield 216 fits. No architecture search is performed in this production comparison.
- Seeds quantify training variability, not biological replication. The implementation also estimates a signed robust state. The reported conditional ranking and subnetwork analyses use magnitude scores. Raw differential-expression sign accuracy is not established.

See the [implementation and methods](gcit_v3/README.md), [production analysis specification](gcit_v3/docs/ANALYSIS_PLAN.md) and [reproduction guide](REPRODUCE.md).

## Availability and reproducibility

The accompanying aggregate-results dataset has the reserved identifier [10.5281/zenodo.25163898](https://doi.org/10.5281/zenodo.25163898). The deposit contains summary tables, per-seed conditional scores, paired tests, endpoint metrics and numerical provenance. It is not a training dataset.

| Activity | Required material | Status |
|---|---|---|
| Inspect and run software tests | This repository and Python dependencies | 55 tests passed in the original VALAR environment |
| Verify stored result integrity and recompute paired statistics | Access to the accompanying results files | Tested on the preserved results candidate |
| Regenerate 349 manuscript numerical cells | Results files and included renderer | Tested on the preserved results candidate |
| Recompute original gene-level evaluations or train the models | Exact input resources, prepared scaffolds or reconstruction, and compute environment | Not independently reproduced from a clean installation |
| Replay original archive consolidation | Complete private 110-file evaluation archive | Not supported by the reduced deposit |

The repository does **not** distribute RNA-seq count matrices, molecular interaction edge lists, prepared or rewired NPZ arrays, model weights, gene-level prediction files, or the complete private evaluation archive. See [REPRODUCE.md](REPRODUCE.md) for commands whose prerequisites are explicit.

## Quick start: inspect results without training

A Python 3.11 environment with NumPy, pandas and SciPy is sufficient for the results-only checks. Obtain the aggregate-results files through the dataset record if access is available, and extract them according to the dataset README. `RESULTS_DIR` must be the directory containing its `SHA256SUMS` and `results/` directories.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy
export RESULTS_DIR=/absolute/path/to/extracted/results-deposit
python verify_results_deposit.py "$RESULTS_DIR"
python verify_deposited_statistics.py "$RESULTS_DIR"
```

See [REPRODUCE.md](REPRODUCE.md) for numerical table regeneration and full software installation. The verification helpers check saved outputs.

## Repository layout

| Path | Purpose |
|---|---|
| `gcit_v3/src/kras_gcit/` | Neural model, references, loss and metrics |
| `gcit_v3/integrated/` | Production preparation, task generation, training and evaluation wrappers |
| `gcit_v3/tests/`, `gcit_v3/tools/`, `gcit_v3/scripts/` | Regression tests and utilities, including earlier exploratory workflows |
| `gcit_fresh_metadata/` | GEO sample manifests and resource acquisition |
| `gcit_eval_v1/` | Production evaluator overrides and paired comparisons |
| `gcit_publication_v1/` | Original complete-archive consolidation (requires private data) |
| `gcit_direction_audit_v1/` | Observed-response QC (requires original inputs) |
| `gcit_manuscript_numbers_v2/` | Numerical table generator from saved summaries |
| `provenance/` | Frozen file fingerprints, task records and validation scope |

Historical architecture-search utilities are retained for regression coverage and are not the procedure used in the reported production comparison. Final figure-generation code is not included in this snapshot.

## Citation and rights

See [CITATION_PREPARE.md](CITATION_PREPARE.md) for the dataset identifier and citation status, and [THIRD_PARTY.md](THIRD_PARTY.md) for input provenance and redistribution limitations. The validation status and remaining limitations are recorded in [RELEASE_GATE.md](RELEASE_GATE.md).
