# GCIT implementation

This directory contains the neural forecasting implementation and supporting utilities. The reported experiment uses a fixed retrospective three-fold recipe (216 fits), not the historical architecture-search workflow.

## Production model

GCIT receives eight state/degree features per gene and a learned gene embedding. The encoder combines gene-autonomous representations and five gated, weighted-neighbor graph views. A time-conditioned decoder predicts a signed robust-state change and a magnitude innovation. For reference magnitude `b` and predicted innovation `r`, the ranking score is `s = b + r` and the nonnegative magnitude is `max(0, s)`.

- PW: transition-specific piecewise-linear baseline fitted from source trajectories.
- ST: same-gene future magnitude in the source lines, excluding a training line's own future when constructing its reference.
- REAL: authentic molecular graph message passing.
- REWIRED: degree-preserving graph controls, matched by seed.
- NOGRAPH: disables message passing, retaining degree features and the self pathway.

The fixed recipe uses `configs/architectures/hd64_ged32.json`, 200 epochs, innovation weight 1, rank weight 0 and seeds 0–11. Target-specific training uses the two non-target source lines and predicts all target horizons directly from the 12 h state. The model has a signed robust-state output, but the reported forecasting metrics are based on magnitude or active-state transitions; raw LFC direction accuracy is not established.

See [methods overview](docs/METHODS_OVERVIEW.md) and [production evaluation specification](docs/ANALYSIS_PLAN.md) for details.

## Installation and inputs

Use the [root reproduction guide](../REPRODUCE.md). The original environment used Python 3.11 and PyTorch 2.7.1+cu126. With the appropriate dependencies and package path configured, the regression suite is:

```bash
python -m pytest -q
```

Run this command from `gcit_v3/`, with `src`, `tools` and `integrated` on `PYTHONPATH` as specified in the root guide. The tests are not an independent full-data reproduction.

The model requires observed gene-state tables, fold manifests, and graph directories with `nodes.tsv`, `dataset.npz` and `meta.json`. Graph controls also require rewired arrays and their metadata. These original data and arrays are not bundled. The aggregate-results dataset supports result verification, not model training. See [REPRODUCE.md](../REPRODUCE.md) for conditional reconstruction and access limitations.

## Production entry points

| File | Purpose |
|---|---|
| `integrated/prepare.py` | Target-safe fold preprocessing and REAL graphs |
| `integrated/preflight.sh` | Input validation, tests, rewiring and task generation |
| `integrated/make_tasks.py` | Fixed 216-task grid |
| `integrated/run_task.py` | Run or verify one task |
| `tools/refit_two_sources.py` | Train on both source lines, forecast target |
| `integrated/audit.py` | Verify full run grid and input/prediction fingerprints |
| `../gcit_eval_v1/run_evaluation_v2.sh` | Production evaluator and module import ordering |

## Historical utilities

The repository retains earlier architecture-screening, early-stopping, source-validation and evaluation utilities because they are part of the implementation history and regression suite. The historical [architecture screen](docs/ARCHITECTURE_SCREEN.md) and [early stopping](docs/EARLY_STOPPING.md) do not describe the 216 production runs.
