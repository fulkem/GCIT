# Historical architecture-screen design

**Historical workflow, not the production experiment.** The reported 216 production fits use a fixed architecture and 200 epochs without this selection procedure. This page records the earlier utility design. See [the production specification](ANALYSIS_PLAN.md).

The earlier exploratory branch defined these six architecture candidates:

| architecture | hidden_dim | gene_embed_dim |
|---|---:|---:|
| hd64_ged32 | 64 | 32 |
| hd64_ged64 | 64 | 64 |
| hd128_ged64 | 128 | 64 |
| hd256_ged32 | 256 | 32 |
| hd256_ged64 | 256 | 64 |
| hd256_ged128 | 256 | 128 |

The other three combinations of the full 3x3 Cartesian grid were not part of that branch. Additional architectures can be added explicitly to `configs/architectures.tsv` with a JSON config.

## Leakage-safe selection hierarchy

Architecture selection is target-specific. For a held-out target `T`, only the other two cell lines are allowed to influence its architecture, loss weights, and stopping epoch.

For each target and architecture, the first stage trains REAL in both reciprocal directions:

```text
source A -> validate source B
source B -> validate source A
```

for every `(innovation_weight, rank_weight)` candidate. The reciprocal mean source-validation conditional AUROC is replayed through the fixed early-stopping rule:

```text
min_epoch = 50
validation cadence = 5 epochs
min_delta = 0.002
patience = 10 validation checks
max_epochs = 800
```

Within each architecture, the best early-stopped loss-weight candidate is retained. Architectures are then ranked using **REAL source-validation performance only**. Ties are broken toward smaller `hidden_dim`, then smaller `gene_embed_dim`, then the earlier selected epoch.

This produces one architecture per target. It is deliberately not a global architecture pooled across all three targets: a global pooled choice would allow the future response of a nominal held-out target to influence its own architecture through another target's source-validation folds.

## Graph controls

REWIRED and NOGRAPH do not choose a different architecture. After REAL selects the architecture for a target, both controls inherit that architecture. Their loss weights and stopping epoch are selected with the same reciprocal source-only early-stopping rule.

This design keeps model capacity matched across REAL/REWIRED/NOGRAPH while not forcing the controls to use a checkpoint that is inappropriate for their own optimization dynamics.

## Final refit

The final selection table contains exactly three rows per target:

```text
REAL
REWIRED
NOGRAPH
```

All three must have the same `architecture`, `hidden_dim`, `gene_embed_dim`, and `config_path`. Each final model is reinitialized, trained on both source lines for its selected epoch count, and only then applied to the held-out target.

The final checkpoint metadata records the selected architecture and early-stopping audit fields.

## Status

The earlier ~80-epoch target behavior had already been observed before this branch was defined. Therefore, this was a post exploratory design, not the production roadmap or an independent confirmatory experiment.
