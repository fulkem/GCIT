# Historical source-only early stopping

**Historical workflow, not the production experiment.** The reported 216 production fits use a fixed architecture and 200 epochs without this selection procedure. This page records the earlier utility design. See [the production specification](ANALYSIS_PLAN.md).

GCIT applies early stopping to the **mean of the two reciprocal source-validation folds**, not independently to each fold and never to the held-out target.

For a candidate architecture/loss/graph condition, let

```text
S_e = mean(source A -> validation B score at e,
           source B -> validation A score at e)
```

at each common validation epoch `e`. The fixed rule is:

```text
minimum selectable epoch: 50
validation cadence:        every 5 epochs
minimum improvement:       0.002 conditional-AUROC
patience:                  10 validation checks
search ceiling:            800 epochs
```

An improvement resets patience only when it exceeds the current retained score by more than `min_delta`. Once patience is exhausted, the retained checkpoint is used. The final two-source model is then reinitialized and trained for exactly the selected number of epochs.

The source runs may still be allowed to reach 800 epochs and the stopping rule replayed from their histories. This is statistically equivalent for checkpoint selection and makes the decision auditable at every candidate; it does not save source-screen compute.

Architecture selection itself is described in `ARCHITECTURE_SCREEN.md`.
