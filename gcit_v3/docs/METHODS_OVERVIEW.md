# Production GCIT methods overview

## Forecasting target and preprocessing

For each target cell line, two source lines supply all six ordered temporal pairs among 12, 24, 48 and 72 h. The target supplies its 12 h state for direct forecasts at 24, 48 and 72 h. Endpoint experiments are evaluation-only. The design is retrospective, with HCT116 a development context and LS174T/SW480 historical evaluation contexts.

`integrated/prepare.py` computes CPM using the unfiltered imported mapped count matrix. Fold filtering uses 18 samples (16 source samples plus the two target 12 h samples), retaining genes with CPM ≥ 1 in at least three allowed samples and at least 10 total allowed counts. Each line-time contrast is log2(siKRAS CPM + 1) minus log2(siControl CPM + 1), centered by the median and scaled by max(1e-6, 1.4826 x MAD), clipped to [-8, 8]. Response magnitude is the absolute robust z. Future target measurements provide observed evaluation states, not training transitions or filter inputs.

The static undirected graph layers are STRING, HIPPIE, BioGRID, OmniPath and IntAct, restricted to the fold gene universe. Edges are deduplicated and self-loops removed. These are heterogeneous prior interaction resources, not longitudinal measurements of binding.

## Encoder and decoder

The eight numerical node features are clipped signed robust z divided by 8, absolute robust z divided by 8, scaled log1p mean-pair CPM, and five normalized log1p degree features. A learned 32-dimensional gene embedding is concatenated with these features. The self encoder maps them to a 64-dimensional representation.

Within each relation, transformed neighbor values are averaged using positive learned source-node weights. Target-gene relation gates modulate the five relation contributions, which are averaged over the fixed number of relations rather than normalized by gate sums. A per-gene master gate and global graph scale control the residual graph contribution. All variants share the post-graph LayerNorm. NOGRAPH removes the residual graph computation, not the degree features.

The decoder receives the node representation, projected mean self representation across genes, original node features, gene embedding and six time features. It predicts a signed change `delta_z` and an innovation `r`. The reference magnitude `b` is added at the output, not supplied as a decoder feature. `abs_score = b + r` is used for ranking. `abs_hat = max(0, abs_score)` is used for magnitude reconstruction. The stored `z_pred` uses the sign of origin z plus `delta_z` and the reconstructed magnitude. This is a signed robust-state proxy, not an independently validated raw fold-change prediction.

## References and objective

PW fits transition-specific piecewise-linear references from source origin magnitudes and future magnitudes, with 20 quantile bins. ST takes the same gene's future magnitude from the other source during source training and the mean across both source lines for target prediction. The innovation target is observed future magnitude minus the reference.

The loss combines Huber signed-state loss, Huber innovation loss (weight 1), consistency of signed-state magnitude with reconstructed magnitude (weight 0.25), and an optional rank term disabled in production (weight 0). The fixed recipe uses AdamW, learning rate 3e-4, weight decay 1e-4, dropout 0.1, Huber delta 1, 200 epochs and seeds 0–11. The production task generator uses a common architecture and loss recipe, not target-specific model selection.

## Active-subnetwork prediction

Activity is defined by response magnitude. An edge on a REAL scaffold is active if both endpoints are active. Two calling rules are evaluated: an origin-frozen target threshold and a source-prevalence top-k rule. Forecast ranking uses unclamped scores. All edge evaluations use REAL layers even for models trained on rewired or disabled graph context. See [evaluation specification](ANALYSIS_PLAN.md) for the grid, controls and interpretation limits.
