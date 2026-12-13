# Production evaluation specification (retrospective study)

This document describes the implemented December 2026 evaluation rather than claiming prospective preregistration. HCT116 is a development context, LS174T and SW480 are historical evaluation contexts. Earlier study outcomes informed the design.

## Design and grid

Three target folds, two references (`piecewise`, `source_trajectory`), three graph variants (`real`, `rewired`, `nograph`), and seeds 0–11 give 216 fits. Each target's 12 h response is observed. Horizons are 24, 48 and 72 h. Source transitions use the two other cell lines. The fixed production roadmap is described in `METHODS_OVERVIEW.md` and recorded in `../../provenance/frozen_tasks.tsv` and `frozen_selection.tsv` (historical records, not runnable input paths).

Threshold levels are q = 0.10, 0.20, 0.25, 0.30, 0.50. For each target fold, the threshold is computed over the full fold gene universe V_{c*}, using all response magnitudes in the target’s 12 h table (including genes with no incident REAL-scaffold edge). It is the midpoint between adjacent ranked origin magnitudes around the selected q fraction, with k rounded and bounded. The same origin-frozen threshold is used at every forecast horizon. `onset` evaluates future activity among origin-inactive genes. `transient` evaluates future inactivity among origin-active genes. The latter is a horizon-specific deactivation label, not an assertion of a transient trajectory at intermediate times.

## Conditional learnability and added value

Transition labels, eligible genes and origin-magnitude strata are defined on the full fold gene universe before network restriction. Primary conditional AUROC uses only eligible genes incident to at least one edge in the union of REAL scaffolds. Synchronized label permutations are generated on the full eligible set and subsequently restricted to that same evaluation mask. The primary ranking score is the mean of the seed-level unclamped magnitude scores (negated for deactivation). Within-stratum label permutations (4999) assess learnability above chance. The 90 settings per reference are 3 contexts x 3 horizons x 5 q levels x 2 tasks. Development and historical-target BH families are separate (30 and 60 cells). Positive effect and BH q ≤ 0.05 are required for the stored learnability decision.

The fixed nine-comparator panel consists of same-gene source mean future magnitude, source mean innovation, source event rate, early log CPM, degree sum, signed origin response, absolute origin response, REAL-neighbor mean origin magnitude and source-trained ridge. The primary added-value subset is 72 h onset across the five q levels in each context (15 total per reference, split 5 development/10 historical). The stored supported decision requires positive observed difference over the best panel baseline, positive lower bootstrap interval and BH q ≤ 0.05. The 1000-replicate gene bootstrap quantifies gene-level stability, not biological replicate uncertainty. Persistence is a trajectory/endpoint comparator, not a tenth conditional-AUROC panel member.

## Matched seed contrasts

REAL versus REWIRED, REAL versus NOGRAPH, and REWIRED versus NOGRAPH use paired seed-level conditional AUROC differences and one-sided exact sign-flip tests. The direct ST-minus-PW comparison uses two-sided exact paired sign flips within each graph variant. All 4096 sign assignments of the 12 paired differences are enumerated. BH correction is applied separately by the development/historical family and relevant contrast or variant. The aggregate dataset retains 540 topology comparisons and 270 direct method comparisons. An ensemble AUROC is not the mean of seed-level AUROCs.

## Temporal and mathematical diagnostics

Consecutive intervals 12-24, 24-48 and 48-72 are evaluated for gene and active-edge transitions. Fixed-threshold calls and source-prevalence top-k calls are reported separately, alongside 12 h persistence and same-gene source mean references. The topological-excess analysis compares observed edge error with the configuration-model stub-pairing expectation conditional on node calls and degrees. Xi is an error-fraction excess, not a p-value or causal measure. The original 3600-row table is retained in the results dataset. Gene-level transition timing tables are not distributed.

## Endpoint concordance

Separate replicated 72 h RNA-seq experiments are evaluated using deposited LFC and adjusted p-values. Comparators share the mapped network-union support. Endpoints assess magnitude concordance, DEG ranking and top-10% gene/edge Jaccard, with SW837 descriptive only. These experiments are not independent time courses and do not enter model fitting. Observed contrast direction is separately checked. Signed model prediction accuracy is not evaluated by that audit.

## Scope

Seed tests characterize computational variation. Graph layers and genes are not independent biological replications. The study forecasts expression-supported subnetwork states on fixed scaffolds, not actual physical interaction changes. These statistical checks do not establish causal mechanism, universal model superiority, or prospective generalization. The original evaluator and paired-test implementations define all machine-readable metrics. See the root reproduction guide for what can be recalculated using distributed materials.
