from dataclasses import dataclass, asdict
from typing import Tuple

CELL_LINES: Tuple[str, ...] = ("HCT116", "LS174T", "SW480")
DEVELOPMENT_TARGETS: Tuple[str, ...] = ("HCT116",)
CONFIRMATORY_TARGETS: Tuple[str, ...] = ("LS174T", "SW480")
INTERACTOMES: Tuple[str, ...] = ("STRING", "HIPPIE", "BioGRID", "OmniPath", "IntAct")
TIMES: Tuple[int, ...] = (12, 24, 48, 72)
SOURCE_PAIRS: Tuple[tuple[int, int], ...] = ((12, 24), (12, 48), (12, 72), (24, 48), (24, 72), (48, 72))
HEADLINE_HORIZONS: Tuple[int, ...] = (48, 72)
TRAJECTORY_HORIZONS: Tuple[int, ...] = (24, 48, 72)
TRAJECTORY_ACTIVITY_RULES: Tuple[str, ...] = ("fixed_threshold", "source_prevalence_topk")
HEADLINE_Q: Tuple[float, ...] = (0.10, 0.20, 0.25, 0.30, 0.50)
ADDED_VALUE_PRIMARY_HORIZONS: Tuple[int, ...] = (72,)
ADDED_VALUE_PRIMARY_TASKS: Tuple[str, ...] = ("onset",)
FINAL_SEEDS: Tuple[int, ...] = tuple(range(12))

# Small source-only loss grid. Architecture may be supplied through an external config during screening.
INNOVATION_WEIGHT_GRID: Tuple[float, ...] = (0.5, 1.0, 2.0)
RANK_WEIGHT_GRID: Tuple[float, ...] = (0.0, 0.25)

# Fixed comparator panel for the deep-learning-added-value claim.
TRIVIAL_BASELINES: Tuple[str, ...] = (
    "source_mean_future_abs",
    "source_mean_innovation",
    "source_event_rate",
    "log_cpm12",
    "degree_sum",
    "signed_z12",
    "abs_z12_sanity",
    "real_neighbor_mean_abs_z12",
    "ridge_source_features",
)

@dataclass(frozen=True)
class FrozenConfig:
    hidden_dim: int = 256
    gene_embed_dim: int = 32
    num_self_layers: int = 2
    dropout: float = 0.10
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    huber_delta: float = 1.0
    rank_bins: int = 20
    rank_margin: float = 0.5
    rank_pairs_per_transition: int = 2048
    baseline_bins: int = 20
    consistency_weight: float = 0.25
    max_epochs: int = 800
    eval_every: int = 5

    # Source-only early-stopping checkpoint rule.  This rule is applied to the
    # reciprocal source-validation mean curve, never to the held-out target.
    # It is deliberately implemented at selection time so both reciprocal folds
    # are judged at the same epochs.  The 800-epoch histories may therefore be
    # replayed without retraining the source folds.
    source_es_min_epoch: int = 50
    source_es_patience_checks: int = 10
    source_es_min_delta: float = 0.002
    learnability_permutations: int = 4999
    bootstrap_replicates: int = 1000
    min_class: int = 20
    # Conservative global residual gate; per-gene gates can additionally suppress graph context.
    initial_graph_gate_logit: float = 0.0

    def to_dict(self):
        return asdict(self)
