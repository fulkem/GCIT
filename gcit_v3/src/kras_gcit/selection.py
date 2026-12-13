from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CANDIDATE_KEYS = ["target_line", "variant", "innovation_weight", "rank_weight"]


@dataclass(frozen=True)
class EarlyStoppingRule:
    """Patience rule applied to the reciprocal source-validation mean curve.

    ``min_epoch`` is a warm-up: epochs before it are recorded but cannot be
    selected and do not consume patience.  Starting with the first validation
    epoch at or after ``min_epoch``, an improvement must exceed ``min_delta``.
    ``patience_checks`` counts validation checks, not training epochs.
    """

    min_epoch: int = 50
    patience_checks: int = 10
    min_delta: float = 0.002

    def validate(self) -> None:
        if self.min_epoch < 1:
            raise ValueError("min_epoch must be >= 1")
        if self.patience_checks < 1:
            raise ValueError("patience_checks must be >= 1")
        if self.min_delta < 0:
            raise ValueError("min_delta must be >= 0")


@dataclass(frozen=True)
class EarlyStoppingDecision:
    selected_epoch: int
    selected_metric: float
    stop_epoch: int
    stopped_early: bool
    n_validation_checks: int
    n_post_warmup_checks: int
    raw_best_epoch_visited: int
    raw_best_metric_visited: float

    def to_dict(self):
        return asdict(self)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_source_validation_records(tasks_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load finite validation points from the source-only task histories.

    Returns ``(tasks, records)``.  A record includes a stable fold identifier so
    duplicate histories cannot accidentally masquerade as two reciprocal folds.
    """

    tasks_path = Path(tasks_path)
    tasks = pd.read_csv(tasks_path, sep="\t")
    _require_columns(
        tasks,
        [
            "target_line",
            "train_line",
            "val_line",
            "variant",
            "innovation_weight",
            "rank_weight",
            "out",
        ],
        "tasks table",
    )
    if tasks.empty:
        raise ValueError("tasks table is empty")

    # Each candidate must be supported by exactly two reciprocal source-only
    # directions.  This fails closed if a duplicated/missing task would change
    # the apparent source-CV mean.
    for keys, group in tasks.groupby(CANDIDATE_KEYS, sort=False):
        if len(group) != 2:
            raise ValueError(
                f"candidate {keys} must have exactly two reciprocal source tasks; found {len(group)}"
            )
        pairs = {(str(r.train_line), str(r.val_line)) for r in group.itertuples()}
        if len(pairs) != 2 or not all((b, a) in pairs for a, b in pairs):
            raise ValueError(f"candidate {keys} source tasks are not reciprocal: {sorted(pairs)}")

    records: list[dict] = []
    for _, row in tasks.iterrows():
        history_path = Path(str(row["out"])) / "history.tsv"
        if not history_path.exists():
            raise FileNotFoundError(f"missing source history: {history_path}")
        history = pd.read_csv(history_path, sep="\t")
        _require_columns(history, ["epoch", "val_mean_conditional_auroc"], str(history_path))

        epoch = pd.to_numeric(history["epoch"], errors="coerce")
        metric = pd.to_numeric(history["val_mean_conditional_auroc"], errors="coerce")
        keep = np.isfinite(epoch) & np.isfinite(metric)
        h = pd.DataFrame({"epoch": epoch[keep].astype(int), "metric": metric[keep].astype(float)})
        if h.empty:
            raise ValueError(f"no finite validation metrics in {history_path}")
        if h["epoch"].duplicated().any():
            dup = sorted(h.loc[h["epoch"].duplicated(keep=False), "epoch"].unique().tolist())
            raise ValueError(f"duplicate validation epochs in {history_path}: {dup}")

        fold_id = f"{row['train_line']}__to__{row['val_line']}"
        base = {
            "target_line": str(row["target_line"]),
            "train_line": str(row["train_line"]),
            "val_line": str(row["val_line"]),
            "fold_id": fold_id,
            "variant": str(row["variant"]),
            "innovation_weight": float(row["innovation_weight"]),
            "rank_weight": float(row["rank_weight"]),
            "history_path": str(history_path),
        }
        for rec in h.to_dict("records"):
            records.append({**base, **rec})

    return tasks, pd.DataFrame(records)


def reciprocal_mean_curves(records: pd.DataFrame) -> pd.DataFrame:
    """Build candidate curves supported by exactly two reciprocal source folds."""

    _require_columns(records, CANDIDATE_KEYS + ["epoch", "metric", "fold_id"], "records")
    if records.empty:
        raise ValueError("source-validation record table is empty")

    # Reject duplicate task/fold/epoch rows before aggregation.
    dup_keys = CANDIDATE_KEYS + ["fold_id", "epoch"]
    if records.duplicated(dup_keys).any():
        ex = records.loc[records.duplicated(dup_keys, keep=False), dup_keys].head(10)
        raise ValueError(f"duplicate source fold/epoch records detected:\n{ex.to_string(index=False)}")

    agg = (
        records.groupby(CANDIDATE_KEYS + ["epoch"], as_index=False)
        .agg(
            mean_metric=("metric", "mean"),
            n_source_folds=("fold_id", "nunique"),
        )
        .sort_values(CANDIDATE_KEYS + ["epoch"])
        .reset_index(drop=True)
    )
    return agg[agg["n_source_folds"] == 2].copy()


def early_stop_curve(curve: pd.DataFrame, rule: EarlyStoppingRule) -> EarlyStoppingDecision:
    """Replay an online-style early-stopping rule on one reciprocal mean curve."""

    rule.validate()
    _require_columns(curve, ["epoch", "mean_metric"], "candidate curve")

    d = curve[["epoch", "mean_metric"]].copy()
    d["epoch"] = pd.to_numeric(d["epoch"], errors="raise").astype(int)
    d["mean_metric"] = pd.to_numeric(d["mean_metric"], errors="coerce").astype(float)
    d = d[np.isfinite(d["mean_metric"])].sort_values("epoch").reset_index(drop=True)
    if d.empty:
        raise ValueError("candidate curve has no finite validation points")
    if d["epoch"].duplicated().any():
        raise ValueError("candidate curve contains duplicate epochs")

    post = d[d["epoch"] >= rule.min_epoch].copy()
    if post.empty:
        raise ValueError(
            f"candidate curve has no validation point at or after min_epoch={rule.min_epoch}"
        )

    best_epoch: int | None = None
    best_metric = -np.inf
    wait = 0
    stop_epoch = int(post.iloc[-1]["epoch"])
    stopped_early = False
    visited_rows: list[tuple[int, float]] = []

    for row in post.itertuples(index=False):
        epoch = int(row.epoch)
        metric = float(row.mean_metric)
        visited_rows.append((epoch, metric))

        if best_epoch is None or metric > best_metric + rule.min_delta:
            best_epoch = epoch
            best_metric = metric
            wait = 0
        else:
            wait += 1

        if wait >= rule.patience_checks:
            stop_epoch = epoch
            stopped_early = epoch < int(post.iloc[-1]["epoch"])
            break

    assert best_epoch is not None
    visited = pd.DataFrame(visited_rows, columns=["epoch", "mean_metric"])
    raw = visited.sort_values(["mean_metric", "epoch"], ascending=[False, True]).iloc[0]

    return EarlyStoppingDecision(
        selected_epoch=int(best_epoch),
        selected_metric=float(best_metric),
        stop_epoch=int(stop_epoch),
        stopped_early=bool(stopped_early),
        n_validation_checks=int(len(d)),
        n_post_warmup_checks=int(len(visited)),
        raw_best_epoch_visited=int(raw.epoch),
        raw_best_metric_visited=float(raw.mean_metric),
    )


def _global_best(curves: pd.DataFrame) -> pd.Series:
    if curves.empty:
        raise ValueError("no complete reciprocal source-validation candidates")
    return curves.sort_values(
        ["mean_metric", "innovation_weight", "rank_weight", "epoch"],
        ascending=[False, True, True, True],
    ).iloc[0]


def select_global_max(curves: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the historical selector for audit/comparison."""

    rows = []
    for (target, variant), g in curves.groupby(["target_line", "variant"], sort=True):
        b = _global_best(g)
        rows.append(
            {
                "target_line": str(target),
                "variant": str(variant),
                "innovation_weight": float(b.innovation_weight),
                "rank_weight": float(b.rank_weight),
                "epoch": int(b.epoch),
                "source_cv_mean_conditional_auroc": float(b.mean_metric),
                "n_source_folds": int(b.n_source_folds),
                "selection_mode": "global_max",
            }
        )
    return pd.DataFrame(rows)


def select_early_stopping(
    curves: pd.DataFrame,
    rule: EarlyStoppingRule,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select loss weights and epoch using source-only early stopping.

    Early stopping is replayed separately for each loss-weight candidate on the
    *mean of the two reciprocal source-validation folds*.  The best early-stopped
    candidate is then chosen per target/graph variant.  Held-out target future
    observations are never read by this function.
    """

    rule.validate()
    if curves.empty:
        raise ValueError("no complete reciprocal source-validation candidates")

    audit_rows: list[dict] = []
    for keys, g in curves.groupby(CANDIDATE_KEYS, sort=True):
        target, variant, iw, rw = keys
        decision = early_stop_curve(g, rule)
        global_b = _global_best(g)
        audit_rows.append(
            {
                "target_line": str(target),
                "variant": str(variant),
                "innovation_weight": float(iw),
                "rank_weight": float(rw),
                "selected_epoch": decision.selected_epoch,
                "selected_metric": decision.selected_metric,
                "stop_epoch": decision.stop_epoch,
                "stopped_early": decision.stopped_early,
                "n_validation_checks": decision.n_validation_checks,
                "n_post_warmup_checks": decision.n_post_warmup_checks,
                "raw_best_epoch_visited": decision.raw_best_epoch_visited,
                "raw_best_metric_visited": decision.raw_best_metric_visited,
                "candidate_global_best_epoch": int(global_b.epoch),
                "candidate_global_best_metric": float(global_b.mean_metric),
                "candidate_metric_gap_to_global": float(global_b.mean_metric - decision.selected_metric),
                "es_min_epoch": int(rule.min_epoch),
                "es_patience_checks": int(rule.patience_checks),
                "es_min_delta": float(rule.min_delta),
            }
        )

    audit = pd.DataFrame(audit_rows)
    selected_rows: list[dict] = []

    for (target, variant), g in audit.groupby(["target_line", "variant"], sort=True):
        # Preserve the historical deterministic complexity tie-breakers, then
        # prefer the earlier ES checkpoint if all preceding values tie.
        best = g.sort_values(
            ["selected_metric", "innovation_weight", "rank_weight", "selected_epoch"],
            ascending=[False, True, True, True],
        ).iloc[0]

        historical = _global_best(
            curves[
                (curves["target_line"].astype(str) == str(target))
                & (curves["variant"].astype(str) == str(variant))
            ]
        )

        selected_rows.append(
            {
                "target_line": str(target),
                "variant": str(variant),
                "innovation_weight": float(best.innovation_weight),
                "rank_weight": float(best.rank_weight),
                "epoch": int(best.selected_epoch),
                "source_cv_mean_conditional_auroc": float(best.selected_metric),
                "n_source_folds": 2,
                "selection_mode": "source_cv_early_stopping",
                "stop_epoch": int(best.stop_epoch),
                "stopped_early": bool(best.stopped_early),
                "es_min_epoch": int(rule.min_epoch),
                "es_patience_checks": int(rule.patience_checks),
                "es_min_delta": float(rule.min_delta),
                "global_best_innovation_weight": float(historical.innovation_weight),
                "global_best_rank_weight": float(historical.rank_weight),
                "global_best_epoch": int(historical.epoch),
                "global_best_source_cv_mean_conditional_auroc": float(historical.mean_metric),
                "source_cv_gap_to_global_best": float(
                    historical.mean_metric - best.selected_metric
                ),
            }
        )

    selected = pd.DataFrame(selected_rows)
    return selected, audit


def selection_comparison(global_sel: pd.DataFrame, es_sel: pd.DataFrame) -> pd.DataFrame:
    left = global_sel.rename(
        columns={
            "innovation_weight": "global_innovation_weight",
            "rank_weight": "global_rank_weight",
            "epoch": "global_epoch",
            "source_cv_mean_conditional_auroc": "global_source_cv",
        }
    )
    right = es_sel.rename(
        columns={
            "innovation_weight": "es_innovation_weight",
            "rank_weight": "es_rank_weight",
            "epoch": "es_epoch",
            "source_cv_mean_conditional_auroc": "es_source_cv",
        }
    )
    keep_left = [
        "target_line",
        "variant",
        "global_innovation_weight",
        "global_rank_weight",
        "global_epoch",
        "global_source_cv",
    ]
    keep_right = [
        "target_line",
        "variant",
        "es_innovation_weight",
        "es_rank_weight",
        "es_epoch",
        "es_source_cv",
        "stop_epoch",
        "stopped_early",
        "es_min_epoch",
        "es_patience_checks",
        "es_min_delta",
    ]
    out = left[keep_left].merge(right[keep_right], on=["target_line", "variant"], how="inner")
    out["epoch_reduction"] = out["global_epoch"] - out["es_epoch"]
    out["source_cv_gap_global_minus_es"] = out["global_source_cv"] - out["es_source_cv"]
    return out.sort_values(["target_line", "variant"]).reset_index(drop=True)
