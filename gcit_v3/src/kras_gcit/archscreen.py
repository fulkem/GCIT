from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .selection import EarlyStoppingRule, early_stop_curve

ARCH_CANDIDATE_KEYS = [
    "target_line",
    "architecture",
    "hidden_dim",
    "gene_embed_dim",
    "variant",
    "innovation_weight",
    "rank_weight",
]


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def read_architecture_table(path: str | Path, gcit_root: str | Path | None = None) -> pd.DataFrame:
    path = Path(path)
    d = pd.read_csv(path, sep="\t")
    _require_columns(d, ["architecture", "hidden_dim", "gene_embed_dim", "config_relpath"], "architecture table")
    if d.empty:
        raise ValueError("architecture table is empty")
    if d["architecture"].duplicated().any():
        dup = sorted(d.loc[d["architecture"].duplicated(keep=False), "architecture"].astype(str).unique())
        raise ValueError(f"duplicate architecture names: {dup}")
    if d[["hidden_dim", "gene_embed_dim"]].duplicated().any():
        raise ValueError("duplicate hidden_dim/gene_embed_dim architecture coordinates")
    d = d.copy()
    d["hidden_dim"] = pd.to_numeric(d["hidden_dim"], errors="raise").astype(int)
    d["gene_embed_dim"] = pd.to_numeric(d["gene_embed_dim"], errors="raise").astype(int)
    if (d[["hidden_dim", "gene_embed_dim"]] <= 0).any().any():
        raise ValueError("architecture dimensions must be positive")
    root = Path(gcit_root).resolve() if gcit_root is not None else path.parent.parent.resolve()
    d["config_path"] = [str((root / str(p)).resolve()) for p in d["config_relpath"]]
    missing = [p for p in d["config_path"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"missing architecture config files: {missing}")
    return d


def load_architecture_validation_records(tasks_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tasks_path = Path(tasks_path)
    tasks = pd.read_csv(tasks_path, sep="\t")
    required = ARCH_CANDIDATE_KEYS + ["train_line", "val_line", "config_path", "out"]
    _require_columns(tasks, required, "architecture-screen tasks table")
    if tasks.empty:
        raise ValueError("architecture-screen tasks table is empty")

    pair_keys = ARCH_CANDIDATE_KEYS
    for keys, group in tasks.groupby(pair_keys, sort=False):
        if len(group) != 2:
            raise ValueError(f"candidate {keys} must have exactly two reciprocal source tasks; found {len(group)}")
        pairs = {(str(r.train_line), str(r.val_line)) for r in group.itertuples()}
        if len(pairs) != 2 or not all((b, a) in pairs for a, b in pairs):
            raise ValueError(f"candidate {keys} source tasks are not reciprocal: {sorted(pairs)}")
        if group["config_path"].nunique() != 1:
            raise ValueError(f"candidate {keys} has inconsistent config paths")

    records: list[dict] = []
    for _, row in tasks.iterrows():
        hp = Path(str(row["out"])) / "history.tsv"
        if not hp.exists():
            raise FileNotFoundError(f"missing source history: {hp}")
        h = pd.read_csv(hp, sep="\t")
        _require_columns(h, ["epoch", "val_mean_conditional_auroc"], str(hp))
        epoch = pd.to_numeric(h["epoch"], errors="coerce")
        metric = pd.to_numeric(h["val_mean_conditional_auroc"], errors="coerce")
        keep = np.isfinite(epoch) & np.isfinite(metric)
        hh = pd.DataFrame({"epoch": epoch[keep].astype(int), "metric": metric[keep].astype(float)})
        if hh.empty:
            raise ValueError(f"no finite validation metrics in {hp}")
        if hh["epoch"].duplicated().any():
            raise ValueError(f"duplicate validation epochs in {hp}")
        fold_id = f"{row['train_line']}__to__{row['val_line']}"
        base = {k: row[k] for k in ARCH_CANDIDATE_KEYS}
        base.update({
            "train_line": str(row["train_line"]),
            "val_line": str(row["val_line"]),
            "fold_id": fold_id,
            "config_path": str(row["config_path"]),
            "history_path": str(hp),
        })
        for rec in hh.to_dict("records"):
            records.append({**base, **rec})
    return tasks, pd.DataFrame(records)


def reciprocal_architecture_curves(records: pd.DataFrame) -> pd.DataFrame:
    _require_columns(records, ARCH_CANDIDATE_KEYS + ["epoch", "metric", "fold_id", "config_path"], "architecture records")
    if records.empty:
        raise ValueError("architecture source-validation records are empty")
    dup_keys = ARCH_CANDIDATE_KEYS + ["fold_id", "epoch"]
    if records.duplicated(dup_keys).any():
        raise ValueError("duplicate architecture source fold/epoch records detected")
    agg = (
        records.groupby(ARCH_CANDIDATE_KEYS + ["config_path", "epoch"], as_index=False)
        .agg(mean_metric=("metric", "mean"), n_source_folds=("fold_id", "nunique"))
        .sort_values(ARCH_CANDIDATE_KEYS + ["epoch"])
        .reset_index(drop=True)
    )
    return agg[agg["n_source_folds"] == 2].copy()


def early_stop_architecture_candidates(curves: pd.DataFrame, rule: EarlyStoppingRule) -> pd.DataFrame:
    rule.validate()
    rows: list[dict] = []
    group_keys = ARCH_CANDIDATE_KEYS + ["config_path"]
    for keys, g in curves.groupby(group_keys, sort=True):
        vals = dict(zip(group_keys, keys))
        decision = early_stop_curve(g[["epoch", "mean_metric"]], rule)
        raw = g.sort_values(["mean_metric", "epoch"], ascending=[False, True]).iloc[0]
        rows.append({
            **vals,
            "selected_epoch": int(decision.selected_epoch),
            "selected_metric": float(decision.selected_metric),
            "stop_epoch": int(decision.stop_epoch),
            "stopped_early": bool(decision.stopped_early),
            "candidate_global_best_epoch": int(raw.epoch),
            "candidate_global_best_metric": float(raw.mean_metric),
            "candidate_metric_gap_to_global": float(raw.mean_metric - decision.selected_metric),
            "es_min_epoch": int(rule.min_epoch),
            "es_patience_checks": int(rule.patience_checks),
            "es_min_delta": float(rule.min_delta),
            "n_source_folds": 2,
        })
    return pd.DataFrame(rows)


def best_loss_per_architecture_variant(candidate_audit: pd.DataFrame) -> pd.DataFrame:
    required = ARCH_CANDIDATE_KEYS + ["config_path", "selected_epoch", "selected_metric", "stop_epoch"]
    _require_columns(candidate_audit, required, "candidate audit")
    rows = []
    keys = ["target_line", "architecture", "hidden_dim", "gene_embed_dim", "variant", "config_path"]
    for _, g in candidate_audit.groupby(keys, sort=True):
        b = g.sort_values(
            ["selected_metric", "innovation_weight", "rank_weight", "selected_epoch"],
            ascending=[False, True, True, True],
        ).iloc[0]
        rows.append(b.to_dict())
    return pd.DataFrame(rows)


def choose_architecture_from_real(best_by_arch_variant: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one architecture per held-out target using REAL source CV only.

    This is intentionally target-specific: the future observations of the target
    under evaluation never enter its architecture choice.  REWIRED/NOGRAPH do
    not participate in architecture selection; they inherit the REAL-selected
    architecture and are tuned only for loss weights/stopping epoch.
    """
    _require_columns(
        best_by_arch_variant,
        ["target_line", "architecture", "hidden_dim", "gene_embed_dim", "variant", "config_path", "selected_metric", "selected_epoch"],
        "best-by-architecture table",
    )
    real = best_by_arch_variant[best_by_arch_variant["variant"].astype(str) == "real"].copy()
    if real.empty:
        raise ValueError("no REAL architecture candidates available")
    ranks = []
    selected = []
    for target, g in real.groupby("target_line", sort=True):
        r = g.sort_values(
            ["selected_metric", "hidden_dim", "gene_embed_dim", "selected_epoch", "innovation_weight", "rank_weight"],
            ascending=[False, True, True, True, True, True],
        ).copy()
        r["architecture_rank"] = np.arange(1, len(r) + 1)
        ranks.append(r)
        b = r.iloc[0]
        selected.append({
            "target_line": str(target),
            "architecture": str(b.architecture),
            "hidden_dim": int(b.hidden_dim),
            "gene_embed_dim": int(b.gene_embed_dim),
            "config_path": str(b.config_path),
            "architecture_source_cv": float(b.selected_metric),
            "architecture_selection_variant": "real",
            "architecture_selection_mode": "target_specific_source_only_real_es",
            "real_innovation_weight": float(b.innovation_weight),
            "real_rank_weight": float(b.rank_weight),
            "real_epoch": int(b.selected_epoch),
            "real_stop_epoch": int(b.stop_epoch),
            "es_min_epoch": int(b.es_min_epoch),
            "es_patience_checks": int(b.es_patience_checks),
            "es_min_delta": float(b.es_min_delta),
        })
    return pd.concat(ranks, ignore_index=True), pd.DataFrame(selected)


def real_final_selection(best_by_arch_variant: pd.DataFrame, selected_architectures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in selected_architectures.itertuples(index=False):
        g = best_by_arch_variant[
            (best_by_arch_variant["target_line"].astype(str) == str(s.target_line))
            & (best_by_arch_variant["architecture"].astype(str) == str(s.architecture))
            & (best_by_arch_variant["variant"].astype(str) == "real")
        ]
        if len(g) != 1:
            raise ValueError(f"expected one REAL selected row for {s.target_line}/{s.architecture}; found {len(g)}")
        b = g.iloc[0]
        rows.append({
            "target_line": str(s.target_line), "variant": "real",
            "architecture": str(s.architecture), "hidden_dim": int(s.hidden_dim),
            "gene_embed_dim": int(s.gene_embed_dim), "config_path": str(s.config_path),
            "innovation_weight": float(b.innovation_weight), "rank_weight": float(b.rank_weight),
            "epoch": int(b.selected_epoch), "source_cv_mean_conditional_auroc": float(b.selected_metric),
            "n_source_folds": 2, "selection_mode": "architecture_real_source_cv_early_stopping",
            "stop_epoch": int(b.stop_epoch), "stopped_early": bool(b.stopped_early),
            "es_min_epoch": int(b.es_min_epoch), "es_patience_checks": int(b.es_patience_checks),
            "es_min_delta": float(b.es_min_delta), "architecture_source_cv": float(s.architecture_source_cv),
        })
    return pd.DataFrame(rows)


def control_final_selection(control_candidate_audit: pd.DataFrame, selected_architectures: pd.DataFrame) -> pd.DataFrame:
    best = best_loss_per_architecture_variant(control_candidate_audit)
    rows = []
    for s in selected_architectures.itertuples(index=False):
        for variant in ("rewired", "nograph"):
            g = best[
                (best["target_line"].astype(str) == str(s.target_line))
                & (best["architecture"].astype(str) == str(s.architecture))
                & (best["variant"].astype(str) == variant)
            ]
            if len(g) != 1:
                raise ValueError(f"expected one {variant} selected row for {s.target_line}/{s.architecture}; found {len(g)}")
            b = g.iloc[0]
            rows.append({
                "target_line": str(s.target_line), "variant": variant,
                "architecture": str(s.architecture), "hidden_dim": int(s.hidden_dim),
                "gene_embed_dim": int(s.gene_embed_dim), "config_path": str(s.config_path),
                "innovation_weight": float(b.innovation_weight), "rank_weight": float(b.rank_weight),
                "epoch": int(b.selected_epoch), "source_cv_mean_conditional_auroc": float(b.selected_metric),
                "n_source_folds": 2, "selection_mode": "control_source_cv_early_stopping_on_real_selected_architecture",
                "stop_epoch": int(b.stop_epoch), "stopped_early": bool(b.stopped_early),
                "es_min_epoch": int(b.es_min_epoch), "es_patience_checks": int(b.es_patience_checks),
                "es_min_delta": float(b.es_min_delta), "architecture_source_cv": float(s.architecture_source_cv),
            })
    return pd.DataFrame(rows)


def validate_final_selection(selection: pd.DataFrame, targets: Iterable[str] | None = None) -> None:
    _require_columns(selection, ["target_line", "variant", "architecture", "config_path", "epoch", "innovation_weight", "rank_weight"], "final selection")
    expected_variants = {"real", "rewired", "nograph"}
    if targets is None:
        targets = sorted(selection["target_line"].astype(str).unique())
    for target in targets:
        g = selection[selection["target_line"].astype(str) == str(target)]
        if set(g["variant"].astype(str)) != expected_variants or len(g) != 3:
            raise ValueError(f"target {target} does not have exactly REAL/REWIRED/NOGRAPH rows")
        if g["architecture"].nunique() != 1 or g["config_path"].nunique() != 1:
            raise ValueError(f"target {target} graph variants do not share one selected architecture")
        if (pd.to_numeric(g["epoch"], errors="raise") < 1).any():
            raise ValueError(f"target {target} has invalid selected epoch")
