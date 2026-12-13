#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from kras_gcit.config import FrozenConfig
from kras_gcit.selection import (
    EarlyStoppingRule,
    load_source_validation_records,
    reciprocal_mean_curves,
    select_early_stopping,
    select_global_max,
    selection_comparison,
)


def main():
    cfg = FrozenConfig()
    ap = argparse.ArgumentParser(
        description=(
            "Zero-training replay of GCIT source-only early stopping on existing "
            "history.tsv files.  Writes early-stopped selection, historical global-max "
            "selection, candidate audit, reciprocal mean curves, and a direct comparison."
        )
    )
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-epoch", type=int, default=cfg.source_es_min_epoch)
    ap.add_argument("--patience-checks", type=int, default=cfg.source_es_patience_checks)
    ap.add_argument("--min-delta", type=float, default=cfg.source_es_min_delta)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _, records = load_source_validation_records(a.tasks)
    curves = reciprocal_mean_curves(records)
    rule = EarlyStoppingRule(a.min_epoch, a.patience_checks, a.min_delta)

    es, audit = select_early_stopping(curves, rule)
    glob = select_global_max(curves)
    comp = selection_comparison(glob, es)

    curves.to_csv(out / "reciprocal_source_cv_curves.tsv", sep="\t", index=False)
    audit.to_csv(out / "early_stopping_candidates.tsv", sep="\t", index=False)
    es.to_csv(out / "selected_early_stopping.tsv", sep="\t", index=False)
    glob.to_csv(out / "selected_global_max.tsv", sep="\t", index=False)
    comp.to_csv(out / "selection_comparison.tsv", sep="\t", index=False)

    print("=== EARLY-STOPPING SELECTION ===")
    print(es.to_string(index=False))
    print()
    print("=== GLOBAL-MAX VS EARLY STOPPING ===")
    print(comp.to_string(index=False))
    print()
    print(f"wrote: {out}")


if __name__ == "__main__":
    main()
