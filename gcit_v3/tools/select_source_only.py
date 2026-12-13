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
)


def main():
    cfg = FrozenConfig()
    ap = argparse.ArgumentParser(
        description=(
            "Select GCIT loss weights/epoch using source-only reciprocal validation. "
            "The default mode applies an early-stopping checkpoint rule to the "
            "mean reciprocal-source validation curve; target future outcomes are never read."
        )
    )
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["early_stop", "global_max"], default="early_stop")
    ap.add_argument("--min-epoch", type=int, default=cfg.source_es_min_epoch)
    ap.add_argument("--patience-checks", type=int, default=cfg.source_es_patience_checks)
    ap.add_argument("--min-delta", type=float, default=cfg.source_es_min_delta)
    ap.add_argument(
        "--audit-out",
        help="Candidate-level early-stopping audit TSV (default: next to --out).",
    )
    a = ap.parse_args()

    _, records = load_source_validation_records(a.tasks)
    curves = reciprocal_mean_curves(records)
    if curves.empty:
        raise SystemExit("no epochs are supported by both reciprocal source folds")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if a.mode == "global_max":
        selected = select_global_max(curves)
        selected.to_csv(out_path, sep="\t", index=False)
        print(selected.to_string(index=False))
        return

    rule = EarlyStoppingRule(
        min_epoch=a.min_epoch,
        patience_checks=a.patience_checks,
        min_delta=a.min_delta,
    )
    selected, audit = select_early_stopping(curves, rule)
    audit_path = Path(a.audit_out) if a.audit_out else out_path.with_name("early_stopping_candidates.tsv")
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    selected.to_csv(out_path, sep="\t", index=False)
    audit.to_csv(audit_path, sep="\t", index=False)

    print(selected.to_string(index=False))
    print()
    print(f"candidate audit: {audit_path}")
    print(
        "rule: min_epoch=%d patience_checks=%d min_delta=%g"
        % (rule.min_epoch, rule.patience_checks, rule.min_delta)
    )


if __name__ == "__main__":
    main()
