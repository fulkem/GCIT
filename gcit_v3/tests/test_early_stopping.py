from pathlib import Path

import pandas as pd
import pytest

from kras_gcit.selection import (
    EarlyStoppingRule,
    early_stop_curve,
    load_source_validation_records,
    reciprocal_mean_curves,
    select_early_stopping,
    select_global_max,
    selection_comparison,
)


def _curve(points):
    return pd.DataFrame(points, columns=["epoch", "mean_metric"])


def test_early_stopping_selects_plateau_checkpoint():
    # Best meaningful improvement occurs at 80. Ten 5-epoch non-improving
    # checks then stop at 130, reproducing the intended patience semantics.
    pts = [(e, 0.60) for e in range(50, 135, 5)]
    scores = {50: 0.610, 55: 0.620, 60: 0.630, 65: 0.640, 70: 0.650,
              75: 0.655, 80: 0.660}
    pts = [(e, scores.get(e, 0.6608)) for e, _ in pts]
    d = early_stop_curve(_curve(pts), EarlyStoppingRule(50, 10, 0.002))
    assert d.selected_epoch == 80
    assert d.stop_epoch == 130
    assert d.stopped_early is False  # 130 is the last supplied point here.


def test_early_stopping_marks_early_when_history_continues():
    pts = [(50, 0.61), (55, 0.62), (60, 0.63), (65, 0.64), (70, 0.65), (75, 0.655), (80, 0.66)]
    pts += [(e, 0.6608) for e in range(85, 205, 5)]
    d = early_stop_curve(_curve(pts), EarlyStoppingRule(50, 10, 0.002))
    assert d.selected_epoch == 80
    assert d.stop_epoch == 130
    assert d.stopped_early is True


def test_meaningful_improvement_resets_patience():
    pts = [
        (50, 0.600),
        (55, 0.601),  # below delta
        (60, 0.603),  # > 0.600 + 0.002: reset
        (65, 0.604),
        (70, 0.606),  # > 0.603 + 0.002: reset
        (75, 0.6065),
        (80, 0.6066),
        (85, 0.6067),
    ]
    d = early_stop_curve(_curve(pts), EarlyStoppingRule(50, 3, 0.002))
    assert d.selected_epoch == 70
    assert d.stop_epoch == 85


def test_warmup_prevents_epoch_below_minimum():
    pts = [(1, 0.90), (5, 0.80), (50, 0.60), (55, 0.59), (60, 0.58)]
    d = early_stop_curve(_curve(pts), EarlyStoppingRule(50, 2, 0.002))
    assert d.selected_epoch == 50
    assert d.stop_epoch == 60


def test_reciprocal_histories_and_selector(tmp_path: Path):
    rows = []
    for iw, peak_epoch, base in [(0.5, 60, 0.60), (2.0, 80, 0.62)]:
        for train, val, offset in [("A", "B", 0.0), ("B", "A", 0.002)]:
            out = tmp_path / f"iw{iw}" / f"{train}_{val}"
            out.mkdir(parents=True)
            epochs = list(range(50, 155, 5))
            metrics = []
            for e in epochs:
                rise = min(e, peak_epoch) / 10000.0
                # Tiny post-peak drift is below min_delta and should not reset patience.
                drift = max(0, e - peak_epoch) / 100000.0
                metrics.append(base + rise + drift + offset)
            pd.DataFrame(
                {"epoch": epochs, "val_mean_conditional_auroc": metrics}
            ).to_csv(out / "history.tsv", sep="\t", index=False)
            rows.append(
                {
                    "target_line": "T",
                    "train_line": train,
                    "val_line": val,
                    "variant": "real",
                    "innovation_weight": iw,
                    "rank_weight": 0.25,
                    "out": str(out),
                }
            )

    tasks = tmp_path / "tasks.tsv"
    pd.DataFrame(rows).to_csv(tasks, sep="\t", index=False)
    _, records = load_source_validation_records(tasks)
    curves = reciprocal_mean_curves(records)
    assert set(curves.n_source_folds) == {2}

    rule = EarlyStoppingRule(50, 10, 0.002)
    es, audit = select_early_stopping(curves, rule)
    glob = select_global_max(curves)
    comp = selection_comparison(glob, es)

    assert len(es) == 1
    assert len(audit) == 2
    assert float(es.iloc[0].innovation_weight) == 2.0
    assert int(es.iloc[0].epoch) >= 50
    assert len(comp) == 1


def test_nonreciprocal_tasks_fail_closed(tmp_path: Path):
    out1 = tmp_path / "a"; out2 = tmp_path / "b"
    out1.mkdir(); out2.mkdir()
    hist = pd.DataFrame({"epoch": [50], "val_mean_conditional_auroc": [0.6]})
    hist.to_csv(out1 / "history.tsv", sep="\t", index=False)
    hist.to_csv(out2 / "history.tsv", sep="\t", index=False)
    tasks = pd.DataFrame(
        [
            {"target_line": "T", "train_line": "A", "val_line": "B", "variant": "real", "innovation_weight": 1.0, "rank_weight": 0.0, "out": str(out1)},
            {"target_line": "T", "train_line": "C", "val_line": "B", "variant": "real", "innovation_weight": 1.0, "rank_weight": 0.0, "out": str(out2)},
        ]
    )
    path = tmp_path / "tasks.tsv"
    tasks.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="not reciprocal"):
        load_source_validation_records(path)
