from pathlib import Path

import pandas as pd

from kras_gcit.archscreen import (
    read_architecture_table,
    load_architecture_validation_records,
    reciprocal_architecture_curves,
    early_stop_architecture_candidates,
    best_loss_per_architecture_variant,
    choose_architecture_from_real,
    real_final_selection,
    control_final_selection,
    validate_final_selection,
)
from kras_gcit.selection import EarlyStoppingRule


def _write_history(path: Path, peak_epoch: int, base: float, fold_offset: float = 0.0):
    path.mkdir(parents=True, exist_ok=True)
    epochs = list(range(50, 205, 5))
    vals = []
    for e in epochs:
        rise = min(e, peak_epoch) / 10000.0
        drift = max(0, e - peak_epoch) / 200000.0
        vals.append(base + rise + drift + fold_offset)
    pd.DataFrame({"epoch": epochs, "val_mean_conditional_auroc": vals}).to_csv(
        path / "history.tsv", sep="\t", index=False
    )


def test_architecture_table_has_six_uploaded_candidates():
    root = Path(__file__).resolve().parents[1]
    d = read_architecture_table(root / "configs" / "architectures.tsv", root)
    assert set(d.architecture) == {
        "hd64_ged32", "hd64_ged64", "hd128_ged64",
        "hd256_ged32", "hd256_ged64", "hd256_ged128",
    }
    assert len(d) == 6
    assert all(Path(p).is_file() for p in d.config_path)


def test_target_specific_architecture_selection_and_control_inheritance(tmp_path: Path):
    rows = []
    # Architecture A wins REAL, architecture B is deliberately better only on
    # controls. The architecture selector must still choose A because controls
    # are not allowed to choose the model architecture.
    archs = [
        ("A", 64, 32, 0.65),
        ("B", 256, 128, 0.63),
    ]
    for arch, hd, ged, real_base in archs:
        for variant in ("real", "rewired", "nograph"):
            base = real_base if variant == "real" else (0.61 if arch == "A" else 0.72)
            for iw in (0.5, 2.0):
                for train, val, off in (("S1", "S2", 0.0), ("S2", "S1", 0.001)):
                    out = tmp_path / arch / variant / f"iw{iw}" / f"{train}_{val}"
                    _write_history(out, 80 if iw == 2.0 else 60, base + (0.01 if iw == 2.0 else 0), off)
                    rows.append({
                        "target_line": "T", "train_line": train, "val_line": val,
                        "variant": variant, "architecture": arch,
                        "hidden_dim": hd, "gene_embed_dim": ged,
                        "config_path": str(tmp_path / f"{arch}.json"),
                        "innovation_weight": iw, "rank_weight": 0.25,
                        "out": str(out),
                    })
        (tmp_path / f"{arch}.json").write_text("{}\n")

    tasks = tmp_path / "tasks.tsv"
    pd.DataFrame(rows).to_csv(tasks, sep="\t", index=False)
    _, records = load_architecture_validation_records(tasks)
    curves = reciprocal_architecture_curves(records)
    audit = early_stop_architecture_candidates(curves, EarlyStoppingRule(50, 10, 0.002))
    best = best_loss_per_architecture_variant(audit)
    ranking, selected = choose_architecture_from_real(best)

    assert selected.iloc[0].architecture == "A"
    assert ranking.sort_values("architecture_rank").iloc[0].architecture == "A"

    real = real_final_selection(best, selected)
    # Pretend the same audit came from a control-only stage; the helper must
    # filter controls to the already REAL-selected architecture A.
    controls = control_final_selection(audit[audit.variant != "real"].copy(), selected)
    final = pd.concat([real, controls], ignore_index=True)
    validate_final_selection(final)
    assert set(final.architecture) == {"A"}
    assert set(final.variant) == {"real", "rewired", "nograph"}


def test_tie_break_prefers_smaller_architecture():
    d = pd.DataFrame([
        {"target_line":"T","architecture":"large","hidden_dim":256,"gene_embed_dim":128,"variant":"real","config_path":"large.json","innovation_weight":1.0,"rank_weight":0.0,"selected_epoch":80,"selected_metric":0.65,"stop_epoch":130,"stopped_early":True,"es_min_epoch":50,"es_patience_checks":10,"es_min_delta":0.002},
        {"target_line":"T","architecture":"small","hidden_dim":64,"gene_embed_dim":32,"variant":"real","config_path":"small.json","innovation_weight":1.0,"rank_weight":0.0,"selected_epoch":80,"selected_metric":0.65,"stop_epoch":130,"stopped_early":True,"es_min_epoch":50,"es_patience_checks":10,"es_min_delta":0.002},
    ])
    ranking, selected = choose_architecture_from_real(d)
    assert selected.iloc[0].architecture == "small"
    assert ranking.sort_values("architecture_rank").iloc[0].architecture == "small"
