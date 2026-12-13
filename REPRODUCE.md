# Reproduction and verification guide

This guide distinguishes operations supported by the distributed source and aggregate results from operations that require original inputs that are not distributed. The 216 production runs were completed in the original compute environment.

## 1. Verify the software snapshot

Run from the repository root. `sha256sum` is a GNU utility. MacOS users can substitute `shasum -a 256 -c` for the three checksum commands.

```bash
sha256sum -c SHA256SUMS
sha256sum -c provenance/frozen_training_code.sha256
sha256sum -c provenance/analysis_scripts.sha256
```

These commands check distributed file identity. The training manifest covers 17 source/configuration files. It is not a manifest of a complete installation or all experiment inputs. The two analysis hashes check the distributed direction-audit and consolidation scripts.

## 2. Results-only verification (no graph inputs or model weights)

Dataset identifier: https://doi.org/10.5281/zenodo.25163898. The supplied record information establishes DOI reservation.

Extract the dataset into a directory containing `README.md`, `SHA256SUMS` and the `results/` tree. If the deposit contains separate `data.zip`, `results.zip` and `logs.zip` files, extract them so their original directory layout matches the paths in the dataset manifest. The verifier expects the **extracted dataset root**, not a ZIP archive. Do not replace the dataset manifest with newly computed hashes to bypass a failure.

From the software repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy
export RESULTS_DIR=/absolute/path/to/extracted/results-deposit
python verify_results_deposit.py "$RESULTS_DIR"
python verify_deposited_statistics.py "$RESULTS_DIR"
```

The first helper verifies the included file hashes and eight key table row counts. The second verifies the 103 included original evaluation files against the frozen 110-file manifest, checks the seven documented neglections, recomputes the 270 paired PW–ST and 540 graph-contrast exact sign-flip tests from saved seed scores, checks BH corrections and baseline maxima, and checks edge-error/configuration-model arithmetic from saved aggregates. It does not recompute conditional AUROC from gene-level predictions, bootstrap intervals or permutation nulls.

### Regenerate the numerical manuscript tables

Choose an output path that does not exist. The following reads the saved publication tables and observed-direction QC directly from the dataset:

```bash
python gcit_manuscript_numbers_v2/build_numbers.py \
  --publication "$RESULTS_DIR/results/publication_tables_v1" \
  --direction "$RESULTS_DIR/results/response_direction_v1" \
  --out ./replayed_manuscript_numbers
```

Expected marker: `MANUSCRIPT_NUMBERS_PASS 349 numeric cells`. The renderer verifies 11 source files and allows only documented, tightly bounded numerical serialization differences for the KRAS table. It writes a ledger, LaTeX macros/tables and an audit report. It does not check manuscript prose or compile the paper. Both this command and the results verification commands were exercised against the preserved candidate dataset.

The original direct PW–ST comparison can also be rerun with the distributed evaluator from the stored seed tables:

```bash
PYTHONPATH="$PWD/gcit_eval_v1:$PWD/gcit_v3/src:$PWD/gcit_v3/tools:$PWD/gcit_v3/integrated" \
  python gcit_eval_v1/compare_methods.py \
  --temporal "$RESULTS_DIR/results/fresh_evaluation_v2/temporal" \
  --out ./replayed_method_comparison
```

Expected: `METHOD_COMPARISON_PASS 270 cells`. The two output tables can be compared by keys and numerical values to `results/fresh_evaluation_v2/methods/` in the dataset. Serialization need not be byte-identical.

## 3. Software installation and regression tests

For full software tests or conditional model reconstruction, create a separate environment with Python 3.11 and a compatible PyTorch build (the original recorded environment used PyTorch 2.7.1+cu126). A CPU installation can be used for tests. The production runs used compute-node resources. The requirements file is not a complete pinned cross-platform environment specification. Consult `provenance/python_packages.txt` for original versions.

```bash
python3.11 -m venv "$HOME/.venvs/gcit-model"
source "$HOME/.venvs/gcit-model/bin/activate"
python -m pip install -r requirements-release.txt
cp project.env.example project.env
export PROJECT="$PWD"
export GCIT_PY_ENV="$VIRTUAL_ENV"
source project.env
(cd gcit_v3 && python -m pytest -q)
```

Install a hardware-appropriate PyTorch build separately if needed. The 55-test result in `provenance/release_candidate_validation.json` was obtained on the existing environment. Passing this suite is not proof of full input reconstruction. The repository also contains historical utilities. Do not use the architecture-selection launchers for the fixed production study.

## 4. Conditional reconstruction from original inputs (not a standalone public replay)

The following is a source-level reconstruction recipe, not a validated fresh-machine run. It requires access to the exact underlying resources, sufficient storage/compute, and matching dependency versions. The aggregate-results deposit does not supply these resources or predictions. If a resource cannot be obtained, the exact study cannot be independently replayed with the distributed files alone. Substituting current snapshots would create a different experiment.

### 4.1 Acquire and verify resources

Use a new checkout/workspace with empty `data/` and `results/`. Run the shell commands on a GNU/Linux system from the root with the environment from section 3 active. The acquisition scripts do not guarantee historical bytes. The GEO downloader can overwrite files, so never point it at an archived directory.

```bash
bash gcit_v3/integrated/download_geo.sh "$DATA/geo"
bash gcit_fresh_metadata/download_resources.sh "$DATA"
(cd "$DATA/geo" && sha256sum -c "$PROJECT/provenance/geo_SHA256SUMS")
```

The resource script requests GENCODE v43, HGNC, STRING 12.0, HIPPIE 2.3, BioGRID 4.4.240, OmniPath and IntAct. HGNC, OmniPath and IntAct download URLs are mutable. The exact hashes and original URLs are listed in `provenance/input_sources.tsv`. Verify them before proceeding. The two rows without URLs are derived outputs (imported counts and original download log), not acquisition targets. GEO SOFT and generated metadata may change, so investigate discrepancies and document any nonidentical inputs rather than calling them an exact replay.

```bash
python - <<'PYCODE'
import csv, hashlib
from pathlib import Path
with open('provenance/input_sources.tsv') as f:
    for row in csv.DictReader(f, delimiter='\t'):
        if not row['url']:
            continue
        path = Path(row['path'])
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != row['sha256']:
            raise SystemExit(f'Frozen source mismatch: {path}')
        print('OK', path)
PYCODE
```

A hash mismatch or unavailable resource blocks an **exact** reconstruction. Archived snapshots are not distributed by this repository. The acquisition script's download report records the new run; it is not necessarily byte-identical to the original timestamp/path-dependent report.

### 4.2 Standardization, mapping and fold construction

Run from the repository root. The included sample manifests use paths relative to that root. `make_exact_mapping.py` is a release adapter that was tested on a small fixture, not independently validated on a full raw-to-results way. The original experiment used exact versioned GENCODE identifiers. No endpoint samples enter temporal preparation.

```bash
python gcit_standardize_geo_v3.py --geo "$DATA/geo" --out "$DATA/standardized_v3"
python gcit_fresh_metadata/verify_metadata.py --data "$DATA" --manifests "$PROJECT/gcit_fresh_metadata" --gtf "$DATA/mapping/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz"
python make_exact_mapping.py --gtf "$DATA/mapping/gencode.v43.chr_patch_hapl_scaff.annotation.gtf.gz" --standardized "$DATA/standardized_v3" --out "$DATA/mapping/exact_mapping.tsv"
python gcit_v3/integrated/import_counts.py --samples gcit_fresh_metadata/longitudinal_samples.tsv --mapping "$DATA/mapping/exact_mapping.tsv" --out "$DATA/imported/longitudinal_counts.tsv"
python gcit_build_fresh_edges.py --data "$DATA" --counts "$DATA/imported/longitudinal_counts.tsv" --out "$DATA/edges_fresh_v1"
python gcit_v3/integrated/prepare.py --counts "$DATA/imported/longitudinal_counts.tsv" --samples gcit_fresh_metadata/longitudinal_samples.tsv --edges-dir "$DATA/edges_fresh_v1" --out "$DATA/prepared_threefold"
python gcit_v3/integrated/check_fresh.py --counts "$DATA/imported/longitudinal_counts.tsv" --samples gcit_fresh_metadata/longitudinal_samples.tsv --edges-dir "$DATA/edges_fresh_v1" --prepared "$DATA/prepared_threefold"
```

Compare the imported count hash in `input_sources.tsv`, graph hashes in `frozen_graph_outputs.sha256` (paths relative to the checkout) and the relevant prepared-file fingerprints in `frozen_prepared_SHA256SUMS` (paths relative to `data/`). JSON and gzip headers can contain environment-specific metadata. Byte equality is not always expected across reconstructions. Record differences and verify numerical content, without modifying the reference manifests. The prepared NPZ arrays and frozen rewires themselves are not distributed.

### 4.3 Rewired controls and production training

The preflight wrapper runs the fresh gate, regression tests, `tools/build_rewired_scaffolds.py` and `tools/preflight_inputs.py` for all three folds, then generates a new fixed task manifest. The 195 archived rewired arrays (180 production and 15 selection-seed controls) are not supplied. Regenerating rewires is not proof of historical bitwise identity.

```bash
export OUT="$PROJECT/results/fresh_loco_staged"
export PYTHON_BIN="$(command -v python)"
bash gcit_v3/integrated/preflight.sh "$DATA/prepared_threefold" "$OUT"
```

After `PREFLIGHT_PASS`, run task IDs 0–215, each once, using a suitable local scheduler and the new `tasks.tsv`. For example, a single GPU task is:

```bash
python gcit_v3/integrated/run_task.py --root "$OUT" --task-id 0 --device cuda
```

`gcit_v3/integrated/slurm_task.sh` is an optional Slurm array worker; set `GCIT_ROOT`, `OUT` and `PYTHON_BIN` and choose resource requests for the local system. The example above does not launch all 216 fits. `provenance/frozen_tasks.tsv` and `frozen_selection.tsv` are historical records with relative paths, not live task inputs. Do not use them instead of the newly generated task list.

After all tasks complete:

```bash
python gcit_v3/integrated/audit.py --root "$OUT"
```

### 4.4 Evaluation and diagnostics

The production endpoint evaluation uses deposited differential-expression statistics, not a new DESeq2 fit. Prepare them after input verification and keep them separate from temporal fitting.

```bash
python gcit_prepare_endpoint_eval.py --data "$DATA" --out "$DATA/endpoints_eval_v1"
bash gcit_eval_v1/run_evaluation_v2.sh "$PROJECT/results/fresh_evaluation_v2"
python gcit_topological_excess.py --root "$OUT" --prepared "$DATA/prepared_threefold" --evaluation "$PROJECT/results/fresh_evaluation_v2" --out "$PROJECT/results/topological_excess_v1"
```

The wrapper expects `OUT` from section 4.3 and an active `project.env` with `GCIT_PROJECT_ENV` and `GCIT_PY_ENV` pointing to the local environment. In particular, `gcit_eval_v1` must precede the historical tool modules on the Python import path. The evaluation wrapper sets this order. Some final release-gate utilities require original run/log naming conventions. They are archived-analysis tools, not guaranteed portable entry points. The original signed-response QC requires imported counts, the annotation table, prepared graphs and evaluated endpoint files. See its [README](gcit_direction_audit_v1/README.md).

## 5. Private archive operations (not required for the results-only checks)

The original consolidation utility, `gcit_publication_v1/summarize_results.py`, requires the complete private publication-results archive and its 110-file manifest. The accompanying aggregate dataset includes 103 of these artifacts. Six gene-transition timing tables and one audit stamp are omitted. Creating a tarball of the reduced dataset does not satisfy this contract. The original private archive and full input archive are not distributed, and no access service is promised. The consolidation script is retained for transparency. Use sections 1–2 for verification supported by the available code and results.

See [RELEASE_GATE.md](RELEASE_GATE.md) for validation scope and [THIRD_PARTY.md](THIRD_PARTY.md) for input sources and rights.
