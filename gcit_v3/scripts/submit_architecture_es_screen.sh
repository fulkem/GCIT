#!/usr/bin/env bash
set -euo pipefail

# GCIT architecture search with target-specific, source-only early stopping.
#
# Stage 1: screen all listed architectures on REAL only.
# Stage 2: choose one architecture per held-out target using only its two source
#          contexts, then tune REWIRED/NOGRAPH on that same architecture.
# Stage 3: refit REAL/REWIRED/NOGRAPH on both source contexts for the selected
#          epoch and architecture, then predict the held-out target.
#
# No held-out target future observation is used in architecture/loss/epoch selection.

: "${OBS:?set OBS=/path/to/observed_gene_table.tsv.gz}"
: "${MANIFEST:?set MANIFEST=/path/to/manifest.json}"
: "${REWIRED_ROOT:?set REWIRED_ROOT=/path/to/frozen_rewired_scaffolds}"
: "${OUT:?set OUT=/fresh/output/root}"

GCIT_ROOT=${GCIT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-python}
ARCH_TABLE=${ARCH_TABLE:-$GCIT_ROOT/configs/architectures.tsv}
TARGETS=${TARGETS:-"HCT116 LS174T SW480"}

SLURM_ACCOUNT=${SLURM_ACCOUNT:-ai}
SLURM_QOS=${SLURM_QOS:-ai}
SLURM_GPU_PARTITION=${SLURM_GPU_PARTITION:-ai}
SLURM_GPU_GRES=${SLURM_GPU_GRES:-gpu:1}
SLURM_CPU_PARTITION=${SLURM_CPU_PARTITION:-ai}
N_REAL_WORKERS=${N_REAL_WORKERS:-12}
N_CONTROL_WORKERS=${N_CONTROL_WORKERS:-6}
N_REFIT_WORKERS=${N_REFIT_WORKERS:-7}
SEL_TIME=${SEL_TIME:-12:00:00}
FIT_TIME=${FIT_TIME:-08:00:00}
SEL_MEM=${SEL_MEM:-32G}
FIT_MEM=${FIT_MEM:-32G}

ES_MIN_EPOCH=${ES_MIN_EPOCH:-50}
ES_PATIENCE_CHECKS=${ES_PATIENCE_CHECKS:-10}
ES_MIN_DELTA=${ES_MIN_DELTA:-0.002}

[[ -x "$PYTHON_BIN" ]] || { echo "ERROR: Python not executable: $PYTHON_BIN" >&2; exit 2; }
[[ -s "$ARCH_TABLE" ]] || { echo "ERROR: architecture table missing: $ARCH_TABLE" >&2; exit 3; }
[[ -s "$OBS" ]] || { echo "ERROR: observed table missing: $OBS" >&2; exit 4; }
[[ -s "$MANIFEST" ]] || { echo "ERROR: manifest missing: $MANIFEST" >&2; exit 5; }
[[ ! -e "$OUT/JOB_CHAIN.txt" ]] || { echo "ERROR: OUT already submitted; choose a fresh OUT: $OUT" >&2; exit 6; }

mkdir -p "$OUT/logs" "$OUT/selection/real/runs" "$OUT/selection/controls/runs" "$OUT/refit/runs" "$OUT/freeze"
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"

COMMON_ACCOUNT=()
COMMON_QOS=()
[[ -n "$SLURM_ACCOUNT" ]] && COMMON_ACCOUNT=(-A "$SLURM_ACCOUNT")
[[ -n "$SLURM_QOS" ]] && COMMON_QOS=(--qos="$SLURM_QOS")

# Validate biological inputs once before any GPU jobs are queued.
"$PYTHON_BIN" "$GCIT_ROOT/tools/preflight_inputs.py" \
  --observed-gene-table "$OBS" \
  --processed-manifest "$MANIFEST" \
  --rewired-root "$REWIRED_ROOT"

# Validate architecture configs and freeze the exact search space.
"$PYTHON_BIN" - "$ARCH_TABLE" "$GCIT_ROOT" "$OUT/freeze/architectures_resolved.tsv" <<'PY'
import sys
from kras_gcit.archscreen import read_architecture_table
x=read_architecture_table(sys.argv[1],sys.argv[2])
x.to_csv(sys.argv[3],sep='\t',index=False)
print(x.to_string(index=False))
PY

"$PYTHON_BIN" "$GCIT_ROOT/tools/make_architecture_real_tasks.py" \
  --architecture-table "$ARCH_TABLE" --gcit-root "$GCIT_ROOT" \
  --root "$OUT/selection/real/runs" --out "$OUT/selection/real/tasks.tsv" \
  --targets $TARGETS

N_REAL_TASKS=$(awk 'END{print NR-1}' "$OUT/selection/real/tasks.tsv")
[[ "$N_REAL_TASKS" -gt 0 ]] || { echo "ERROR: no REAL architecture tasks" >&2; exit 7; }

{
  echo "created=$(date -Is)"
  echo "status=post_unblinding_exploratory_architecture_early_stopping"
  echo "gcit_root=$GCIT_ROOT"
  echo "architecture_table=$ARCH_TABLE"
  echo "targets=$TARGETS"
  echo "architecture_selection=REAL_only_target_specific_source_only"
  echo "control_architecture=inherit_REAL_selected_architecture"
  echo "max_epochs=800"
  echo "eval_every=5"
  echo "es_min_epoch=$ES_MIN_EPOCH"
  echo "es_patience_checks=$ES_PATIENCE_CHECKS"
  echo "es_min_delta=$ES_MIN_DELTA"
  echo "n_real_source_tasks=$N_REAL_TASKS"
} > "$OUT/freeze/EXPERIMENT.txt"

REAL_JOBS=()
for W in $(seq 0 $((N_REAL_WORKERS-1))); do
  J=$(sbatch --parsable \
    ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
    -p "$SLURM_GPU_PARTITION" --gres="$SLURM_GPU_GRES" \
    --cpus-per-task=4 --mem="$SEL_MEM" --time="$SEL_TIME" \
    --job-name="gcit_arch_real_${W}" \
    --output="$OUT/logs/real_${W}_%j.out" --error="$OUT/logs/real_${W}_%j.err" \
    --export=ALL,TASK_TSV="$OUT/selection/real/tasks.tsv",WORKER_ID="$W",N_WORKERS="$N_REAL_WORKERS",OBS="$OBS",MANIFEST="$MANIFEST",GCIT_ROOT="$GCIT_ROOT",REWIRED_ROOT="$REWIRED_ROOT",DEVICE=cuda,PYTHON_BIN="$PYTHON_BIN",FAIL_LOG="$OUT/selection/real/worker_failures.tsv" \
    "$GCIT_ROOT/scripts/run_archscreen_selection_worker.sh")
  REAL_JOBS+=("$J")
  echo "real-screen worker $W=$J"
done
REAL_DEP=$(IFS=:; echo "${REAL_JOBS[*]}")

ARCH_SELECT_JOB=$(sbatch --parsable \
  ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
  -p "$SLURM_CPU_PARTITION" --cpus-per-task=2 --mem=8G --time=01:00:00 \
  --dependency="afterany:$REAL_DEP" \
  --job-name=gcit_arch_select \
  --output="$OUT/logs/arch_select_%j.out" --error="$OUT/logs/arch_select_%j.err" \
  --wrap="set -euo pipefail; export PYTHONPATH='$GCIT_ROOT/src:$GCIT_ROOT/tools'; '$PYTHON_BIN' '$GCIT_ROOT/tools/select_architecture_real.py' --tasks '$OUT/selection/real/tasks.tsv' --out-dir '$OUT/selection' --min-epoch '$ES_MIN_EPOCH' --patience-checks '$ES_PATIENCE_CHECKS' --min-delta '$ES_MIN_DELTA'")
echo "architecture selector=$ARCH_SELECT_JOB"

PREP_CONTROL_JOB=$(sbatch --parsable \
  ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
  -p "$SLURM_CPU_PARTITION" --cpus-per-task=2 --mem=4G --time=00:30:00 \
  --dependency="afterok:$ARCH_SELECT_JOB" \
  --job-name=gcit_arch_ctrlprep \
  --output="$OUT/logs/control_prep_%j.out" --error="$OUT/logs/control_prep_%j.err" \
  --wrap="set -euo pipefail; export PYTHONPATH='$GCIT_ROOT/src:$GCIT_ROOT/tools'; '$PYTHON_BIN' '$GCIT_ROOT/tools/make_selected_control_tasks.py' --selected-architectures '$OUT/selection/selected_architectures.tsv' --root '$OUT/selection/controls/runs' --out '$OUT/selection/controls/tasks.tsv'")
echo "control prepare=$PREP_CONTROL_JOB"

CONTROL_JOBS=()
for W in $(seq 0 $((N_CONTROL_WORKERS-1))); do
  J=$(sbatch --parsable \
    ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
    -p "$SLURM_GPU_PARTITION" --gres="$SLURM_GPU_GRES" --cpus-per-task=4 --mem="$SEL_MEM" --time="$SEL_TIME" \
    --dependency="afterok:$PREP_CONTROL_JOB" \
    --job-name="gcit_arch_ctrl_${W}" \
    --output="$OUT/logs/control_${W}_%j.out" --error="$OUT/logs/control_${W}_%j.err" \
    --export=ALL,TASK_TSV="$OUT/selection/controls/tasks.tsv",WORKER_ID="$W",N_WORKERS="$N_CONTROL_WORKERS",OBS="$OBS",MANIFEST="$MANIFEST",GCIT_ROOT="$GCIT_ROOT",REWIRED_ROOT="$REWIRED_ROOT",DEVICE=cuda,PYTHON_BIN="$PYTHON_BIN",FAIL_LOG="$OUT/selection/controls/worker_failures.tsv" \
    "$GCIT_ROOT/scripts/run_archscreen_selection_worker.sh")
  CONTROL_JOBS+=("$J")
  echo "control-screen worker $W=$J"
done
CONTROL_DEP=$(IFS=:; echo "${CONTROL_JOBS[*]}")

CONTROL_SELECT_JOB=$(sbatch --parsable \
  ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
  -p "$SLURM_CPU_PARTITION" --cpus-per-task=2 --mem=8G --time=01:00:00 \
  --dependency="afterany:$CONTROL_DEP" \
  --job-name=gcit_arch_ctrlselect \
  --output="$OUT/logs/control_select_%j.out" --error="$OUT/logs/control_select_%j.err" \
  --wrap="set -euo pipefail; export PYTHONPATH='$GCIT_ROOT/src:$GCIT_ROOT/tools'; '$PYTHON_BIN' '$GCIT_ROOT/tools/select_selected_controls.py' --tasks '$OUT/selection/controls/tasks.tsv' --selected-architectures '$OUT/selection/selected_architectures.tsv' --out-dir '$OUT/selection' --min-epoch '$ES_MIN_EPOCH' --patience-checks '$ES_PATIENCE_CHECKS' --min-delta '$ES_MIN_DELTA'")
echo "control selector=$CONTROL_SELECT_JOB"

PREP_REFIT_JOB=$(sbatch --parsable \
  ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
  -p "$SLURM_CPU_PARTITION" --cpus-per-task=2 --mem=4G --time=00:30:00 \
  --dependency="afterok:$CONTROL_SELECT_JOB" \
  --job-name=gcit_arch_refitprep \
  --output="$OUT/logs/refit_prep_%j.out" --error="$OUT/logs/refit_prep_%j.err" \
  --wrap="set -euo pipefail; export PYTHONPATH='$GCIT_ROOT/src:$GCIT_ROOT/tools'; '$PYTHON_BIN' '$GCIT_ROOT/tools/merge_architecture_selection.py' --real '$OUT/selection/real_selection.tsv' --controls '$OUT/selection/control_selection.tsv' --out '$OUT/selection/selected.tsv'; '$PYTHON_BIN' '$GCIT_ROOT/tools/make_archscreen_refit_tasks.py' --selection '$OUT/selection/selected.tsv' --root '$OUT/refit/runs' --out '$OUT/refit/tasks.tsv'")
echo "refit prepare=$PREP_REFIT_JOB"

REFIT_JOBS=()
for W in $(seq 0 $((N_REFIT_WORKERS-1))); do
  J=$(sbatch --parsable \
    ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
    -p "$SLURM_GPU_PARTITION" --gres="$SLURM_GPU_GRES" --cpus-per-task=4 --mem="$FIT_MEM" --time="$FIT_TIME" \
    --dependency="afterok:$PREP_REFIT_JOB" \
    --job-name="gcit_arch_fit_${W}" \
    --output="$OUT/logs/refit_${W}_%j.out" --error="$OUT/logs/refit_${W}_%j.err" \
    --export=ALL,TASK_TSV="$OUT/refit/tasks.tsv",WORKER_ID="$W",N_WORKERS="$N_REFIT_WORKERS",OBS="$OBS",MANIFEST="$MANIFEST",SELECTION="$OUT/selection/selected.tsv",GCIT_ROOT="$GCIT_ROOT",REWIRED_ROOT="$REWIRED_ROOT",DEVICE=cuda,PYTHON_BIN="$PYTHON_BIN",FAIL_LOG="$OUT/refit/worker_failures.tsv" \
    "$GCIT_ROOT/scripts/run_archscreen_refit_worker.sh")
  REFIT_JOBS+=("$J")
  echo "refit worker $W=$J"
done
REFIT_DEP=$(IFS=:; echo "${REFIT_JOBS[*]}")

AUDIT_SCRIPT="$OUT/freeze/audit_final_outputs.sh"
cat > "$AUDIT_SCRIPT" <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?}" "${PYTHON_BIN:?}" "${GCIT_ROOT:?}"
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"
"$PYTHON_BIN" - "$OUT/selection/selected.tsv" <<'PY'
import sys,pandas as pd
from kras_gcit.archscreen import validate_final_selection
d=pd.read_csv(sys.argv[1],sep='\t'); validate_final_selection(d)
print(d.to_string(index=False))
print('\nPASS: graph variants share one REAL-selected architecture within every target')
PY
N_EXPECTED=$(awk 'END{print NR-1}' "$OUT/refit/tasks.tsv")
N_PRED=$(find "$OUT/refit/runs" -type f -name predictions.tsv.gz | wc -l)
echo "predictions=$N_PRED/$N_EXPECTED"
[[ "$N_PRED" -eq "$N_EXPECTED" ]] || { echo "FAIL: incomplete final predictions" >&2; exit 11; }
BAD=0
while IFS= read -r -d '' f; do
  if [[ ! -s "$f" ]] || ! gzip -t "$f" 2>/dev/null; then echo "BAD: $f"; BAD=$((BAD+1)); fi
done < <(find "$OUT/refit/runs" -type f -name predictions.tsv.gz -print0)
[[ "$BAD" -eq 0 ]] || { echo "FAIL: bad gzip predictions=$BAD" >&2; exit 12; }
if [[ -s "$OUT/refit/worker_failures.tsv" ]]; then cat "$OUT/refit/worker_failures.tsv"; exit 13; fi
echo "PASS: final architecture-selected GCIT predictions complete"
EOS
chmod +x "$AUDIT_SCRIPT"

AUDIT_JOB=$(sbatch --parsable \
  ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
  -p "$SLURM_CPU_PARTITION" --cpus-per-task=2 --mem=4G --time=01:00:00 \
  --dependency="afterany:$REFIT_DEP" \
  --job-name=gcit_arch_audit \
  --output="$OUT/logs/audit_%j.out" --error="$OUT/logs/audit_%j.err" \
  --export=ALL,OUT="$OUT",PYTHON_BIN="$PYTHON_BIN",GCIT_ROOT="$GCIT_ROOT" \
  "$AUDIT_SCRIPT")

cat > "$OUT/JOB_CHAIN.txt" <<EOF
EXPERIMENT=gcit_es_archscreen_v2
STATUS=post_unblinding_exploratory
TARGETS=$TARGETS
ARCH_TABLE=$ARCH_TABLE
N_REAL_SOURCE_TASKS=$N_REAL_TASKS
REAL_JOBS=${REAL_JOBS[*]}
ARCH_SELECT_JOB=$ARCH_SELECT_JOB
PREP_CONTROL_JOB=$PREP_CONTROL_JOB
CONTROL_JOBS=${CONTROL_JOBS[*]}
CONTROL_SELECT_JOB=$CONTROL_SELECT_JOB
PREP_REFIT_JOB=$PREP_REFIT_JOB
REFIT_JOBS=${REFIT_JOBS[*]}
AUDIT_JOB=$AUDIT_JOB
EOF

cat "$OUT/JOB_CHAIN.txt"
echo
echo "Architecture decisions will be written to: $OUT/selection/selected_architectures.tsv"
echo "Final per-target/per-variant selection:        $OUT/selection/selected.tsv"
