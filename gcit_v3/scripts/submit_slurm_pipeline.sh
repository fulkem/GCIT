#!/bin/bash
set -euo pipefail

: "${OBS:?set OBS=/path/to/observed_gene_table.tsv.gz}"
: "${MANIFEST:?set MANIFEST=/path/to/manifest.json}"
: "${REWIRED_ROOT:?set REWIRED_ROOT=/path/to/frozen_rewired_scaffolds}"
: "${OUT:?set OUT=/path/to/output_root}"
: "${SLURM_GPU_PARTITION:?set SLURM_GPU_PARTITION}"

GCIT_ROOT=${GCIT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-python}
N_WORKERS=${N_WORKERS:-7}
TARGETS=${TARGETS:-"LS174T SW480"}
SLURM_GPU_GRES=${SLURM_GPU_GRES:-gpu:1}
SLURM_CPU_PARTITION=${SLURM_CPU_PARTITION:-$SLURM_GPU_PARTITION}
SEL_TIME=${SEL_TIME:-08:00:00}
FIT_TIME=${FIT_TIME:-12:00:00}
SEL_MEM=${SEL_MEM:-32G}
FIT_MEM=${FIT_MEM:-32G}

mkdir -p "$OUT/logs" "$OUT/selection/runs" "$OUT/refit/runs"
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"

COMMON_ACCOUNT=()
COMMON_QOS=()
[[ -n "${SLURM_ACCOUNT:-}" ]] && COMMON_ACCOUNT=(-A "$SLURM_ACCOUNT")
[[ -n "${SLURM_QOS:-}" ]] && COMMON_QOS=(--qos="$SLURM_QOS")

"$PYTHON_BIN" "$GCIT_ROOT/tools/preflight_inputs.py" \
  --observed-gene-table "$OBS" \
  --processed-manifest "$MANIFEST" \
  --rewired-root "$REWIRED_ROOT"

"$PYTHON_BIN" "$GCIT_ROOT/tools/make_selection_tasks.py" \
  --root "$OUT/selection/runs" --out "$OUT/selection/tasks.tsv" --targets $TARGETS
"$PYTHON_BIN" "$GCIT_ROOT/tools/make_refit_tasks.py" \
  --root "$OUT/refit/runs" --out "$OUT/refit/tasks.tsv" --targets $TARGETS

DEP_OPT=()
if [[ -n "${START_AFTERANY:-}" ]]; then
  DEP_OPT=(--dependency="afterany:${START_AFTERANY}")
fi

SEL_JOBS=()
for W in $(seq 0 $((N_WORKERS-1))); do
  J=$(sbatch --parsable \
    ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
    -p "$SLURM_GPU_PARTITION" --gres="$SLURM_GPU_GRES" \
    --cpus-per-task=4 --mem="$SEL_MEM" --time="$SEL_TIME" ${DEP_OPT[@]+"${DEP_OPT[@]}"} \
    --job-name="gcit_sel_${W}" \
    --output="$OUT/logs/selection_${W}_%j.out" \
    --error="$OUT/logs/selection_${W}_%j.err" \
    --export=ALL,TASK_TSV="$OUT/selection/tasks.tsv",WORKER_ID="$W",N_WORKERS="$N_WORKERS",OBS="$OBS",MANIFEST="$MANIFEST",GCIT_ROOT="$GCIT_ROOT",REWIRED_ROOT="$REWIRED_ROOT",DEVICE=cuda,PYTHON_BIN="$PYTHON_BIN" \
    "$GCIT_ROOT/scripts/run_selection_worker.sh")
  SEL_JOBS+=("$J")
  echo "selection $W=$J"
done

SEL_DEP=$(IFS=:; echo "${SEL_JOBS[*]}")
SELECT_JOB=$(sbatch --parsable \
  ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
  -p "$SLURM_CPU_PARTITION" \
  --cpus-per-task=2 --mem=8G --time=01:00:00 \
  --dependency="afterany:$SEL_DEP" \
  --job-name=gcit_select \
  --output="$OUT/logs/select_%j.out" \
  --error="$OUT/logs/select_%j.err" \
  --wrap="set -euo pipefail; export PYTHONPATH='$GCIT_ROOT/src:$GCIT_ROOT/tools'; '$PYTHON_BIN' '$GCIT_ROOT/tools/select_source_only.py' --tasks '$OUT/selection/tasks.tsv' --out '$OUT/selection/selected.tsv'")
echo "select=$SELECT_JOB"

FIT_JOBS=()
for W in $(seq 0 $((N_WORKERS-1))); do
  J=$(sbatch --parsable \
    ${COMMON_ACCOUNT[@]+"${COMMON_ACCOUNT[@]}"} ${COMMON_QOS[@]+"${COMMON_QOS[@]}"} \
    -p "$SLURM_GPU_PARTITION" --gres="$SLURM_GPU_GRES" \
    --cpus-per-task=4 --mem="$FIT_MEM" --time="$FIT_TIME" \
    --dependency="afterok:$SELECT_JOB" \
    --job-name="gcit_fit_${W}" \
    --output="$OUT/logs/refit_${W}_%j.out" \
    --error="$OUT/logs/refit_${W}_%j.err" \
    --export=ALL,TASK_TSV="$OUT/refit/tasks.tsv",WORKER_ID="$W",N_WORKERS="$N_WORKERS",OBS="$OBS",MANIFEST="$MANIFEST",SELECTION="$OUT/selection/selected.tsv",GCIT_ROOT="$GCIT_ROOT",REWIRED_ROOT="$REWIRED_ROOT",DEVICE=cuda,PYTHON_BIN="$PYTHON_BIN" \
    "$GCIT_ROOT/scripts/run_refit_worker.sh")
  FIT_JOBS+=("$J")
  echo "refit $W=$J"
done

cat > "$OUT/JOB_CHAIN.txt" <<EOF
TARGETS=$TARGETS
SLURM_GPU_PARTITION=$SLURM_GPU_PARTITION
SLURM_GPU_GRES=$SLURM_GPU_GRES
SLURM_CPU_PARTITION=$SLURM_CPU_PARTITION
START_AFTERANY=${START_AFTERANY:-none}
SEL_JOBS=${SEL_JOBS[*]}
SELECT_JOB=$SELECT_JOB
FIT_JOBS=${FIT_JOBS[*]}
EOF
cat "$OUT/JOB_CHAIN.txt"
