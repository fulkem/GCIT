#!/usr/bin/env bash
set -euo pipefail
: "${GCIT_ROOT:?}" "${OUT:?}" "${SLURM_ARRAY_TASK_ID:?}"
[[ -f "$OUT/PREFLIGHT_PASS" ]]
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:$GCIT_ROOT/integrated:${PYTHONPATH:-}"
"${PYTHON_BIN:-python}" "$GCIT_ROOT/integrated/run_task.py" --root "$OUT" --task-id "$SLURM_ARRAY_TASK_ID" --device cuda
