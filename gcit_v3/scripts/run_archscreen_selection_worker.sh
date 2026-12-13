#!/usr/bin/env bash
set -uo pipefail
: "${TASK_TSV:?}" "${WORKER_ID:?}" "${N_WORKERS:?}" "${OBS:?}" "${MANIFEST:?}" "${GCIT_ROOT:?}"
PY=${PYTHON_BIN:-python}
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"
N=$(($(wc -l < "$TASK_TSV")-1)); FAIL_LOG=${FAIL_LOG:-$(dirname "$TASK_TSV")/worker_failures.tsv}; MAX_TASK_ATTEMPTS=${MAX_TASK_ATTEMPTS:-2}
mkdir -p "$(dirname "$FAIL_LOG")"
for ((id=WORKER_ID; id<N; id+=N_WORKERS)); do
  O=$($PY - "$TASK_TSV" "$id" <<'PY'
import pandas as pd,sys
print(pd.read_csv(sys.argv[1],sep='\t').iloc[int(sys.argv[2])]['out'])
PY
)
  if [[ -s "$O/history.tsv" && -s "$O/meta.json" ]]; then echo "SKIP $id $O"; continue; fi
  ok=0
  for attempt in $(seq 1 "$MAX_TASK_ATTEMPTS"); do
    echo "RUN task=$id attempt=$attempt out=$O"
    if TASK_ID=$id bash "$GCIT_ROOT/scripts/run_archscreen_selection_task.sh"; then ok=1; break; fi
    sleep 5
  done
  if [[ "$ok" -ne 1 ]]; then printf '%s\tselection\tworker=%s\ttask=%s\tout=%s\n' "$(date -Is)" "$WORKER_ID" "$id" "$O" >> "$FAIL_LOG"; fi
done
exit 0
