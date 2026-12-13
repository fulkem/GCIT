#!/bin/bash
set -uo pipefail
: "${TASK_TSV:?}" "${WORKER_ID:?}" "${N_WORKERS:?}" "${OBS:?}" "${MANIFEST:?}" "${GCIT_ROOT:?}"
export PYTHONPATH="${REPO:+$REPO/src:}$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"
PY=${PYTHON_BIN:-python}
N=$(($(wc -l < "$TASK_TSV")-1))
FAIL_LOG=${FAIL_LOG:-$(dirname "$TASK_TSV")/worker_failures.tsv}
MAX_TASK_ATTEMPTS=${MAX_TASK_ATTEMPTS:-2}
mkdir -p "$(dirname "$FAIL_LOG")"
for ((id=WORKER_ID; id<N; id+=N_WORKERS)); do
  OUT=$($PY - "$TASK_TSV" "$id" <<'PY'
import pandas as pd,sys
print(pd.read_csv(sys.argv[1],sep='\t').iloc[int(sys.argv[2])]['out'])
PY
)
  if [[ -f "$OUT/history.tsv" && -f "$OUT/meta.json" ]]; then
    echo "SKIP $id $OUT"
    continue
  fi
  ok=0
  for attempt in $(seq 1 "$MAX_TASK_ATTEMPTS"); do
    echo "RUN task=$id attempt=$attempt out=$OUT"
    if TASK_ID=$id bash "$GCIT_ROOT/scripts/run_selection_task.sh"; then
      ok=1; break
    fi
    sleep 5
  done
  if [[ "$ok" -ne 1 ]]; then
    printf '%s\tselection\tworker=%s\ttask=%s\tout=%s\n' "$(date -Is)" "$WORKER_ID" "$id" "$OUT" >> "$FAIL_LOG"
    echo "FAILED task=$id after $MAX_TASK_ATTEMPTS attempts" >&2
  fi
done
exit 0
