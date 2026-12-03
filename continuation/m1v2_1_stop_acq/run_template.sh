#!/usr/bin/env bash
# Template baseline (descriptive only): waits for the frozen STOP eval to finish (EVAL_STATUS COMPLETED), then template
# inference x2 (CPU) and descriptive analysis. Resumable, single instance.
set -u
REPO=$HOME/Do_with_collected_data/scdf; CODE=$REPO/continuation/m1v2_1_stop_acq; OUT=$REPO/results_continuation/m1v2_1_stop_acq
PY=$HOME/miniconda3/envs/scdf-det/bin/python; LOGS=$OUT/logs
exec 7>$OUT/state/template_orchestrator.lock; flock -n 7 || { echo "template orchestrator already running"; exit 1; }
st() { printf '{"utc": "%s", "stage": "%s", "detail": "%s"}\n' "$(date -u +%FT%TZ)" "$1" "$2" > $OUT/TEMPLATE_STATUS.json; echo "[$(date -u +%FT%TZ)] TEMPLATE $1 $2" | tee -a $LOGS/template.log; }
sha256sum $CODE/template_baseline_v21a.py $CODE/run_template.sh > $OUT/state/template_code_sha256_$(date +%s).txt
while ! flock -n $OUT/state/eval_orchestrator.lock true; do st waiting "STOP eval running; recheck 300 s"; sleep 300; done
S=$(python3 -c "import json;print(json.load(open('$OUT/EVAL_STATUS.json'))['stage'])" 2>/dev/null)
[ "$S" = "COMPLETED" ] || { st BLOCKED "STOP eval stage '$S'"; exit 4; }
st inference "template passes 1+2"
( cd /tmp && nice -n 10 $PY -I $CODE/template_baseline_v21a.py infer 1 >> $LOGS/template_infer1.log 2>&1 ) & P1=$!
( cd /tmp && nice -n 10 $PY -I $CODE/template_baseline_v21a.py infer 2 >> $LOGS/template_infer2.log 2>&1 ) & P2=$!
wait $P1 || { st FAILED "pass 1"; exit 5; }; wait $P2 || { st FAILED "pass 2"; exit 5; }
( cd /tmp && $PY -I $CODE/template_baseline_v21a.py analyze >> $LOGS/template_analysis.log 2>&1 ) || { st FAILED "analysis"; exit 6; }
st COMPLETED "see analysis/template_descriptive.json"
