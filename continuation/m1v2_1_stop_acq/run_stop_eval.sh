#!/usr/bin/env bash
# M1 v2.1-STOP detector stage (approved 2026-11-21): waits for the acquisition orchestrator to finish with STATUS COMPLETED,
# then detector inference (YOLO26s, RF-DETR-L, HSV; 2 passes, CPU) -> frozen analysis. Resumable, single instance.
set -u
REPO=$HOME/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1_stop_acq
OUT=$REPO/results_continuation/m1v2_1_stop_acq
ENV=$HOME/miniconda3/envs
LOGS=$OUT/logs
mkdir -p $LOGS $OUT/state $OUT/inference
exec 8>$OUT/state/eval_orchestrator.lock
flock -n 8 || { echo "another STOP eval orchestrator is running"; exit 1; }
st() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "pid": %d}\n' "$(date -u +%FT%TZ)" "$1" "$2" $$ > $OUT/EVAL_STATUS.json; echo "[$(date -u +%FT%TZ)] EVAL $1 $2" | tee -a $LOGS/eval_orchestrator.log; }
sha256sum $CODE/* > $OUT/state/eval_code_sha256_$(date +%s).txt
while ! flock -n $OUT/state/orchestrator.lock true; do st waiting_for_acquisition "acquisition orchestrator running; recheck in 300 s"; sleep 300; done
S=$(python3 -c "import json;print(json.load(open('$OUT/STATUS.json'))['stage'])" 2>/dev/null)
[ "$S" = "COMPLETED" ] || { st BLOCKED "acquisition STATUS is '$S' (not COMPLETED); detectors not run - needs review"; exit 4; }
rm -f $OUT/state/eval_failed
for k in 1 2; do
  st inference "pass $k: yolo, rfdetr, hsv (CPU, nice 10)"
  for d in yolo rfdetr hsv; do
    ( cd /tmp && nice -n 10 $ENV/scdf-det/bin/python -I $CODE/infer_stop_v21a.py $d $k >> $LOGS/infer_$d.log 2>&1 || echo ${d}_$k >> $OUT/state/eval_failed ) &
  done
  wait
  [ -s $OUT/state/eval_failed ] && { st FAILED "inference failed: $(tr '\n' ' ' < $OUT/state/eval_failed)"; exit 5; }
done
( cd $OUT/inference && sha256sum stop_*_pass*.csv > $OUT/state/inference_sha256.txt )
st analysis "frozen analysis (SG2 blind first)"
( cd /tmp && $ENV/scdf-det/bin/python -I $CODE/analyze_stop_v21a.py > $LOGS/analysis.log 2>&1 ) || { st FAILED "analysis rc=$? (see logs/analysis.log)"; exit 6; }
st COMPLETED "inference + analysis done; see analysis/stop_results.json"
