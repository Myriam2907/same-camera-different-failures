#!/usr/bin/env bash
# M1 v2.1a-Lane inference driver (approved 2026-11-21). Resumable: rerun this script; finished outputs are skipped.
# Stages: freeze (GT only) -> pass 1 (3 models in parallel, CPU) -> pass 2 (3 models in parallel, CPU) -> STATUS.
# Correctness / gates are NOT computed here (analysis code is frozen separately before any output is read).
set -u
REPO=$HOME/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1a_eval
OUT=$REPO/results_continuation/m1v2_1a_lane_eval
ENV=$HOME/miniconda3/envs
LOGS=$OUT/logs
mkdir -p $LOGS $OUT/state $OUT/inference
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "another lane-eval orchestrator is running"; exit 1; }
status() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "pid": %d}\n' "$(date -u +%FT%TZ)" "$1" "$2" $$ > $OUT/STATUS.json.tmp && mv $OUT/STATUS.json.tmp $OUT/STATUS.json; echo "[$(date -u +%FT%TZ)] STATUS $1 $2" | tee -a $LOGS/orchestrator.log; }
sha256sum $CODE/* > $OUT/state/code_sha256_at_launch_$(date +%s).txt

status freeze "GT cell table + GT recompute check"
if [ ! -f $OUT/frozen/freeze.json ]; then
  $ENV/scdf-carla/bin/python -I $CODE/freeze_eval.py >> $LOGS/freeze.log 2>&1 || { status FAILED "freeze_eval rc=$? (see logs/freeze.log)"; exit 2; }
fi
python3 -c "import json,sys; d=json.load(open('$OUT/frozen/freeze.json')); sys.exit(0 if d['gt_recompute_from_frozen_route_csvs']['PASS'] and d['route_csv_sha_ok'] else 3)" \
  || { status FAILED "freeze checks failed (see frozen/freeze.json)"; exit 3; }

run() {  # name log cmd...
  local name=$1 log=$2; shift 2
  echo "[$(date -u +%FT%TZ)] start $name" >> $log
  "$@" >> $log 2>&1; local rc=$?
  echo "[$(date -u +%FT%TZ)] end $name rc=$rc" >> $log
  return $rc
}
rm -f $OUT/state/failed
for k in 1 2; do
  status inference "pass $k: ufld, clrnet, laneatt (CPU, 16 threads each, nice 10)"
  (run ufld_$k $LOGS/infer_ufld.log nice -n 10 $ENV/scdf-ufld/bin/python -I $CODE/infer_lane_v21a.py ufld $k || echo ufld_$k >> $OUT/state/failed) &
  (run clrnet_$k $LOGS/infer_clrnet.log nice -n 10 $ENV/scdf-laneatt/bin/python -I $CODE/infer_lane_v21a.py clrnet $k || echo clrnet_$k >> $OUT/state/failed) &
  (run laneatt_$k $LOGS/infer_laneatt.log nice -n 10 $ENV/scdf-laneatt/bin/python -I $CODE/infer_lane_v21a.py laneatt $k || echo laneatt_$k >> $OUT/state/failed) &
  wait
  if [ -s $OUT/state/failed ]; then status FAILED "inference failed: $(tr '\n' ' ' < $OUT/state/failed)"; exit 4; fi
done
( cd $OUT/inference && sha256sum lane_*_pass*.csv > $OUT/state/inference_sha256.txt )
status INFERENCE_COMPLETED "6/6 outputs written; sha256 in state/inference_sha256.txt; gates not evaluated yet"
