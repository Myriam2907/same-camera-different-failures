#!/usr/bin/env bash
# M1 v2 validation pilot orchestrator (run inside tmux session scdf-m1v2-pilot). Resumable: rerun the same command.
# Stages: wait for idle GPU -> STOP GT freeze (CARLA) -> render sessions A/B (CARLA) -> lane + STOP inference (CPU, 2 passes)
#         -> analysis/report. CARLA is started only on a GPU idle for 3 consecutive checks (util < 10 %, > 20 GB free).
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2
OUT=$REPO/results_continuation/m1v2
LOGS=$OUT/logs
mkdir -p $LOGS $OUT/state
echo $$ > $OUT/state/orchestrator.pid
ENV=~/miniconda3/envs
status() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; echo "[$(date -u +%FT%TZ)] STATUS $1 $2" | tee -a $LOGS/orchestrator.log; }

idle_gpus() {   # prints indices of idle GPUs (3 samples, 20 s apart)
  local ok0=0 ok1=0
  for i in 1 2 3; do
    while IFS=, read -r idx util free; do
      util=${util// /}; free=${free// /}
      if [ "${util%%%*}" -lt 10 ] && [ "${free%% *}" -gt 20000 ]; then eval "ok$idx=\$((ok$idx+1))"; fi
    done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits)
    [ $i -lt 3 ] && sleep 20
  done
  [ $ok0 -eq 3 ] && echo 0; [ $ok1 -eq 3 ] && echo 1
}
wait_gpu() {    # sets GPUS array
  while true; do
    mapfile -t GPUS < <(idle_gpus)
    [ ${#GPUS[@]} -ge 1 ] && return 0
    status waiting_for_idle_gpu "both GPUs busy (other users); rechecking every 60 s"; sleep 60
  done
}
run() { # name, logfile, command...
  local name=$1 lf=$2; shift 2
  echo "[$(date -u +%FT%TZ)] START $name" >> $LOGS/orchestrator.log
  "$@" >> $lf 2>&1; local rc=$?
  echo "[$(date -u +%FT%TZ)] END $name rc=$rc" >> $LOGS/orchestrator.log
  return $rc
}
FAILED=""

# 1. STOP GT freeze (needs CARLA world, no rendering)
if [ ! -f $OUT/frozen/stop_gt.csv ]; then
  wait_gpu; status stop_gt "gpu ${GPUS[0]}"
  run stop_gt $LOGS/stop_gt.log $ENV/scdf-carla/bin/python -I $CODE/carla_stage.py stop_gt --gpu ${GPUS[0]} --port 2050 || FAILED="$FAILED stop_gt"
fi

# 2. render sessions A and B (opposite GPUs if both idle); one retry each
render_session() { # session gpu port
  run render_$1 $LOGS/render_$1.log $ENV/scdf-carla/bin/python -I $CODE/carla_stage.py render --session $1 --gpu $2 --port $3 \
  || run render_$1_retry $LOGS/render_$1.log $ENV/scdf-carla/bin/python -I $CODE/carla_stage.py render --session $1 --gpu $2 --port $3
}
if [ -f $OUT/frozen/stop_gt.csv ]; then
  wait_gpu
  if [ ${#GPUS[@]} -ge 2 ]; then
    status rendering "A on gpu ${GPUS[0]}, B on gpu ${GPUS[1]} (parallel)"
    render_session A ${GPUS[0]} 2050 & PA=$!; render_session B ${GPUS[1]} 2060 & PB=$!
    wait $PA || FAILED="$FAILED render_A"; wait $PB || FAILED="$FAILED render_B"
  else
    status rendering "A on gpu ${GPUS[0]} (single idle GPU)"
    render_session A ${GPUS[0]} 2050 || FAILED="$FAILED render_A"
    wait_gpu; status rendering "B on gpu ${GPUS[0]} (sequential; same-GPU deviation recorded if GPU equals A)"
    render_session B ${GPUS[0]} 2060 || FAILED="$FAILED render_B"
  fi
fi

# 3. inference (CPU only; two passes for determinism)
status inference "lane: ufld, clrnet, laneatt; stop: yolo, rfdetr (2 passes each)"
export CUDA_VISIBLE_DEVICES=""
for k in 1 2; do
  (run lane_ufld_$k $LOGS/infer_lane_ufld.log nice -n 10 $ENV/scdf-ufld/bin/python -I $CODE/infer_lane.py ufld $k || echo ufld_$k >> $OUT/state/failed) &
  (run lane_clrnet_$k $LOGS/infer_lane_clrnet.log nice -n 10 $ENV/scdf-laneatt/bin/python -I $CODE/infer_lane.py clrnet $k || echo clrnet_$k >> $OUT/state/failed) &
  (run lane_laneatt_$k $LOGS/infer_lane_laneatt.log nice -n 10 $ENV/scdf-laneatt/bin/python -I $CODE/infer_lane.py laneatt $k || echo laneatt_$k >> $OUT/state/failed) &
  wait
  (cd /tmp && run stop_yolo_$k $LOGS/infer_stop_yolo.log nice -n 10 $ENV/scdf-det/bin/python -I $CODE/infer_stop.py yolo $k || echo yolo_$k >> $OUT/state/failed) &
  (cd /tmp && run stop_rfdetr_$k $LOGS/infer_stop_rfdetr.log nice -n 10 $ENV/scdf-det/bin/python -I $CODE/infer_stop.py rfdetr $k || echo rfdetr_$k >> $OUT/state/failed) &
  wait
done
unset CUDA_VISIBLE_DEVICES

# 4. analysis
status analysis "computing pilot gates"
run analysis $LOGS/analysis.log $ENV/scdf/bin/python -I $CODE/analyze.py || FAILED="$FAILED analysis"
[ -f $OUT/state/failed ] && FAILED="$FAILED $(tr '\n' ' ' < $OUT/state/failed)"
if [ -z "$FAILED" ]; then status COMPLETED "see results_continuation/m1v2/PILOT_REPORT.md"; else status COMPLETED_WITH_ERRORS "$FAILED"; fi
