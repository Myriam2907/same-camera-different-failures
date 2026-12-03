#!/usr/bin/env bash
# M1 v2 pilot remediation r1 orchestrator. Run inside tmux session scdf-m1v2-r1. Resumable: rerun the same command.
# Stages: freeze (CPU, once) -> audit (CPU) -> preliminary analysis (CPU) -> [wait for idle GPU] D2 STOP GT (CARLA)
#         -> render A/B (CARLA; D1 offset lane + D2 STOP screen) -> D1 lane inference x2 (CPU) -> final analysis (CPU).
# Never writes to results_continuation/m1v2 (original pilot). Never touches other users' processes.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_r1
OUT=$REPO/results_continuation/m1v2_r1
LOGS=$OUT/logs
mkdir -p $LOGS $OUT/state
echo $$ > $OUT/state/orchestrator.pid
ENV=~/miniconda3/envs
PY=$ENV/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
status() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; echo "[$(date -u +%FT%TZ)] STATUS $1 $2" | tee -a $LOGS/orchestrator.log; }
run() { local name=$1 lf=$2; shift 2
  echo "[$(date -u +%FT%TZ)] START $name" >> $LOGS/orchestrator.log
  "$@" >> $lf 2>&1; local rc=$?
  echo "[$(date -u +%FT%TZ)] END $name rc=$rc" >> $LOGS/orchestrator.log
  return $rc; }
idle_gpus() {   # indices idle for 3 samples 20 s apart (util < 10 %, > 20 GB free)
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
wait_gpu() {
  while true; do
    mapfile -t GPUS < <(idle_gpus)
    [ ${#GPUS[@]} -ge 1 ] && { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $LOGS/gpu_at_start.log; return 0; }
    status waiting_for_idle_gpu "both GPUs busy (other users: $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr '\n' ' ')); rechecking every 120 s"
    sleep 120
  done
}
FAILED=""

if [ ! -f $OUT/frozen_r1/protocol_r1.json ]; then
  status freeze "protocol r1 + D1 frames/GT + D2 encounter list"
  run freeze $LOGS/freeze.log $PY -I $CODE/freeze_r1.py || { status FAILED freeze; exit 1; }
fi
if [ ! -f $OUT/analysis/audit/DONE ]; then
  status audit "GT recompute, curve-aware geometry, label audit, eligibility, GT-B3, inventory geometry (CPU)"
  run audit $LOGS/audit.log $PY -I $CODE/audit_r1.py || FAILED="$FAILED audit"
fi
status analysis_preliminary "revised gates on existing pilot outputs"
run analysis_pre $LOGS/analysis.log $PY -I $CODE/analyze_r1.py || FAILED="$FAILED analysis_pre"

if [ ! -f $OUT/frozen_r1/d2/stop_gt.csv ]; then
  wait_gpu; status d2_stop_gt "gpu ${GPUS[0]}"
  run d2_stop_gt $LOGS/d2_stop_gt.log $PY -I $CODE/carla_r1.py stop_gt --gpu ${GPUS[0]} --port 2150 || FAILED="$FAILED d2_stop_gt"
fi

render_session() { run render_$1 $LOGS/render_$1.log $PY -I $CODE/carla_r1.py render --session $1 --gpu $2 --port $3 \
  || run render_$1_retry $LOGS/render_$1.log $PY -I $CODE/carla_r1.py render --session $1 --gpu $2 --port $3; }
wait_gpu
if [ ${#GPUS[@]} -ge 2 ]; then
  status rendering "A on gpu ${GPUS[0]}, B on gpu ${GPUS[1]} (parallel)"
  render_session A ${GPUS[0]} 2150 & PA=$!; render_session B ${GPUS[1]} 2160 & PB=$!
  wait $PA || FAILED="$FAILED render_A"; wait $PB || FAILED="$FAILED render_B"
else
  status rendering "A then B on gpu ${GPUS[0]} (single idle GPU; same-GPU deviation recorded)"
  echo "DEVIATION: sessions A and B on the same GPU ${GPUS[0]}" >> $LOGS/orchestrator.log
  render_session A ${GPUS[0]} 2150 || FAILED="$FAILED render_A"
  wait_gpu; render_session B ${GPUS[0]} 2160 || FAILED="$FAILED render_B"
fi

status inference "D1 lane: ufld, clrnet, laneatt (2 passes, CPU)"
export CUDA_VISIBLE_DEVICES=""
for k in 1 2; do
  (run d1_ufld_$k $LOGS/infer_d1_ufld.log nice -n 10 $ENV/scdf-ufld/bin/python -I $CODE/infer_lane_r1.py ufld $k || echo ufld_$k >> $OUT/state/failed) &
  (run d1_clrnet_$k $LOGS/infer_d1_clrnet.log nice -n 10 $ENV/scdf-laneatt/bin/python -I $CODE/infer_lane_r1.py clrnet $k || echo clrnet_$k >> $OUT/state/failed) &
  (run d1_laneatt_$k $LOGS/infer_d1_laneatt.log nice -n 10 $ENV/scdf-laneatt/bin/python -I $CODE/infer_lane_r1.py laneatt $k || echo laneatt_$k >> $OUT/state/failed) &
  wait
done
unset CUDA_VISIBLE_DEVICES

status analysis "final revised gates"
run analysis $LOGS/analysis.log $PY -I $CODE/analyze_r1.py || FAILED="$FAILED analysis"
[ -f $OUT/state/failed ] && FAILED="$FAILED $(tr '\n' ' ' < $OUT/state/failed)"
if [ -z "$FAILED" ]; then status COMPLETED "see results_continuation/m1v2_r1/REMEDIATION_GATES.md"; else status COMPLETED_WITH_ERRORS "$FAILED"; fi
