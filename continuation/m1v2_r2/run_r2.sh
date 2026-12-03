#!/usr/bin/env bash
# M1 v2 final-design remediation r2 orchestrator. Run inside tmux session scdf-m1v2-r2. Resumable: rerun
#   bash continuation/m1v2_r2/run_r2.sh
# Finished stages are skipped (outputs / DONE markers). Never writes to results_continuation/m1v2 or m1v2_r1.
# GPU stages start only on a GPU idle for 3 checks 20 s apart (util < 10 %, > 20 GB free); never touches other users' jobs.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_r2
OUT=$REPO/results_continuation/m1v2_r2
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
idle_gpus() {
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
    [ ${#GPUS[@]} -ge 1 ] && { echo "[$(date -u +%FT%TZ)] idle GPUs: ${GPUS[*]}" >> $LOGS/gpu_at_start.log; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $LOGS/gpu_at_start.log; return 0; }
    status waiting_for_idle_gpu "$1; GPUs busy (util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr '\n' ' ')); rechecking every 120 s"
    sleep 120
  done
}
FAILED=""
rm -f $OUT/state/failed

# 1 (CPU) offline STOP-approach inventory
status stop_inventory "offline OpenDRIVE STOP approaches (CPU)"
for t in Town05 Town07 Town15 Town12 Town13; do
  [ -f $OUT/stop_inventory/${t}_approaches.csv ] || (run inv_$t $LOGS/stop_inventory.log nice -n 10 $PY -I $CODE/stop_inventory_r2.py $t || echo inv_$t >> $OUT/state/failed) &
done
wait

# 2 (GPU) large-map feasibility probe
if [ ! -f $OUT/probe/probe_Town13.json ]; then
  wait_gpu "large-map probe"; status probe "large maps on gpu ${GPUS[0]}"
  run probe $LOGS/probe.log $PY -I $CODE/probe_r2.py --gpu ${GPUS[0]} --port 2170 --towns Town15,Town12,Town13 || FAILED="$FAILED probe"
fi

# 3 (CPU) route recovery + lane design (geometry only)
[ -f $OUT/analysis/route_recovery.csv ] || run recover $LOGS/recover.log nice -n 10 $PY -I $CODE/recover_routes_r2.py || FAILED="$FAILED recover"
if [ ! -d $OUT/lane_design/routes ]; then
  status lane_design "geometry-only route selection (CPU)"
  run lane_design $LOGS/lane_design.log nice -n 10 $PY -I $CODE/design_r2_lane.py || { status FAILED lane_design; exit 1; }
fi

# 4 (CPU) freeze the r2 diagnostic plan (before any r2 render)
if [ ! -f $OUT/frozen_r2/diag_plan.json ]; then
  status freeze_plan "r2 diagnostic plan"
  run plan $LOGS/plan.log $PY -I $CODE/plan_r2.py || { status FAILED plan; exit 1; }
fi

# 5 (GPU) STOP identity survey + GT
if [ ! -f $OUT/frozen_r2/stop/stop_gt.csv ]; then
  wait_gpu "STOP GT"; status stop_gt "gpu ${GPUS[0]}"
  run stop_gt $LOGS/stop_gt.log $PY -I $CODE/carla_r2.py stop_gt --gpu ${GPUS[0]} --port 2170 || { status FAILED stop_gt; exit 1; }
fi

# 6 (GPU) renders, sessions A and B on opposite GPUs when both idle
render_session() { run render_$1 $LOGS/render_$1.log $PY -I $CODE/carla_r2.py render --session $1 --gpu $2 --port $3 \
  || run render_$1_retry $LOGS/render_$1.log $PY -I $CODE/carla_r2.py render --session $1 --gpu $2 --port $3; }
wait_gpu "renders"
if [ ${#GPUS[@]} -ge 2 ]; then
  status rendering "A on gpu ${GPUS[0]}, B on gpu ${GPUS[1]} (parallel): STOP P3/ALT/LM then lane G1"
  render_session A ${GPUS[0]} 2170 & PA=$!; render_session B ${GPUS[1]} 2180 & PB=$!
  wait $PA || FAILED="$FAILED render_A"; wait $PB || FAILED="$FAILED render_B"
else
  status rendering "A then B on gpu ${GPUS[0]} (single idle GPU; same-GPU deviation recorded)"
  echo "DEVIATION: sessions A and B on the same GPU ${GPUS[0]}" >> $LOGS/orchestrator.log
  render_session A ${GPUS[0]} 2170 || FAILED="$FAILED render_A"
  wait_gpu "render B"; render_session B ${GPUS[0]} 2180 || FAILED="$FAILED render_B"
fi

# 7 (CPU) analysis
status analysis "STOP gates + lane G1"
run analyze_stop $LOGS/analysis.log nice -n 10 $PY -I $CODE/analyze_r2_stop.py || FAILED="$FAILED analyze_stop"
run analyze_lane $LOGS/analysis.log nice -n 10 $PY -I $CODE/analyze_r2_lane.py || FAILED="$FAILED analyze_lane"
[ -f $OUT/state/failed ] && FAILED="$FAILED $(tr '\n' ' ' < $OUT/state/failed)"
if [ -z "$FAILED" ]; then status COMPLETED "see results_continuation/m1v2_r2/analysis"; else status COMPLETED_WITH_ERRORS "$FAILED"; fi
