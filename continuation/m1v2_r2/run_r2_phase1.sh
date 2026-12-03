#!/usr/bin/env bash
# M1 v2 final-design remediation r2 orchestrator. Run inside tmux session scdf-m1v2-r2. Resumable: rerun the same command;
# finished stages are skipped (output files / DONE markers). Never writes to results_continuation/m1v2 or m1v2_r1.
# Never touches other users' processes: GPU stages start only on a GPU idle for 3 checks (util < 10 %, > 20 GB free).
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
    status waiting_for_idle_gpu "$1; GPUs busy (other users, util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr '\n' ' ')); rechecking every 120 s"
    sleep 120
  done
}
FAILED=""

# ---- stage 1 (CPU): offline STOP-approach inventory of all maps with STOP landmarks (large maps take longest)
status stop_inventory "offline OpenDRIVE STOP approaches: Town05 Town07 Town15 Town12 Town13 (CPU)"
for t in Town05 Town07 Town15 Town12 Town13; do
  [ -f $OUT/stop_inventory/${t}_approaches.csv ] || (run inv_$t $LOGS/stop_inventory.log nice -n 10 $PY -I $CODE/stop_inventory_r2.py $t || echo inv_$t >> $OUT/state/failed) &
done
wait

# ---- stage 2 (GPU): large-map feasibility probe (pixel-only)
if [ ! -f $OUT/probe/probe_Town13.json ]; then
  wait_gpu "large-map probe"
  status probe "large maps Town15, Town12, Town13 on gpu ${GPUS[0]}"
  run probe $LOGS/probe.log $PY -I $CODE/probe_r2.py --gpu ${GPUS[0]} --port 2170 --towns Town15,Town12,Town13 || FAILED="$FAILED probe"
fi

[ -f $OUT/state/failed ] && FAILED="$FAILED $(tr '\n' ' ' < $OUT/state/failed)"
if [ -z "$FAILED" ]; then status PHASE1_DONE "inventory + probe; phase 2 (survey, screen) is a separate stage file"; else status PHASE1_DONE_WITH_ERRORS "$FAILED"; fi
