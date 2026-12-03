#!/usr/bin/env bash
# M1 v2.1-Lane acquisition orchestrator (12,600 renders). Run inside tmux session scdf-m1v2-lane-full. Resumable:
#   bash continuation/m1v2_1/run_lane_v21.sh
# Single instance (flock). Workers wait for an exclusive project GPU lock AND an idle GPU before starting CARLA.
# Never writes outside results_continuation/m1v2_1_lane. No model inference in this run.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1
OUT=$REPO/results_continuation/m1v2_1_lane
LOGS=$OUT/logs
PY=~/miniconda3/envs/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $LOGS $OUT/state
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "another lane orchestrator holds the lock; not starting"; exit 1; }
echo $$ > $OUT/state/orchestrator.pid
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOGS/orchestrator.log; }
final() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; log "STATUS $1 $2"; }
log "START orchestrator pid $$"
final preflight "verifying frozen protocol, sha256, route manifest, G1 results (CPU)"
$PY -I $CODE/lane_v21.py preflight >> $LOGS/preflight.log 2>&1 || { final FAILED "preflight (see logs/preflight.log)"; exit 2; }
final queued "workers A1 (gpu 0) and B->A2 (gpu 1) waiting for project GPU lock + idle GPU"
$PY -I $CODE/lane_v21.py worker --worker A1 --gpu 0 >> $LOGS/worker_A1.log 2>&1 & PA=$!
$PY -I $CODE/lane_v21.py worker --worker B --gpu 1 >> $LOGS/worker_B.log 2>&1 & PB=$!
echo "A1=$PA B=$PB" > $OUT/state/worker.pids
log "workers started: A1 pid $PA, B pid $PB"
wait $PA; RA=$?; wait $PB; RB=$?
log "workers finished rc A1=$RA B=$RB"
$PY -I $CODE/lane_v21.py check >> $LOGS/check.log 2>&1; RC=$?
if [ $RA -eq 0 ] && [ $RB -eq 0 ] && [ $RC -eq 0 ]; then
  final COMPLETED "252/252 batches; L-G2 pass; see analysis/acquisition_checks.json (inference not run)"
else
  final COMPLETED_WITH_ERRORS "worker A1 rc=$RA, B rc=$RB, check rc=$RC; rerun this script to resume"
fi
