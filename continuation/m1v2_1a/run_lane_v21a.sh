#!/usr/bin/env bash
# M1 v2.1a-Lane re-acquisition orchestrator (amendment M1V2_1A_LANE_AMENDMENT.json; 252 batches, 12,600 renders).
# Run inside tmux session scdf-m1v2-1a-lane. Resumable and single-instance (flock):
#   bash continuation/m1v2_1a/run_lane_v21a.sh
# Order: preflight (CPU) -> wait until the STOP screen orchestrator has exited with STATUS COMPLETED (else BLOCKED, no
# rendering) -> workers A1 (gpu 0), B->A2 (gpu 1), each behind the project GPU lock + idle-GPU check -> check (CPU).
# Writes only results_continuation/m1v2_1a_lane. No model inference.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1a
OUT=$REPO/results_continuation/m1v2_1a_lane
STOP_OUT=$REPO/results_continuation/m1v2_1_stop_screen
LOGS=$OUT/logs
PY=~/miniconda3/envs/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $LOGS $OUT/state
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "another v2.1a lane orchestrator holds the lock; not starting"; exit 1; }
echo $$ > $OUT/state/orchestrator.pid
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOGS/orchestrator.log; }
final() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; log "STATUS $1 $2"; }
log "START orchestrator pid $$"
sha256sum $CODE/lane_v21a.py $CODE/run_lane_v21a.sh > $OUT/state/code_sha256_launch_$(date -u +%s).txt
final preflight "verifying amendment/code sha256, v2.1 manifest, preservation manifest (CPU)"
$PY -I $CODE/lane_v21a.py preflight >> $LOGS/preflight.log 2>&1 || { final FAILED "preflight (see logs/preflight.log)"; exit 2; }
# ---- wait for the STOP screen to finish (its orchestrator holds $STOP_OUT/state/orchestrator.lock while running)
while ! flock -n $STOP_OUT/state/orchestrator.lock true; do
  final waiting_for_stop_screen "STOP screen orchestrator still running ($(python3 -c "import json;d=json.load(open('$STOP_OUT/STATUS.json'));print(d['stage'],'-',d['detail'])" 2>/dev/null | tr '"' "'")); recheck in 300 s"
  sleep 300
done
STOP_STAGE=$(python3 -c "import json;print(json.load(open('$STOP_OUT/STATUS.json'))['stage'])" 2>/dev/null)
if [ "$STOP_STAGE" != "COMPLETED" ]; then
  final BLOCKED "STOP screen not running but its STATUS stage is '$STOP_STAGE' (not COMPLETED); not rendering - needs review"
  exit 4
fi
log "STOP screen finished (stage COMPLETED); proceeding to GPU lock + idle checks"
final queued "workers A1 (gpu 0) and B->A2 (gpu 1) waiting for project GPU lock + idle GPU (3 checks)"
$PY -I $CODE/lane_v21a.py worker --worker A1 --gpu 0 >> $LOGS/worker_A1.log 2>&1 & PA=$!
$PY -I $CODE/lane_v21a.py worker --worker B --gpu 1 >> $LOGS/worker_B.log 2>&1 & PB=$!
echo "A1=$PA B=$PB" > $OUT/state/worker.pids
log "workers started: A1 pid $PA, B pid $PB"
wait $PA; RA=$?; wait $PB; RB=$?
log "workers finished rc A1=$RA B=$RB"
$PY -I $CODE/lane_v21a.py check >> $LOGS/check.log 2>&1; RC=$?
if [ $RA -eq 0 ] && [ $RB -eq 0 ] && [ $RC -eq 0 ]; then
  final COMPLETED "252/252 batches; L-G2 + S-INIT pass, no duplicates; see analysis/acquisition_checks.json (L-G3 label flips need inference: not run)"
else
  final COMPLETED_WITH_ERRORS "worker A1 rc=$RA, B rc=$RB, check rc=$RC; inspect logs before any rerun"
fi
