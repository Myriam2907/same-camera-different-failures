#!/usr/bin/env bash
# M1 v2.1-STOP detector-stage acquisition orchestrator (amendment M1V2_1A_STOP_ACQ_AMENDMENT.json). Resumable, single-instance:
#   bash continuation/m1v2_1_stop_acq/run_stop_acq.sh      (inside tmux scdf-m1v2-stop-acq)
# preflight (CPU) -> workers A1 (gpu 0), B->A2 (gpu 1) behind project GPU lock + idle check -> check (CPU). No detector runs.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1_stop_acq
OUT=$REPO/results_continuation/m1v2_1_stop_acq
LOGS=$OUT/logs
PY=~/miniconda3/envs/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $LOGS $OUT/state
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "another STOP acquisition orchestrator holds the lock; not starting"; exit 1; }
echo $$ > $OUT/state/orchestrator.pid
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOGS/orchestrator.log; }
final() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; log "STATUS $1 $2"; }
log "START orchestrator pid $$"
sha256sum $CODE/stop_acq_v21a.py $CODE/run_stop_acq.sh > $OUT/state/code_sha256_launch_$(date -u +%s).txt
final preflight "amendment/code/encounter-list sha, frozen acquisition poses (CPU)"
$PY -I $CODE/stop_acq_v21a.py preflight >> $LOGS/preflight.log 2>&1 || { final FAILED "preflight (see logs/preflight.log)"; exit 2; }
final queued "workers A1 (gpu 0) and B->A2 (gpu 1) waiting for project GPU lock + idle GPU (3 checks)"
$PY -I $CODE/stop_acq_v21a.py worker --worker A1 --gpu 0 >> $LOGS/worker_A1.log 2>&1 & PA=$!
$PY -I $CODE/stop_acq_v21a.py worker --worker B --gpu 1 >> $LOGS/worker_B.log 2>&1 & PB=$!
echo "A1=$PA B=$PB" > $OUT/state/worker.pids
log "workers started: A1 pid $PA, B pid $PB"
wait $PA; RA=$?; wait $PB; RB=$?
log "workers finished rc A1=$RA B=$RB"
$PY -I $CODE/stop_acq_v21a.py check >> $LOGS/check.log 2>&1; RC=$?
if [ $RA -eq 0 ] && [ $RB -eq 0 ] && [ $RC -eq 0 ]; then
  final COMPLETED "all batches rendered; completeness + S-INIT pass; see analysis/acquisition_checks.json (detectors not run here)"
else
  final COMPLETED_WITH_ERRORS "worker A1 rc=$RA, B rc=$RB, check rc=$RC; inspect logs before any rerun"
fi
