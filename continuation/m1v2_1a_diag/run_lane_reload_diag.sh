#!/usr/bin/env bash
# M1 v2.1a L-B diagnostic orchestrator. Run inside tmux session scdf-m1v2-1a-diag. Resumable:
#   bash continuation/m1v2_1a_diag/run_lane_reload_diag.sh
# 4 routes; session A (gpu 0): fog 0/30/60, session B (gpu 1): fog 0/60; world reload before every batch. No inference.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1a_diag
OUT=$REPO/results_continuation/m1v2_1a_lane_reload_diag
LOGS=$OUT/logs
PY=~/miniconda3/envs/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $LOGS $OUT/state
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "another diag orchestrator holds the lock; not starting"; exit 1; }
echo $$ > $OUT/state/orchestrator.pid
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOGS/orchestrator.log; }
final() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; log "STATUS $1 $2"; }
log "START orchestrator pid $$; code sha256: $(sha256sum $CODE/lane_reload_diag.py | cut -c1-16)"
sha256sum $CODE/* > $OUT/state/code_sha256_at_launch_$(date -u +%s).txt
final running "workers A (gpu 0) and B (gpu 1) waiting for project GPU lock + idle GPU, then rendering"
$PY -I $CODE/lane_reload_diag.py worker --session A --gpu 0 >> $LOGS/worker_A.log 2>&1 & PA=$!
$PY -I $CODE/lane_reload_diag.py worker --session B --gpu 1 >> $LOGS/worker_B.log 2>&1 & PB=$!
echo "A=$PA B=$PB" > $OUT/state/worker.pids
log "workers started: A pid $PA, B pid $PB"
wait $PA; RA=$?; wait $PB; RB=$?
log "workers finished rc A=$RA B=$RB"
$PY -I $CODE/lane_reload_diag.py check >> $LOGS/check.log 2>&1; RC=$?
if [ $RA -eq 0 ] && [ $RB -eq 0 ] && [ $RC -eq 0 ]; then
  final COMPLETED "diagnostic rendered + checked; see analysis/diag_summary.json (no inference)"
else
  final COMPLETED_WITH_ERRORS "worker A rc=$RA, B rc=$RB, check rc=$RC; rerun this script to resume"
fi
