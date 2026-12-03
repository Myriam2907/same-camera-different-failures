#!/usr/bin/env bash
# M1 v2.1-STOP SCREENING ONLY (pixel/seg/geometry; no detector). Run inside tmux session scdf-m1v2-stop-screen. Resumable:
#   bash continuation/m1v2_1/run_stop_screen_v21.sh
# Single instance (flock). GPU steps wait for an exclusive project GPU lock AND an idle GPU before starting CARLA.
# Never writes outside results_continuation/m1v2_1_stop_screen.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1
OUT=$REPO/results_continuation/m1v2_1_stop_screen
LOGS=$OUT/logs
PY=~/miniconda3/envs/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $LOGS $OUT/state
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "another STOP-screen orchestrator holds the lock; not starting"; exit 1; }
echo $$ > $OUT/state/orchestrator.pid
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOGS/orchestrator.log; }
final() { printf '{"utc": "%s", "stage": "%s", "detail": "%s", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$1" "$2" "$$" > $OUT/STATUS.json; log "STATUS $1 $2"; }
log "START orchestrator pid $$"
final preflight "verifying protocol/code sha256, seeded order reproduction (CPU)"
$PY -I $CODE/stop_screen_v21.py preflight >> $LOGS/preflight.log 2>&1 || { final FAILED "preflight (see logs/preflight.log)"; exit 2; }
$PY -I $CODE/stop_screen_v21.py drive >> $LOGS/driver.log 2>&1; RC=$?
if [ $RC -ne 0 ]; then final COMPLETED_WITH_ERRORS "driver rc=$RC (see logs/driver.log); rerun this script to resume"; exit $RC; fi
log "driver finished rc=0 (driver wrote STATUS.json)"
