#!/usr/bin/env bash
# D-5 re-check only (no rendering). Writes STATUS.json COMPLETED only if the corrected check exits 0; otherwise
# COMPLETED_WITH_ERRORS and the detector stage stays blocked. Original failed check preserved in evidence/d5_original_failed_check.
set -u
REPO=~/Do_with_collected_data/scdf
CODE=$REPO/continuation/m1v2_1_stop_acq_d5
OUT=$REPO/results_continuation/m1v2_1_stop_acq
PY=~/miniconda3/envs/scdf-carla/bin/python
export PYTHONDONTWRITEBYTECODE=1
exec 9>$OUT/state/orchestrator.lock
flock -n 9 || { echo "acquisition orchestrator lock held; not running"; exit 1; }
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $OUT/logs/orchestrator.log; }
sha256sum $CODE/check_d5.py $CODE/run_check_d5.sh $REPO/continuation/m1v2_1_stop_acq/stop_acq_v21a.py $OUT/protocol/D5_ORIGIN_TABLE.json > $OUT/state/code_sha256_d5_check_$(date -u +%s).txt
log "D-5 re-check START (no rendering)"
( cd /tmp && $PY -I $CODE/check_d5.py ) >> $OUT/logs/check_d5.log 2>&1; RC=$?
log "D-5 re-check rc=$RC"
if [ $RC -eq 0 ]; then
  printf '{"utc": "%s", "stage": "COMPLETED", "detail": "workers rc=0 (01:50 UTC); acquisition check re-run under deviation D-5 (coordinate-frame correction of the pose comparison only; tolerance unchanged) rc=0; original failed check in evidence/d5_original_failed_check", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$$" > $OUT/STATUS.json
else
  printf '{"utc": "%s", "stage": "COMPLETED_WITH_ERRORS", "detail": "D-5 re-check rc=%s; detectors stay blocked", "orchestrator_pid": %s}\n' "$(date -u +%FT%TZ)" "$RC" "$$" > $OUT/STATUS.json
fi
log "STATUS $(cat $OUT/STATUS.json)"
exit $RC
