#!/usr/bin/env bash
# Section 8 follow-up (exploratory, read-only on frozen outputs). Writes only under results_continuation/section8_followup/.
set -u
F=$HOME/Do_with_collected_data/scdf/results_continuation/section8_followup
PY=$HOME/miniconda3/envs/scdf-carla/bin/python
echo "{\"stage\":\"RUNNING\",\"utc\":\"$(date -u +%FT%TZ)\"}" > $F/STATUS.json
cd /tmp
$PY -I $F/code/lane_failure_types.py > $F/logs/lane_failure_types.log 2>&1; a=$?
$PY -I $F/code/stop_fp_matched.py > $F/logs/stop_fp_matched.log 2>&1; b=$?
st=COMPLETED; [ $a -ne 0 -o $b -ne 0 ] && st=FAILED
echo "{\"stage\":\"$st\",\"utc\":\"$(date -u +%FT%TZ)\",\"rc_lane\":$a,\"rc_stop\":$b}" > $F/STATUS.json
(cd $F && sha256sum code/* > logs/code_sha256.txt)
