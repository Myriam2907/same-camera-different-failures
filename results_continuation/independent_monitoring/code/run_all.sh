#!/bin/bash
# IMON-1 full CPU-only run. Resumable by stage markers; stops on any error.
set -euo pipefail
cd ~/Do_with_collected_data/scdf
P=~/miniconda3/envs/scdf-det/bin/python
C=results_continuation/independent_monitoring/code/imon.py
D=results_continuation/independent_monitoring
L=$D/logs
t0=$(date +%s)
echo "start $(date -u +%FT%TZ)" | tee $L/full_run.log
[ -d $D/scores ] || $P -I $C scores 2>&1 | tee $L/scores1.log
[ -d $D/scores_pass2 ] || $P -I $C scores --tag _pass2 2>&1 | tee $L/scores2.log
for f in image_features.csv image_profiles.npy stop_output_scores.csv; do cmp $D/scores/$f $D/scores_pass2/$f; echo "$f identical" | tee -a $L/full_run.log; done
$P -I $C align 2>&1 | tee $L/align_full.log
[ -f $D/protocol/scores_frozen.json ] || $P -I $C freeze_scores 2>&1 | tee $L/freeze_scores.log
IMON_SMOKE_OVERWRITE=1 $P -I $C analyze --smoke 2>&1 | tee $L/smoke_full.log
echo "smoke ok $(date -u +%FT%TZ)" | tee -a $L/full_run.log
$P -I $C analyze 2>&1 | tee $L/analyze.log
$P -I $C figures 2>&1 | tee $L/figures.log
echo "done $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - t0 ))" | tee -a $L/full_run.log
