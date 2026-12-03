# STOP v2.1a acquisition: deviation log

## D-5 (2026-11-22, written before the corrected check was run) coordinate-frame correction of the acquisition pose check
Approved conditionally by the user on 2026-11-22, with independent coordinate-frame verification required first.

**Failure.** The acquisition orchestrator finished at 2026-11-22T01:50Z: 144/144 batches, both workers rc=0, S-INIT pass. The check (stop_acq_v21a.py cmd_check, sha 106402ec...) returned rc=3. The pose check failed on all 99 batches of the 11 Town12/Town13 units, with max_cam_dev_m between 4242.64 and 7071.07 m. Every other batch passed. The original check outputs, logs and STATUS files are preserved, hash-verified and read-only, in evidence/d5_original_failed_check/ (preservation_manifest.json sha 6c2fef4e..., which also hashes all 5,568 render files and the 4 frozen files).

**Cause (verified).** frames_rendered.csv stores image.transform, the transform in the sensor-data header. On large maps CARLA rebases the world origin. image.transform is reported relative to the rebased origin O, while the planned pose (frozen route, CARLA map API) and actor.get_transform() are in the global API frame.

**Independent verification.**
- Method: CARLA API probe, 2026-11-22 17:41-18:59 UTC, run in tmux scdf-d5-probe on ports 2770/2780 under the project GPU locks. No PNGs were saved and nothing was written to project outputs. It covered all 12 large-map units plus a Town07 control. It reproduces stop_acq reinit and the carla_r2.run_batch2 placement/tick sequence and records three transforms per pose.
- Result: camera.get_transform() - image.transform = O, a single integer-metre vector per unit. The per-frame spread is <= 1.04e-3 m (float32 rounding), z = 0, and the rotation difference is 0.
- API camera vs planned camera: <= 7.3e-4 m. This is direct evidence that the cameras were placed as planned.
- O is 0 for Town15 j1052 (within the rebase distance) and for the Town07 control.
- For every one of the 144 acquisition batches, recorded - planned = -O. Corrected max deviation is 8.6e-4 m, and 144/144 batches are < 0.01 m.
- Evidence is in evidence/d5_coordinate_frame/ (probe CSVs, logs, scripts, per-unit/per-batch tables).
- A naive rule, "O = centre of the 2 km tile containing the camera", fails for 3 units. O therefore comes from API measurement, not from a formula or from the acquisition data.

**Change.** Only the pose comparison is changed: global = recorded + O, using the frozen table protocol/D5_ORIGIN_TABLE.json (sha 70c5d276...). Non-large towns use O = 0, which is identical to the original check. Implementation: continuation/m1v2_1_stop_acq_d5/check_d5.py (sha 042829a2...) executes the frozen cmd_check with exactly one source line replaced; the script asserts the frozen sha and the one-line diff. The wrapper run_check_d5.sh (sha bef02068...) writes STATUS COMPLETED only if the corrected check exits 0.

**Unchanged.**
- The 0.01 m tolerance, completeness, S-INIT, SG1 (informational), the exit codes, all scientific gates and thresholds, the frozen encounter list, acq_frames, the analysis plan, and the detector, template and analysis code.
- No re-render. No image was altered.

**SG1 anomaly kept.** LM_Town12_j15186 fog 0 A/B SG1 p95 is roi 0.043 / global 0.016 (all other unit x fog combinations <= 1e-3). This is informational and recorded here unchanged. SG2 (label flips A vs B) evaluates this encounter blindly under the frozen analysis plan, like the other 15. No special handling.
