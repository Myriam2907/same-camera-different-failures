"""One-off: writes the frozen STOP acquisition amendment (refuses to overwrite). Run from the repo root."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


R = "results_continuation/"
Cd = "continuation/m1v2_1_stop_acq/"
p = Path(R + "m1v2_1_stop_acq/protocol/M1V2_1A_STOP_ACQ_AMENDMENT.json")
assert not p.exists(), "amendment exists"
am = {
    "name": "M1 v2.1a-S STOP acquisition amendment (render procedure only: per-batch world re-initialisation)",
    "status": "FROZEN", "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "amends": "results_continuation/m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json (sha db17531c...; unchanged except as stated here)",
    "approved_by_user": "2026-11-21 (confirmatory STOP stage approved; render option 'Reload every batch' chosen by the user)",
    "preregistration_note": "frozen BEFORE any detector-stage render and before any detector has been run on any v2.1 STOP render",
    "reason": "session A renders 7 fogs and session B 2 fogs per encounter; the frozen run_batch2 reloads only on town change, so A/B "
              "would reach fog 0/60 at different simulation times. In Lane v2.1 this made L-G3 fail (sky clouds depend on sim time "
              "since load_world); the Lane v2.1a reload fix passed 56/56 pairs.",
    "changes": {
        "R1_world_reinit_every_batch": "before every batch (encounter x fog x session): current world synchronous dt 0.05; "
                                       "client.load_world(town, reset_settings=False); verify synchronous, dt, map; then the frozen "
                                       "carla_r2.run_batch2 unchanged (incl. 300 streaming ticks on large maps)",
        "R2_SINIT_gate": "elapsed sim time right after re-init within 0.10 s of the PER-TOWN reference (first probe re-init of that town "
                         "in this run); 2 probe re-inits per town and server before rendering; violation stops the worker (never "
                         "retried or excluded silently)",
        "R3_worker_layout": "A1 gpu 0: session A fog 0/60 all encounters + other 5 fogs of half 1; B gpu 1: session B fog 0/60, then "
                            "fresh server A2: other 5 fogs of half 2 (halves alternate in (town, unit) order)",
        "R4_poses": "30 evenly spaced over the eligible 8-60 m poses of the frozen GT of each encounter (np.linspace rounded, unique; "
                    "same rule as carla_r2.gt_rows with 30 instead of the screening 20); frozen in frozen/acq_frames.csv before any render",
        "R5_segmentation": "segmentation sensor at fog 0 in both sessions (as in the screen); not used by the detector stage",
        "R6_client_timeout": "900 s (large maps); operational"},
    "unchanged": {
        "encounters": "the frozen 16-encounter list only",
        "detectors_thresholds": "YOLO26s and RF-DETR-L thresholds frozen from the development route (original + fpb 0.05); HSV and "
                                "template baselines; no retuning",
        "gates": "SG2 blind (flips <= 1, or <= 1 % if >= 100 poses, per detector / fog / label); confirmatory only if >= 10 encounters "
                 "from >= 2 towns after SG2; > 25 % SG2 failures -> descriptive",
        "hypotheses": "H-S1, H-S2 (2 tests), H-S3; exact two-sided sign tests; Holm across 4 tests; ROI_ONLY in H-S1/H-S2 only"},
    "inputs": {"stop_protocol_sha256": sha(R + "m1v2_r2/protocols/M1V2_1_STOP_PROTOCOL.json"),
               "encounter_list_sha256": sha(R + "m1v2_1_stop_screen/frozen/encounter_list.json")},
    "code_sha256": {f: sha(Cd + f) for f in ["stop_acq_v21a.py", "run_stop_acq.sh"]}}
p.write_text(json.dumps(am, indent=1))
Path(R + "m1v2_1_stop_acq/protocol/frozen_sha256.json").write_text(json.dumps({p.name: sha(p)}, indent=1))
print(sha(p), am["inputs"], am["code_sha256"])
