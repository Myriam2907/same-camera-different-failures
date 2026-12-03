# STOP ground-truth completeness check (read-only; 2026-11-19)

Method:
- Clustered RF-DETR and YOLO boxes with IoU < 0.1 to GT (results/final/stop_*/*_raw_boxes.csv, all 35 recordings).
- Visually inspected crops on real PNGs only (spurious_crops.png, spurious_context.png, left_plate_zoom_clear_trial1.png).
- Checked the CARLA STOP inventory (results_continuation/m1_feasibility/f3/stop_signs_inventory.csv): Town10HD has
  3 STOP actors (631-633) at the development junction.

Findings:
- GT contains the single ego-applicable sign (stop3). No missing front-facing STOP sign was found in the inspected
  frames.
- Spurious boxes fall in three groups:
  - (a) Distant building facade banners near the image centre and horizon: genuine false positives.
  - (b) Featureless fog in the horizon band: genuine false positives.
  - (c) Left-side signage from sample 118 onward: the BACK of a cross-street STOP sign (dark octagonal plate) and a
    yield sign. These are real objects that do not apply to ego.
- Attribution is by location: horizon band y 300-385; left = x < 300 and sample >= 118; centre = x 560-760. Crops
  spot-check the attribution; it was not verified box by box.

| detector@op | spurious | left signage (c) | centre facade (a) | other horizon/fog (b) | other rows |
|---|---|---|---|---|---|
| YOLO@0.041 (original) | 318 | 289 (91%) | 0 | 23 | 6 |
| YOLO@0.034 (fpb 0.05, v2) | 348 | 305 (88%) | 0 | 32 | 11 |
| RF-DETR@0.043 (original) | 8646 | 1781 (21%) | 4369 (51%) | 2217 (26%) | 279 |
| RF-DETR@0.292 (fpb 0.05, v2) | 349 | 271 (78%) | 54 | 24 | 0 |

M0 spurious-STOP failures with an accepted left-signage box: YOLO 194/211 (92%); RF-DETR 213/266 (80%).

Claim corrections:
1. The original "RF-DETR far more FP boxes" claim stands. The excess consists of genuine false positives (facade and
   fog); outside group (c), RF-DETR has 6865 boxes vs YOLO 29.
2. At a common FP budget, most remaining false positives of BOTH detectors are detections of real, non-applicable
   signage. "False positive" therefore means "not the ego-applicable sign" (the GT definition), not "nothing there".
3. M0 "spurious STOP" labels mostly encode rear-plate/yield detections near the junction (10-16 m). They are
   scene-specific and definition-dependent; reinterpret accordingly.
