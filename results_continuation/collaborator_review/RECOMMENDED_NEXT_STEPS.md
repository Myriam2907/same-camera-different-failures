# Recommended next steps

Ordered by value for the manuscript, with what needs approval.

1. **Apply the wording and count corrections C1–C20 to a V4.2 copy** (V4.1 stays preserved). Needs approval to edit the manuscript. No computation needed. The two with the most reviewer impact are C1/C2 (lane reach = availability; "blind to confident wrong outputs") and C7–C10 (FP definitions and the alert-budget specification).
2. **Decide the FP wording for H-S1** (C7, C8, C18): report SPUR and the one-to-one FP side by side in Table `tab:fptransfer`, add the non-signage matched numbers to Table S12. The data are ready in `data/A1_*` and in `section8_followup/stop/`. Optional, CPU, minutes: recalibrated bootstrap CIs for the non-signage definition (needs approval to run).
3. **Ask the authors two questions** that the files cannot answer: why the distance oracle for spurious boxes is oriented towards nearer frames (P0-3 item 4), and which sign types `get_level_bbs(TrafficSigns)` returned near the ego sign (P0-1; an actor query needs a CARLA server, so it needs approval).
4. **Approve (or decline) the independent-scene monitoring evaluation** in `INDEPENDENT_SCENE_MONITORING_FEASIBILITY.md`. Smallest useful version: CPU only, no inference, no rendering; image-only scores plus the no-box indicator, STOP confidence and box-level confidence on 14 encounters and 21 lane routes, with leave-one-town-out calibration. Before it starts: review the draft protocol, freeze it with hashes, smoke-test on synthetic data, generate scores without labels, then join labels once.
   A second, optional stage (needs a separate approval) re-extracts UFLD anchor outputs, CLRNet/LaneATT confidences and STOP logits.
5. **Re-derive the CARRIED rows** of `VERIFICATION_MATRIX.csv` (R_sign block, lane-gate table, Fig. 1/2, Fig. P1/P2/P4 data, remaining supplementary tables); read-only, about an hour. Do this before any submission.
6. **Archive refresh and commit** (open since the previous session): the archive predates the later outputs; this package would need to be included. Needs approval.
7. **If the monitoring evaluation is declined:** keep the monitoring section as development-route only (it already says so), apply C1, C2, C6, C10, C12, C20, and cut the repeated caveats (C21–C23) so the paper's confirmatory scope is clear.
