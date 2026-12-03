# Related work (Section 2): corrections for the manuscript

- **Date:** 2026-11-23.
- **Scope:** this document supersedes specific rows and statements of `docs/related_work_section2.md` (sha `5dec624a…`), which is preserved unchanged.
- Metadata checks are in `REFERENCE_AUDIT.md`.

## 1. Monitoring-baseline table (§2.3): corrected rows

| Family | Baseline | Source | Status (corrected) |
|---|---|---|---|
| model-dependent | energy score | Liu et al., NeurIPS 2020 | Lane: `lane_energy_far`, `lane_exist_energy_far` (tested). **STOP: implemented and tested** as `stop_energy_top` (adapted to sigmoid heads), development route, `stop_monitoring/eval_run_3` (= run 4). |
| model-dependent | Mahalanobis feature distance | Lee et al., NeurIPS 2018 (single Gaussian, Ledoit-Wolf) | Lane: `lane_maha_feat` (tested). **STOP: implemented and tested** as `stop_maha` (fixed RF-DETR feature hook), development route, `eval_run_3`. |
| model-dependent | MC-Dropout | Gal & Ghahramani 2016; Miller et al. 2018 | Not implemented (justified, S7 §2). Unchanged. |
| model-dependent, learned | ConfidNet, MetaDetect, Rahman 2019/2021 | — | Not implemented (needs training; plan §9). Unchanged. |

## 2. Comparison table (§2.1), row "This study": corrected

| Field | Old | Corrected |
|---|---|---|
| Scene diversity | "1 development route (35 runs) + 16 new CARLA routes (lane, exploratory)" | "1 development route (35 runs; development only) + independent scenes under frozen protocols: lane 21 routes / 6 towns, STOP 14 encounters / 5 towns (confirmatory task-level hypotheses). Monitors evaluated on the development route only." |
| Tasks | "lane detection + STOP detection (4 detectors)" | "lane detection (UFLD-v2, CLRNet, LaneATT) + STOP detection (YOLO26s, RF-DETR-L; HSV and template baselines)" |

## 3. Venue and status corrections for closest prior work

| Work | In `related_work_section2.md` | Corrected citation status |
|---|---|---|
| Sun et al., "See Yourself in Others: Attending Multiple Tasks for Own Failure Detection" | arXiv:2110.02549, "check venue before citing" | **ICRA 2022**, pp. 8409-8416 (Researchr/DBLP-derived record; library catalogue). The DOI suffix is not confirmed: check IEEE Xplore before citing. |
| Keser et al., "Benchmarking Vision Foundation Models for Input Monitoring in Autonomous Driving" | arXiv:2501.08083 (preprint) | **BMVC 2025** (Sheffield, 24-27 Nov 2025; paper 1036 in the BMVA proceedings). One venue page calls it the "35th" BMVC and another the "36th"; the conference site states 36th. Cite as "BMVC 2025" and verify the proceedings entry. |
| Becker et al., "Self-Aware Object Detection via Degradation Manifolds" | arXiv:2602.18394 (preprint; agent-read) | Still an **arXiv preprint** (v1, 20 Feb 2026). Authors: S. Becker, S. Weiss, W. Hübner, M. Arens. Cite as a preprint. |

## 4. Contribution statement (§2.2): wording update for Section 8

Append to the revised statement:

> Beyond the development route, task-level fog effects were tested on independent CARLA scenes under frozen protocols. The UFLD-v2 far-lane loss and its model specificity were confirmed. The STOP detector comparison was operating-point dependent. The monitor comparison itself was not repeated on the independent scenes.

## 5. References to add to the manuscript

These works are used by the analysis but are absent from the original 10-item reference list:
- CLRNet: Zheng et al., CVPR 2022.
- LaneATT: Tabelini et al., CVPR 2021.
- Lee et al., NeurIPS 2018.
- Liu et al., NeurIPS 2020.
- Hendrycks & Gimpel, ICLR 2017.
- NIQE: Mittal et al., SPL 2013.
- BRISQUE: Mittal et al., TIP 2012.
- Ledoit & Wolf, 2004.
- Geifman & El-Yaniv, NeurIPS 2017.
- The closest prior work in §3.
- Kong et al., 2019.
- Rahman et al., IROS 2019.

The metadata status of each is in `REFERENCE_AUDIT.md`.
