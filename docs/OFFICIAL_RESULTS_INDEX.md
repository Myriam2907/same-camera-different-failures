# Official results index

Paths are under `results_continuation/` unless noted; code is under `continuation/`. Tier labels follow `docs/FINAL_CONSOLIDATION.md` and `FINAL_RESEARCH_PACKAGE/COMPREHENSIVE_RESEARCH_REPORT.md`. Frozen hashes: `FINAL_RESEARCH_PACKAGE/REPRODUCIBILITY_GUIDE.md` §2. Raw renders are excluded (`EXCLUDED_FILES.md`).

## A. Confirmatory-protocol results (frozen hypotheses, independent scenes)
Evidence tiers are as defined in each protocol. **Within IMON-1 only M-H2 is confirmatory** (Holm over 2 tests); M-H1 and M-H3 are estimation with a pre-set criterion, M-H4 is a descriptive criterion, and everything else in IMON-1 (T-L2, E-S2, per-fog tables, alpha = 0.10, original operating point, other targets) is exploratory without multiplicity adjustment.
| Directory | Result | Protocol / plan | Code |
|---|---|---|---|
| `m1v2_1a_lane_eval/` | `analysis/lane_results.json` (lane, v2.1a) | `m1v2_1a_lane_eval/frozen/analysis_plan.json`, `m1v2_1a_lane/protocol/`, `m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json` | `continuation/m1v2_1a_eval/analyze_lane_v21a.py` |
| `m1v2_1_stop_acq/` | `analysis/stop_results.json` (STOP) | `m1v2_1_stop_acq/frozen/analysis_plan.json`, `protocol/`, `m1v2_1_stop_screen/frozen/encounter_list.json` | `continuation/m1v2_1_stop_acq/analyze_stop_v21a.py` |
| `independent_monitoring/` | IMON-1 on the independent scenes (`SUMMARY.md`, `analysis/`, `scores/`, `figures/`): **M-H2 confirmatory**; M-H1/M-H3 estimation; M-H4 descriptive; all else exploratory (`protocol/PROTOCOL.md`) | `independent_monitoring/protocol/PROTOCOL.md` | `independent_monitoring/code/` (`run_all.sh`) |

Caveats recorded in the package: lane route I116_Town06_straight fails L-G3 (excluded); STOP keeps 14 encounters after SG2 and the zero-flip sensitivity rule would leave it descriptive (`FINAL_RESEARCH_PACKAGE/COMPREHENSIVE_RESEARCH_REPORT.md` §5).

Supporting acquisition/design: `m1v2_1a_lane/` (12,600 renders, gates), `m1v2_1_stop_screen/` (encounter screen), `m1v2_1a_lane_audit/`, `m1v2_r2/` (final design, frozen protocols; `R2_REPORT.md` is withheld for privacy, see `EXCLUDED_FILES.md` §6), `m1v2_design/`.

## B. Audit and manuscript preparation
| Directory | Content |
|---|---|
| `collaborator_review/` | C1–C25 audit, verification matrix, STOP spurious-box and alert-budget audits (`README.md`, `SHA256SUMS.txt`) |
| `paper_preparation/` | consolidation V2, readiness checklist, text and related-work corrections, figures P1–P3 |

## C. Exploratory / failed-gate (not confirmatory)
| Directory | Status |
|---|---|
| `m1_lane/`, `m1_lane_posthoc/` | M1-Lane: **frozen gate VB1 FAILED** (33 flips = 5.85 % of failures > 5 %); post-hoc evaluation is EXPLORATORY |
| `m1_lane_pilot/`, `m1_feasibility/`, `m1_inventory/`, `m1_stability/` | pilots, feasibility gates, route/STOP inventories, render-stability tests behind the M1 decisions |
| `m1v2/`, `m1v2_r1/` | M1 v2 pilot (NO-GO) and r1 remediation |
| `m1v2_1_lane/`, `m1v2_1a_lane_reload_diag/` | v2.1 lane acquisition **failed gate L-G3 on 15/28 routes** (sky-cloud render state); the reload diagnostic motivated amendment v2.1a |

## D. Development-route results (one route; DEV-FROZEN or DEV-POSTHOC; not independently validated)
| Directory | Content |
|---|---|
| `stop_reeval/`, `stop_gt_check/` | STOP re-evaluation (server_v1/v2), GT completeness check |
| `lane_eval/`, `lane_baselines/` | UFLD-v2 L1 multi-distance evaluation; CLRNet / LaneATT baselines |
| `fourier_ablation/` | Fourier Fog30 anomaly ablation |
| `monitoring/`, `stop_monitoring/` | M0 and extensions (`m0_ext`); STOP energy/Mahalanobis (`eval_run_3` = `eval_run_4`; `*_SUPERSEDED` kept as history) |
| `tier_a/`, `tier_a_server/` | reproduction of the saved manuscript results (24/24 checks) |
| `section8_followup/`, `section8_validation/` | Section 8 follow-up and validation |

## E. Historical (pre-continuation)
Original pipeline and results behind manuscript V1–V4.1: repository-root scripts, `analysis/`, `carla/`, `common/`, `lane/`, `sign/`, `monitor/`, `results/`, `logs/`. Not modified by this release.

## Traceability
`FINAL_RESEARCH_PACKAGE/MASTER_RESULTS_REPORT.md` lists each manuscript table, figure and statistic with its source file; `FINAL_RESEARCH_PACKAGE/verification/VERIFICATION_RESULTS.csv` records 39 checks (0 mismatches). `VERIFICATION.md` records this release's file-level hash check.
