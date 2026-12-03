# Audit of r2 deviation D-3 (SG4b lane check)

Date: 2026-11-19, about 22:50 UTC. CPU only: OpenDRIVE through `carla.Map`, no CARLA server.

- Script: `continuation/m1v2_1/audit_d3.py`.
- Outputs: `results_continuation/m1v2_1_stop_screen/d3_audit/`, which contains `audit.json`, `d3_code_diff.patch`, `pre_post.csv`, `positive_checks.csv` and `negative_control.csv`.
- Nothing in r2 was modified:
  - `DEVIATIONS.md` (D-1 to D-4) is unchanged.
  - `analysis/stop_r2_encounters.preD3.csv` (the pre-fix exclusions) is kept.
  - A copy of the pre-D3 code is saved as `analyze_r2_stop.preD3_copy.py` in this directory.

**Verdict: D-3 is consistent with the original frozen rule, and the pre-D3 implementation violated it.** The three restored encounters are independently verified.

## 1. Frozen wording

From `frozen_r2/diag_plan.json`, frozen at 17:25 UTC before any r2 render:

> SG4b_lane: "trigger waypoint road/lane == route's last pre-junction road/lane (sign governs the ego lane)"

## 2. Exact code change (13 changed lines, `d3_code_diff.patch`)

| | Pre-D3 (D-1 version) | Post-D3 (frozen sha) |
|---|---|---|
| Start pose | `route.iloc[0]`, which is 49–61 m from the sign because route rows run far to near | the route pose nearest the sign (7.5–9.5 m) |
| Walk | up to 30 m forward, always taking the first branch, through junctions | up to 30 m forward; stops at the junction entry or a branch point; junction lanes are not recorded |
| Test | the trigger road/lane is anywhere on that walk | the trigger road/lane is among the pre-junction road/lanes just before the junction |

The post-D3 test is what the frozen text says: the route's last pre-junction road/lane. The pre-D3 test checked a different thing, namely whether a first-branch walk from 50–60 m back happens to reach the trigger lane.

## 3. Pre/post results (`pre_post.csv`)

- 7 encounters changed SG4b from False to True.
- 3 of them changed class from EXCLUDED to PRIMARY: D2_Town05_j359, D2_Town07_j402 and ALT_Town05_j1930_s533.
- The other 4 stay EXCLUDED for other gates: s557 and s559 fail SG3, and s745 and s758 fail SG1.
- No encounter changed from True to False.

## 4. Independent checks, using a different method from D-3 (`positive_checks.csv`, 12 Town05/07 encounters)

| Check | Method | Result |
|---|---|---|
| a. Construction | Re-generate the approach from the matched STOP trigger with the GT procedure (`walk_back` 70 m), then measure each route pose's distance to it | 12/12 lie on the trigger lane chain; max deviation ≤ 6e-14 m |
| b. Heading | Route pose nearest the sign vs the trigger lane heading | 12/12 within 1.0° |
| c. Reverse walk | The road/lane of the nearest pose appears when walking back from the trigger | 12/12 |
| Post-D3 function | | accepts 12/12 and agrees with a ∧ b ∧ c on every encounter |
| Pre-D3 function | | accepts 5/12, i.e. 7 false rejections |

## 5. Negative control (`negative_control.csv`)

Every other STOP actor's trigger at the same junction was substituted as if it were the ego sign. That gives 54 triggers, all on a different lane from the true trigger.

- **Post-D3:** 0/54 false accepts.
- **Pre-D3:** 2/54 false accepts (j359 with actor 60, and s758 with actor 169).

So the pre-D3 check was wrong in both directions. The post-D3 check rejects every wrong lane, so it does not pass everything.

## 6. The three restored encounters

None of these numbers depend on D-3:

| Encounter | Trigger match | Route on trigger lane | Heading | Pixel / seg (r2, 7 fogs × 2 sessions) | Front face (red fraction) | Visible |
|---|---|---|---|---|---|---|
| D2_Town05_j359 | 0.005 m | yes (1e-14 m) | 0.0° | SG1g/SG1r p95 ≤ 5.4e-4; seg agreement passes | 0.38 | 100 % |
| D2_Town07_j402 | 0.003 m | yes | 0.0° | p95 ≤ 4.4e-4; seg agreement passes | 0.40 | 100 % |
| ALT_Town05_j1930_s533 | 0.003 m | yes | 0.0° | p95 ≤ 5.6e-4; seg agreement passes | 0.57 | 100 % |

Visual check (`m1v2_r2/analysis/stop_qa_sheets/`): each sheet shows a red, ego-facing STOP sign with the box on the sign, from 8 m out to 40–60 m.

- j402: a utility pole partly covers the left edge of the sign at 9 m.
- s533: a fence partly covers the sign at some distances.

Both still pass SG5 (visible at 100 % of poses), and these partial occlusions are realistic.

## Caveat

D-3 was found after seeing the r2 results, so it is outcome-aware. The audit shows the fix restores the frozen rule rather than loosening it:

- the post-D3 check passes all the independent positive checks;
- it rejects all 54 wrong-lane triggers;
- it changed no gate threshold.

D-1 to D-4 stay recorded in r2 `DEVIATIONS.md`.
