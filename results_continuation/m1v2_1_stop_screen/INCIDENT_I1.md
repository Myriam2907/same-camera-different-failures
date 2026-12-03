# Incident I-1 — STOP screen GT abort and orphan CARLA server (operational, not a protocol deviation)

Recorded 2026-11-20 ~17:40 UTC, before resuming. Evidence (SHA256SUMS inside): `evidence/incident1_20261120/`.

## What happened (verified from logs)
- 05:37:59–05:38:13 UTC: GT for `LM_Town13_j4277` raised `queue.Empty` (camera frame not delivered within 60 s during
  large-map streaming) — same signature as r2 `LM_Town13_j5282`. The frozen code caught it, wrote GT DONE with `error`
  (-> EXCLUDED_ONLINE_ERROR) and restarted the CARLA server on port 2370.
- The restarted server (sh pid 793227 / CarlaUE4 pid 793235, pgid 793227) hung (log ends after boot; 101 % CPU).
- GT for `LM_Town13_j6174` waited for the 1200 s client timeout; `carla::client::TimeoutException` -> std::terminate
  (rc -6) at 05:58:13; Python `finally` did not run -> orphan server + `frozen/gt/LM_Town13_j6174.partial` (empty).
- Driver stopped: STATUS COMPLETED_WITH_ERRORS (driver rc=1).

## Cleanup (approved by user 2026-11-20)
- Re-verified: owner user1, pgid 793227 == state/server_2370.pid, ppid 1, ports 2370-2372 only, no clients.
- 17:31:41 SIGTERM to pgid 793227 (ignored, hung) -> 17:32:12 SIGKILL; 0 processes left; ports free; GPUs 0 MiB.

## Operational change (bounded retry; code backup state/stop_screen_v21.pre_incident1.py, hashes state/code_sha256_incident1.txt)
- `run_round()` runs the GT / render subprocesses under a watchdog: an in-progress `.partial` created by that subprocess
  with no progress for 900 s => subprocess group killed, its CARLA server stopped (our pidfile/port only), step re-run
  (resume skips DONE work). Max 4 restarts per step per round, then the driver stops for review.
- A GT unit / render batch with 2 technical failures (hang or abort) is closed through the paths the frozen code already
  uses for caught online errors (GT meta `error`, `FAILED_<session>` marker) => EXCLUDED_ONLINE_ERROR.
- `LM_Town13_j6174` is pre-counted as technical attempt 1 (state/incident1_technical_attempts.json), conservatively,
  although the hang may belong to the restarted server rather than to j6174. `LM_Town13_j4277` keeps its original
  single-error EXCLUDED_ONLINE_ERROR (frozen behaviour, r2 j5282 precedent); it is not retried.
- Outputs now also report technical vs scientific exclusions and the technical failure rate (`exclusion_type`,
  `tech_summary`).

## Explicitly unchanged
Scientific gates SG1-SG5 and thresholds, frozen expansion order (frozen/units.json, expansion_order.csv), round sizing
(ceil(need/0.6)), TARGET 16 / CAP 40, the rule that every expansion candidate (incl. technical exclusions) counts as an
attempt toward the cap, frozen protocols and r2 code (sha verified by preflight). No detector is run.

## Round 0 (fog-60 re-screen) — recomputed read-only before resume (evidence/.../round0_recomputed.json)
5/9 still count: PRIMARY j5463, j16147; ROI_ONLY j1052, j19359, j14758. EXCLUDED (scientific, SG1r at fog 60):
j19625, j11369, j5684, j1541. Base count 4 small-map + 5 = 9; need 7.

## I-1b — resume bug found on first resume (2026-11-20 17:37 UTC)
First resume (orchestrator pid 2159330) stopped after preflight with `KeyError: LM_Town13_j6174` in `gt_of()`:
`cmd_drive` evaluated the recorded round-1 units before re-running that round's GT/renders (pre-existing resume bug;
without the KeyError it would have classed round-1 units PENDING and started round 2). Nothing changed: rounds.json is
identical to the evidence copy; only the 9 round-0 QA sheets were regenerated (deterministic derived images).
Fix: before evaluation, `run_round()` is re-run for every recorded expansion round (same units, same order; DONE work
skipped). Backup of the pre-fix file: state/stop_screen_v21.incident1a.py.
