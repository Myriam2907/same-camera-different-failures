D-1 2026-11-19T17:36:14Z: analyze_r2_stop.py changed after plan freeze (before any analysis): SG4b for Town05/07 units now walks forward from the nearest route pose to the trigger lane (online check compared the first kept pose >= 8 m from the sign). sha256 98e4f43cd94bfdcfc5dbedc323f96b6447f8ee4165873c4414b2997537f3f1f8

## D-2 (2026-11-19T22:35:54Z) analyze_r2_stop.py attribute bug
analyze_stop crashed (rc=1): `sg.align` resolved to pandas DataFrame.align (method) instead of the "align" column. Fixed to `sg["align"]`; gate definition and threshold (SG4d >= 0.5) unchanged; no re-render; analysis re-run.

## D-3 (2026-11-19T22:40:01Z) SG4b offline lane check started from the wrong end of the route
D-1 assumed route row 0 is the pose nearest the sign; the route CSVs run far -> near, so row 0 is 49-61 m away and the 30 m walk (first-branch only) often never reached the trigger lane, failing SG4b for encounters whose trigger matches the inventory within 5 mm. Fixed to the frozen SG4b text: start at the route pose nearest the sign, walk forward (<= 30 m) until the junction entry or a branch, and require the trigger waypoint road/lane among the visited pre-junction road/lanes. Found after the first analysis output (outcome-aware); applied to every encounter identically; no threshold changed; no re-render. Pre-fix result kept in logs/analysis.log.

## D-4 (2026-11-19T22:42:16Z) STOP protocol draft: fog-60 re-screen of r2 large-map encounters
The draft STOP protocol counted 9 large-map encounters that r2 screened at fog 0 only (diag plan, for render cost), while the protocol screen requires SG1 at fog 0 AND 60. Added before freezing: these 9 must pass SG1 at fog 60 in fresh sessions before the encounter list is frozen (failure -> removal, or PRIMARY->ROI_ONLY if only SG1g fails; seeded expansion continues); the re-screen frames are added to the budget; a stopping rule states the pass-rate assumption. No gate threshold changed.
