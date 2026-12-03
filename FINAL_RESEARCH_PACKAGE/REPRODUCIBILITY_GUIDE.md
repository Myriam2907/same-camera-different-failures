# Reproducibility guide

2026-11-26 (UTC). What to run, with which configuration, to regenerate each part of the study, and how to check hashes. **Rendering and inference stages are described but were not re-run for this package.** Paths relative to `~/Do_with_collected_data/scdf` on the server (`<user>@<server>`, branch `continuation/phase2`, nothing committed for the continuation) unless prefixed `FINAL_RESEARCH_PACKAGE/`. Long server jobs use tmux (session names below); the commands in §3 and §5 are CPU-only and take seconds to minutes.

## 1. Environments (server, `~/miniconda3/envs/`)
| Env | Used for |
|---|---|
| `scdf-carla` | CARLA 0.9.16 client, lane analysis (`analyze_lane_v21a.py`), rendering orchestrators |
| `scdf-det` | detector/monitoring stages, IMON-1 (`run_all.sh`) |
| `scdf-ufld` | audit scripts (`collaborator_review/code`, run with `python -I`) |
| `scdf-clrnet`, `scdf-laneatt` | CLRNet / LaneATT inference (CPU NMS port) |
| `scdf-iqa` | NIQE / BRISQUE (pyiqa) |
| `scdf` | paper figures (`paper_preparation/code/make_figures.py`) |
Local (Windows): Python 3.14 with numpy and pandas for `code/verify_final.py` and `code/gen_imon_supp.py`; PyMuPDF for page renders. A LaTeX engine was **not** available locally (see §6).

## 2. Frozen protocols and configurations (hashes are SHA-256 prefixes)
| Object | File | sha |
|---|---|---|
| Lane protocol | `m1v2_r2/protocols/M1V2_1_LANE_PROTOCOL.json` | `491ba214` |
| STOP protocol | `m1v2_r2/protocols/…STOP….json` | `db17531c` |
| Lane re-acquisition amendment | `m1v2_1a_lane/protocol/M1V2_1A_LANE_AMENDMENT.json` | `91a33c23` |
| STOP acquisition amendment | `m1v2_1_stop_acq/protocol/M1V2_1A_STOP_ACQ_AMENDMENT.json` | `3920b4e7` |
| Lane analysis plan | `m1v2_1a_lane_eval/frozen/analysis_plan.json` | `070370a9` |
| STOP analysis plan | `m1v2_1_stop_acq/frozen/analysis_plan.json` | `54daab10` |
| STOP encounter list | `m1v2_1_stop_screen/frozen/encounter_list.json` | `68926b01` |
| Lane results | `m1v2_1a_lane_eval/analysis/lane_results.json` | `ad1a82f4` |
| STOP results | `m1v2_1_stop_acq/analysis/stop_results.json` | `83b328c1` |
| Lane analysis code | `continuation/m1v2_1a_eval/analyze_lane_v21a.py` | `fd0911d8` |
| STOP analysis code | `continuation/m1v2_1_stop_acq/analyze_stop_v21a.py` | `a314e75e` |
| M0 monitoring code/protocol | `continuation/monitoring/m0.py` (frozen 2026-11-17 22:15:10 UTC) | `dcdc9d56` |
| IMON-1 protocol | `independent_monitoring/protocol/PROTOCOL.md` (frozen 2026-11-26 16:43:33 UTC) | `1e471710` |
| IMON-1 code | `independent_monitoring/code/imon.py` (amendment A1) | `5836ab63` → `7a1edcd4…` |
Full lists: `collaborator_review/FROZEN_INPUTS_SHA256.txt` (55 files), `independent_monitoring/SHA256SUMS.txt` and `protocol/png_sha256.json` (10,290 PNG), `collaborator_review/SHA256SUMS.txt`, `v21_preservation_manifest.json` (13,126 files re-hashed 0 mismatches on 2026-11-21), local `manuscript_v4.2/SHA256SUMS.txt`, `SHA256SUMS.txt` of this package.
Key parameters: fog 0/15/30/45/60/75/90; session B fogs 0 and 60; lane 50 poses at 1 m; STOP 30 poses between 8 and 60 m; τ = 0.30 m; in-band |heading| ≤ 10°; gates L-G3 pixel p95 ≤ 10⁻³, label flips ≤ 1 % eligible / ≤ 5 % failure cells; SG2 ≤ 1 flip per cell; support ≥ 12 routes in ≥ 4 towns, ≥ 10 encounters in ≥ 2 towns; S-INIT tolerance 0.10 s; Holm families as in `RESPONSE_TO_COLLABORATOR.md` item 7.

## 3. Verification (CPU, seconds; run anywhere)
```
cd FINAL_RESEARCH_PACKAGE
python code/verify_final.py evidence_copies manuscript_v4.2 verification/VERIFICATION_RESULTS.csv    # 39 checks, expect "0 not OK"
python code/static_check.py manuscript_v4.2                                                          # labels, xrefs, citations, environments, figures
python code/gen_imon_supp.py                                                                        # regenerates the S20–S23 table source from the IMON-1 CSVs
```
(`gen_imon_supp.py` and `patch_scripts/` contain absolute scratch paths from this session; edit the paths at the top of each before reuse.)
Server copy of the audit scripts: `~/miniconda3/envs/scdf-ufld/bin/python -I results_continuation/collaborator_review/code/a1_stop_fp_definitions.py` (and `a2_alert_budget_reach.py`, `a3_counts_feasibility.py`; ~10 s in total; they import `continuation/monitoring/m0.py` read-only and overwrite only `collaborator_review/data` and `logs`).

## 4. Regeneration by stage

### 4.1 Confirmatory analyses (CPU, needs the inference CSVs; does not render)
```
cd /tmp && ~/miniconda3/envs/scdf-carla/bin/python ~/Do_with_collected_data/scdf/continuation/m1v2_1a_eval/analyze_lane_v21a.py     # -> m1v2_1a_lane_eval/analysis/lane_results.json
cd /tmp && ~/miniconda3/envs/scdf-det/bin/python -I ~/Do_with_collected_data/scdf/continuation/m1v2_1_stop_acq/analyze_stop_v21a.py     # -> m1v2_1_stop_acq/analysis/stop_results.json (as in run_stop_eval.sh)
```
Both check their own code hash against the frozen plan (`code_sha_ok`).

### 4.2 Independent-scene monitoring IMON-1 (CPU, 170 s)
```
tmux new -s imon-repro
bash results_continuation/independent_monitoring/code/run_all.sh      # stages skip existing outputs and refuse to overwrite; set a new output dir to repeat from scratch
```
Stages: `freeze` → `scores --pilot` ×2 → `align --pilot` → `scores` ×2 (byte-identical) → `align` → `freeze_scores` → `analyze --smoke` (permuted labels) → `analyze` → `figures`. Env `scdf-det`, run with `-I`.

### 4.3 Rendering and inference stages (GPU; **not part of this package**; need separate approval)
| Stage | tmux session / command | Notes |
|---|---|---|
| Lane re-acquisition (v2.1a) | `scdf-m1v2-1a-lane`; `bash continuation/m1v2_1a/run_lane_v21a.sh` (resumable) | S-INIT gate, `load_world` in sync mode before every batch, ports 2570/2580/2590, 252 batches ≈ 5 h |
| Lane inference + analysis | `scdf-m1v2-1a-lane-eval`; `bash continuation/m1v2_1a_eval/run_lane_eval.sh` | two byte-identical passes (L-G4) |
| STOP acquisition | `scdf-m1v2-stop-acq`; `bash continuation/m1v2_1_stop_acq/run_stop_acq.sh` | 144 batches; D-5 checker `continuation/m1v2_1_stop_acq_d5` |
| STOP detectors + analysis | `scdf-m1v2-stop-eval`; `run_stop_eval.sh` (waits for acquisition COMPLETED) | YOLO/RF-DETR/HSV ×2 passes; template via `template_baseline_v21a.py` |
| Development route original study | `run_final_fog_sweep.sh`, `ufld_final_trials.py`, `final_*_trials.py` in the original repo | Tier A reproduction in `results_continuation/tier_a_server/` |
Frames: 12,600 lane PNG (11 GB), 4,320 + 960 STOP PNG. Note that most PNGs in the original repository are Git-LFS pointers; independent-scene renders are real files on the server.

### 4.4 Figures
P1–P4: `results_continuation/paper_preparation/code/make_figures.py` (env `scdf`). V4.1 re-plots (Fig. 3, S2, S8): `manuscript_v4.2/figures/src/make_figs_v41.py` (inputs hashed in `V4.1_REVISION_REPORT.md`). IMON-1 figures: `independent_monitoring/figures/` (generated by `imon.py figures`; copied unchanged).

## 5. Manuscript build
Overleaf: upload `FINAL_RESEARCH_PACKAGE/overleaf/SCDF_V4.2_overleaf.zip` (contains `main.tex`, `supp.tex`, `xrefs.tex`, `refs.bib`, `cvpr.sty`, `ieeenat_fullname.bst`, `figures/`). Compiler pdfLaTeX (the kit's target). Compile `supp.tex` and `main.tex` each **twice** plus BibTeX for `main`; then check the log for `Package xrefs Warning: MISMATCH` (must be none) and for "??" in the PDFs. Local tectonic (XeTeX) also works: `tectonic -X compile main.tex` and `supp.tex`. Expected size (V4.1 was 14 + 10 pages; V4.2 adds §4.7, §7.3, Table 7 and supplement §S8, so expect roughly 15–16 and 12–13 pages; **not measured**).

## 6. What could not be reproduced here, and why
1. **PDF compilation and visual inspection:** no LaTeX engine on this machine; the download of a portable engine was refused by the session's permission layer and not worked around. See `FINAL_VERIFICATION_REPORT.md` §4.
2. Rendering/inference stages (by instruction).
3. Per-route lane values behind H-L1/H-L2 (not stored in `lane_results.json`; the route CSVs are on the server and were not re-read).
4. Pooled AUROC and within-fog CIs of IMON-1 require the score tables on the server (`independent_monitoring/scores/`, byte-identical across two passes).
