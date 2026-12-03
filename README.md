# Same Camera, Different Failures — research repository

Task-specific robustness of a shared camera in autonomous-driving vision (CARLA simulation): STOP-sign detection and lane detection under fog, and whether image-only or model-based monitors can warn of failure.

> **Collaborators: start at [`FINAL_RESEARCH_PACKAGE/README.md`](FINAL_RESEARCH_PACKAGE/README.md).** It holds the V4.2 manuscript sources, the Overleaf-ready upload, the point-by-point response, the research and master-results reports, and the verification record.

## Where things are
| Path | Content |
|---|---|
| `FINAL_RESEARCH_PACKAGE/` | **Entry point.** Manuscript V4.2 (`manuscript_v4.2/`, `overleaf/SCDF_V4.2_overleaf.zip`), `RESPONSE_TO_COLLABORATOR.md`, `COMPREHENSIVE_RESEARCH_REPORT.md`, `MASTER_RESULTS_REPORT.md` (every table/figure/statistic → source file), `REPRODUCIBILITY_GUIDE.md`, `verification/` |
| [`docs/OFFICIAL_RESULTS_INDEX.md`](docs/OFFICIAL_RESULTS_INDEX.md) | Every official result directory, classified confirmatory / exploratory / development / failed-gate / historical, with its frozen protocol and code |
| [`docs/VERIFICATION.md`](docs/VERIFICATION.md) | Checksum, history, LFS and secret-scan results for this release |
| [`docs/EXCLUDED_FILES.md`](docs/EXCLUDED_FILES.md) | What is deliberately not in Git (raw renders, arrays, duplicate passes), with sizes, hashes and retrieval instructions |
| `docs/*.md` | Design, protocol and completion reports from the continuation phase |
| `continuation/` | Analysis, acquisition and evaluation code for the continuation phase (frozen protocols are verified by hash inside the code) |
| `results_continuation/` | Official result files (CSV/JSON/MD/PDF/logs, with per-stage `SHA256SUMS` / `frozen/` records) |
| repository root `*.py`, `carla/`, `analysis/`, `common/`, `lane/`, `sign/`, `monitor/`, `results/`, `data/` | Original (pre-continuation) pipeline, scripts and results behind manuscript V1–V4.1 |

## Evidence tiers (read before citing any number)
- **Confirmatory:** frozen protocol, independent scenes, analysis plan hashed before evaluation (M1 v2.1a lane, M1 v2.1 STOP, IMON-1).
- **Exploratory:** run after a failed gate or defined post hoc (M1-Lane after gate VB1 failed; post-hoc variants).
- **Development-route:** single development route/junction; DEV-FROZEN (frozen before evaluation) or DEV-POSTHOC; **not independently validated**.
- **Historical / failed-gate / superseded:** kept for traceability, never used as a result claim.

The index gives the tier of every directory.

## Reproducing
CPU-only verification and analysis steps (seconds to minutes) are in `FINAL_RESEARCH_PACKAGE/REPRODUCIBILITY_GUIDE.md` §3–5. Rendering and GPU inference need the CARLA 0.9.16 server setup described there and the raw renders listed in `docs/EXCLUDED_FILES.md`; they were **not** re-run for this release.

Checksum note: frozen hashes are over the exact bytes of each file. `.gitattributes` marks `results_continuation/`, `continuation/`, `docs/` and `FINAL_RESEARCH_PACKAGE/` as `-text`, so Git performs no CRLF/LF conversion and a checkout on Windows or Linux reproduces the recorded hashes.

## Known open items (from the package, unchanged)
V4.2 PDFs not yet compiled (no LaTeX engine was available); an eleventh collaborator comment is not in any saved file; some CARRIED tables/figures were not re-derived; scripts in `FINAL_RESEARCH_PACKAGE/code/` contain absolute scratch paths from the authoring session (edit before reuse; left unchanged so the package `SHA256SUMS.txt` stays valid).
