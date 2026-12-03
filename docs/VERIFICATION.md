# Release verification (branch `continuation/phase2`, prepared 2026-12-03)

No experiments were run, nothing on the server was modified, no history was rewritten.

| Check | Result |
|---|---|
| Server commits preserved | 10 commits `0cb6c60c`..`d68e1319` fetched from `~/Do_with_collected_data/scdf` and fast-forwarded onto `97cfe8c9`; no large blobs (max 1.1 MB), no LFS pointers, no secrets in their diffs |
| Official file list (server → release) | 1,976 files selected on the server and hashed with SHA-256 |
| Byte-identical to the server | 1,900 files |
| LFS pointers (figure PNGs, Overleaf zip) | 62; the 60 that exist on the server have `oid` = server SHA-256; the 2 package-only files are covered by `FINAL_RESEARCH_PACKAGE/SHA256SUMS.txt` |
| Differences | 11 files, all line-ending only (identical after stripping CR): 8 `tier_a/` and 3 `stop_reeval/inputs_check/` files that were already committed earlier in this branch; unchanged here |
| Deliberately not staged | 3 `lane_eval/l1_smoke_r2` smoke files (see `EXCLUDED_FILES.md`) |
| `FINAL_RESEARCH_PACKAGE/SHA256SUMS.txt` | 111 files, 0 failures |
| `continuation/README.md` mismatch | The earlier difference was only the stale local copy; after the fast-forward the committed file equals the server file (same SHA-256 after CR normalisation) |
| CRLF checkout artefact | Windows `autocrlf=true` had rewritten 103 tracked files as CRLF, so their working-tree hashes differed from the server. `.gitattributes` now sets `-text` on the evidence directories; blobs are stored and checked out byte-exact |
| Server storage 61 GB / `.git` 4.8 GB vs local | 53.7 GB is render PNGs; 4.7 GB of the server `.git` is LFS cache. Git objects are 79 MB (server) vs 78 MB (local) |
| Git LFS | `git lfs fsck --pointers` OK |
| Secret scan (all staged blobs and the 10 server commits) | no tokens, private keys or credential assignments |
| Privacy (repository is public) | Server SSH address/username and local scratch paths redacted in non-frozen files (`REPRODUCIBILITY_GUIDE.md` -> `<user>@<server>`; 5 package scripts -> `<SCRATCH_DIR>`; host name in `docs/phase2b_completion_report.md`); package `SHA256SUMS.txt` updated (111 files, 0 failures). 3 frozen files carrying the address or prompt are withheld, not edited (`EXCLUDED_FILES.md` §6). Kept: internal hostname in `m1_lane/STATUS.json` and the `m1_lane_posthoc` report. Git history searched: no hits for the address, `user1@` or the local username |
| Official-result tiers | IMON-1: only M-H2 confirmatory (matches `PROTOCOL.md`); index updated |
| Remote | `origin/main` = `6cb2dc95` (unchanged); branch `continuation/phase2` does not exist on the remote |

Large files included because they are inputs to official analyses: see `EXCLUDED_FILES.md` §3 for the list and for the excluded duplicates, with hashes.
