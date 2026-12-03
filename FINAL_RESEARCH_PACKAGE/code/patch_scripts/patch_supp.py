import sys
W = r"<SCRATCH_DIR>/work"
sys.path.insert(0, W)
from patchlib import Patcher
P = Patcher(r"C:/UTA/Courses/Fall2026/Computer vision/project/FINAL_RESEARCH_PACKAGE/manuscript_v4.2/supp.tex")

P.sub(r"% Supplementary material for ``Same Camera, Different Failures'' (manuscript V4.1; official CVPR 2027 author kit).".replace("``", '"').replace("''", '"'),
      '% Supplementary material for "Same Camera, Different Failures" (manuscript V4.2; official CVPR 2027 author kit).', "hdr")
P.sub(r"\conf: pre-registered hypotheses on independent scenes (frozen protocol and analysis plan, Holm-corrected).",
      r"\conf: pre-specified hypotheses on independent scenes (frozen and hashed before the outputs were read; not registered externally; frozen protocol and analysis plan, Holm-corrected).", "s1")

# Table S1 L-G7 row
P.sub(r"L-G7 monitor leakage & monitor normalisation from calibration data only & not applicable: no monitor analysis was run\\",
      r"L-G7 monitor leakage & monitor normalisation from calibration data only & not applicable to acquisition; the separate monitor analysis IMON-1 (\cref{sec:imonsupp}) has its own leakage, leave-one-town-out and determinism gates (pass)\\", "lg7")

# Table S2 caption and column
P.sub(r"""Protocol amendments and deviations, in time order. ``Blind'': made before the outputs it could affect
existed.}""", r"""Protocol amendments and deviations, in time order. ``Unread'': made before any output it could affect was read.
For A-D, the CLRNet and LaneATT pass-1 lane outputs already existed (written 17:25) but no inference output had been
opened when the plan was frozen (2026-11-21 17:32:41 UTC); it is therefore unread, not blind.}""", "s2cap")
P.sub(r"ID & Stage & Change & Blind & Impact\\", r"ID & Stage & Change & Unread & Impact\\", "s2hdr")

P.sub(r"""Only D-3 was made after an output it could affect
existed (a screening output, before any detector run).""", r"""Only D-3 was made after an output it could affect
was read (a screening output, before any detector run); the lane rule A-D was fixed after two of three lane models'
inference outputs had been written but before any was opened.""", "s2txt")

# C25 count chain after Ground truth paragraph
P.sub(r"""\paragraph{Ground truth.} Lane ground-truth cells were recomputed""", r"""\paragraph{Render and evaluation counts.} Lane: 28 routes $\times$ 50 poses $\times$ (7 fogs in session A + fogs 0 and 60 in
session B) $=28\times450=12{,}600$ PNG renders: 21 confirmatory retained routes (9{,}450 $=$ 7{,}350 session A + 2{,}100 session B),
1 confirmatory route excluded by L-G3 (450), 4 descriptive routes (1{,}800) and 2 calibration routes (900). Evaluated: 1{,}844
eligible in-band cells at 21--30\,m per model and fog (12{,}908 per model over 7 fogs). STOP: the render folders hold 5{,}568 files,
of which 4{,}320 are RGB renders ($16$ encounters $\times$ 30 poses $\times$ 9 batches: 7 fogs in session A $=3{,}360$, fogs 0 and 60 in
session B $=960$), 960 are fog-0 segmentation frames (not scored by any detector) and 288 are bookkeeping files (144 \texttt{frames\_rendered.csv}
and 144 \texttt{DONE} markers). Detector evaluation uses the 14 retained encounters $\times$ 30 poses $\times$ 7 fogs $=2{,}940$ session-A
frames per detector (25--40\,m band: 118 frames per fog); the 2 SG2-excluded encounters contribute 420 session-A frames that are not
evaluated, and the 960 session-B frames serve the SG2 gate only. The development route has 35 recordings $\times$ 181 poses;
its STOP evaluation uses 4{,}158 eligible frames and the joint monitoring frame set has 3{,}045 frames.

\paragraph{Ground truth.} Lane ground-truth cells were recomputed""", "counts")

# S3 matched FP paragraph (C18)
P.sub(r"""counting only non-signage spurious boxes moves the crossover to 0.02--0.05.""",
      r"""counting only non-signage spurious boxes moves the crossover to 0.02--0.05 (mean difference $-0.042$ and $-0.038$ at budgets 0.01 and 0.02, then
$+0.069$, $+0.071$, $+0.066$, $+0.064$ and $+0.055$ at 0.05, 0.1, 0.2, 0.3 and 0.5; fixed-threshold bootstrap intervals exclude zero from
0.05 up, e.g.\ [0.0004, 0.142] at 0.05 and [0.020, 0.129] at 0.1; unadjusted, in-sample thresholds; recalibrated intervals were not computed
for this definition; the crossovers are brackets of the budget grid, not fitted values).""", "c18")

# S5 monextra
P.sub(r"""This section supports main-paper Section~\mainref{sec:monitor}. All results are \dev{}; no monitor was run on the
independent scenes.""", r"""This section supports main-paper Section~\mainref{sec:monitor}. All results here are \dev{}; the independent-scene
monitor analysis (IMON-1) is in \cref{sec:imonsupp}.""", "s5a")

P.sub(r"""\paragraph{Detector re-runs.}""", r"""\paragraph{Alert budgets, orientation and calibration.} Scores are z-normalised with the mean and SD (floor $10^{-12}$) of the
calibration frames, which is monotone and does not change rankings. The alert threshold is \texttt{np.quantile(z\_cal, 0.95,
method="higher")} and a frame alerts if its score is strictly larger. For continuous scores about 4.6\% of calibration frames exceed the
threshold and 0.5--1.3\% equal it; for discrete scores the tie mass is large (lane reach has 17 distinct values, 0.7\% above and 4.6\%
equal; the STOP candidate count is 55.6\% equal for RF-DETR; STOP track loss for RF-DETR is 100\% equal, so its threshold is the
maximum and it can never alert). The realised clear-weather alert rate over all monitors and targets lies between 0.0\% and 10.3\%.
Directions (all fixed in code before the first output, 2026-11-17 22:15:10 UTC; the design note of 22:08 states ``higher $=$
riskier''): contrast, gradient, saturation, high-frequency ratio and spectral slope are negated (low value $=$ risk), the dark
channel is not, NIQE and BRISQUE are the raw pyiqa scores (higher $=$ worse quality, so BRISQUE's 0.31/0.45 is a genuine
below-chance result), the STOP candidate count is not inverted (AUROC 0.002 for misses, 0.99--1.00 for spurious boxes), and the
distance oracle is $+$distance for lane and STOP misses and $-$distance for STOP spurious boxes. Known test-dependent elements:
STOP z-scores and thresholds are conditioned on the true-distance band; calibration is same-scene; the best independent monitor per
stratum is the post-hoc maximum of 13 scores; lane normalisation uses the ground-truth-eligible frames at the evaluated row; the
hand-set image region of the spurious-signage score was validated visually on the development route; and the rationale for the
negative spurious-box oracle sign cannot be established from the files.

\paragraph{Monitoring conditional on an output (development route).} Missing-output baseline: for lane failures at 25, 23, 21 and
19\,m the rule ``no valid anchor at or above the target row'' has confusion TP/FP/FN/TN of 191/0/0/1{,}734, 43/0/0/2{,}022,
43/0/0/2{,}162 and 2/0/0/2{,}343, so lane reach, the missing-output indicator and the failure label coincide, and output-present lane
frames (1{,}734 at 25\,m) contain no wrong output. For STOP, the no-accepted-box rule covers 855 of 859 YOLO misses (the 4 others lie at
40--55\,m) and 1{,}102 of 1{,}102 RF-DETR misses, with pooled AUROC 0.998 and 1.000 (maximum confidence 1.000 and 1.000). Among frames with
an accepted box (YOLO 2{,}190, of which 211 spurious; RF-DETR 1{,}943, of which 266), frame-level maximum confidence has AUROC 0.136 and
0.220 for a spurious frame; box-level (accepted boxes at \fpb{}: YOLO 2{,}676 boxes with 341 spurious, RF-DETR 2{,}428 with 347)
it ranks correct above spurious boxes with AUROC 0.902 and 0.899.

\paragraph{Detector re-runs.}""", "s5b")

P.sub(r"""model-dep. & UFLD existence probability, lane MSP, lane energy, lane Mahalanobis; lane reach (from the reported output) & coupled / novelty\\""",
      r"""model-dep. & UFLD existence probability, lane MSP, lane energy, lane Mahalanobis; lane reach ($\equiv$ missing-output indicator, from the reported output) & coupled / novelty\\""", "t13")

# claim map rows
P.sub(r"""Failure types, matched false positives (Figs.~\mainref{fig:p2} and~\mainref{fig:p4}, Table~\mainref{tab:fptransfer}) & \expl & \path{section8_followup/SECTION8_FOLLOWUP_REPORT.md}; \path{section8_followup/lane/}; \path{section8_followup/stop/stop_fp_matched_results.json}\\""",
      r"""Failure types, matched spurious boxes (Figs.~\mainref{fig:p2} and~\mainref{fig:p4}, Table~\mainref{tab:fptransfer}) & \expl & \path{section8_followup/SECTION8_FOLLOWUP_REPORT.md}; \path{section8_followup/lane/}; \path{section8_followup/stop/stop_fp_matched_results.json}\\
Independent-scene monitoring (Section~\mainref{sec:indepmon}, Table~\mainref{tab:imon}) & \conf{} (M-H2), \expl & \path{independent_monitoring/SUMMARY.md}; \path{independent_monitoring/analysis/*.csv}; \path{independent_monitoring/protocol/PROTOCOL.md}\\
Definitions, alert budgets, lane reach, counts (Sections~\mainref{sec:stopmethods}, \mainref{sec:monmethods}) & audit & \path{collaborator_review/COLLABORATOR_REVIEW_AUDIT.md}; \path{collaborator_review/data/}; \path{collaborator_review/VERIFICATION_MATRIX.csv}\\""", "claimmap")

# Reproducibility
P.sub(r"""STOP analysis plan \texttt{54daab10}, encounter list \texttt{68926b01}, lane results \texttt{ad1a82f4}, STOP results
\texttt{83b328c1}.""", r"""STOP analysis plan \texttt{54daab10}, encounter list \texttt{68926b01}, lane results \texttt{ad1a82f4}, STOP results
\texttt{83b328c1}, IMON-1 protocol \texttt{1e471710} (code \texttt{5836ab63}, amended to \texttt{7a1edcd4}).""", "repro1")
P.sub(r"""\noindent\textbf{Exploratory analyses.} \path{results_continuation/section8_followup/code/}.""",
      r"""\noindent\textbf{Exploratory analyses.} \path{results_continuation/section8_followup/code/}; audit scripts
\path{results_continuation/collaborator_review/code/} (CPU, about 10\,s); independent-scene monitoring
\path{bash results_continuation/independent_monitoring/code/run_all.sh} (CPU, 170\,s, refuses to overwrite).""", "repro2")
P.sub(r"""\texttt{pdfLaTeX}""", r"""\texttt{pdfLaTeX}""", "x") if False else None

# New section S8 appended before the end hook
tables = open(W + "/imon_tables.tex", encoding="utf8").read()
new = r"""
% ---------------------------------------------------------------------
\section{Independent-scene monitoring (IMON-1)}
\label{sec:imonsupp}
\FloatBarrier
This section supports main-paper Section~\mainref{sec:indepmon}; the protocol is described in
Section~\mainref{sec:imonmethods}. It is placed last so that the numbering of the earlier supplementary items is unchanged.
Evidence classes: M-H2 \conf; everything else \expl.

\paragraph{Procedure and checks.} Freeze (protocol, code, all inputs, 10{,}290 PNG hashes; 1.8\,s) $\rightarrow$ pilot on two lane routes
and two STOP encounters (1{,}120 frames; technical checks only, no performance metric computed): finite values, $1280\times720$ images,
every label key present, profiles normalised, no leakage columns, two byte-identical passes $\rightarrow$ full scores (10{,}290 frames,
hashes re-verified, 18.5\,s, second pass byte-identical) $\rightarrow$ smoke analysis with labels permuted within unit $\rightarrow$ real
analysis once. Amendment A1 (technical): the smoke test exposed a column collision (\texttt{town}) in the STOP label merge, fixed before any
real outcome existed; no definition changed. Deferred (need re-inference): UFLD existence probability, CLRNet/LaneATT confidence,
STOP energy and Mahalanobis. The unit of analysis is the route or encounter; poses, fogs, cells and boxes are not independent.

\paragraph{Target counts (in-band cells, session A).} Missing: UFLD-v2 7{,}501 (fog 0: 496; fog 30: 1{,}331; fog 90: 1{,}240), CLRNet 382
(96; 111; 0), LaneATT 5{,}799 (852; 761; 1{,}019). Wrong given an output: UFLD-v2 86 of 5{,}407 (64 at fog 0), CLRNet 1{,}265 of 12{,}526, LaneATT
535 of 7{,}109. STOP misses at \fpb{}: YOLO 658 (626 with no accepted box, 32 with a box), RF-DETR 1{,}034 (1{,}032, 2); at the original
thresholds YOLO 679 (648, 31) and RF-DETR 369 (292, 77).

""" + tables + r"""

\begin{figure}[!htb]
\centering
\includegraphics[width=\columnwidth]{fig2_box_level_per_encounter.pdf}
\caption{(\conf/\expl) Per-encounter AUROC of box confidence for correct vs.\ spurious accepted boxes (dots: encounters; bars:
means; grey line: 0.5). Every eligible encounter lies above 0.5 at both operating points.}
\label{fig:imonbox}
\end{figure}

\begin{figure*}[!htb]
\centering
\includegraphics[width=0.95\textwidth]{fig3_false_alert_by_fog.pdf}
\caption{(\expl) False-alert rate among non-failure cells or frames by fog level at nominal $\alpha=0.05$ (dashed: 0.05). Contrast
and spectral alarms follow fog; the dark channel is non-monotonic, with a dip at Fog45 (where the rendered image is darker; cause not tested).}
\label{fig:imonfog}
\end{figure*}

\begin{figure}[!htb]
\centering
\includegraphics[width=\columnwidth]{fig4_clear_alert_rate.pdf}
\caption{(\expl) Realised clear-weather alert rate at nominal $\alpha=0.05$ (dashed; grey band: pre-set criterion 0.02--0.10),
leave-one-town-out calibration, lane and STOP frames. Bars left to right: RMS contrast (blue), dark channel (orange), pooled spectral
distance (green). Rates at $\alpha=0.10$ are in the analysis CSVs.}
\label{fig:imonclear}
\end{figure}

\paragraph{Limitations.} 14 encounters and 21 routes, single-unit towns, one simulator, camera and render pipeline; per-unit
analyses lose units without both classes (CLRNet missing: 6 of 21 routes eligible; UFLD-v2 wrong: 3); the oracle comparison uses the
better orientation and so favours the oracle; calibration frames are fog 0 of other towns only (no success-only or
development-route transfer calibration was run); 32 of 658 YOLO misses and 77 of 369 RF-DETR (original) misses have a box, so box-present
misses cannot be analysed separately.

"""
P.sub(r"""\AtEndDocument{\xrcheckall{S}}""", new + r"""\AtEndDocument{\xrcheckall{S}}""", "s8")
P.save()
print("SUPP ok", len(P.log))
