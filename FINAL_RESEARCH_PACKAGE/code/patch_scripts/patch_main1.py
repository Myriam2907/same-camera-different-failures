import sys
sys.path.insert(0, r"<SCRATCH_DIR>/work")
from patchlib import Patcher
P = Patcher(r"C:/UTA/Courses/Fall2026/Computer vision/project/FINAL_RESEARCH_PACKAGE/manuscript_v4.2/main.tex")

# header
P.sub("% Same Camera, Different Failures -- manuscript V4.1 (audit fixes on manuscript_v4, which is preserved unchanged).",
"% Same Camera, Different Failures -- manuscript V4.2 (collaborator-audit corrections C1-C20 and the independent-scene monitoring\n% results IMON-1 applied to V4.1, which is preserved unchanged).", "hdr")
P.sub("section8_validation/SECTION8_INDEPENDENT_SCENE_REPORT.md, section8_followup/SECTION8_FOLLOWUP_REPORT.md,",
"section8_validation/SECTION8_INDEPENDENT_SCENE_REPORT.md, section8_followup/SECTION8_FOLLOWUP_REPORT.md,\n% collaborator_review/COLLABORATOR_REVIEW_AUDIT.md, independent_monitoring/SUMMARY.md,", "hdr2")
P.sub("See V4_REVISION_REPORT.md.", "See FINAL_RESEARCH_PACKAGE/FINAL_CHANGE_LOG.md.", "hdr3")

# ---------------- abstract
P.between(r"\begin{abstract}", r"\end{abstract}", r"""\begin{abstract}
When several perception tasks read the same camera, can an image-level monitor tell which outputs to distrust,
or are model-dependent and task-specific signals needed? We study lane detection and STOP-sign detection on one
RGB stream in CARLA under a pose-matched seven-level fog sweep, keeping output availability separate from
correctness and reporting every detector at a documented operating point. On a development route (35
recordings), the failure point belongs to the detector, its operating point and the evaluated range rather than to
the camera: at their original thresholds, classical STOP detectors fail at Fog15--30 while two deep detectors do
not, and UFLD-v2's far-lane loss is a withdrawal of output that CLRNet and LaneATT do not show there. On the same
route, image-only monitors detect fog rather than task failure, and for missed detections detector confidence and
energy add nothing beyond the accept/reject decision they re-read. We then test the task-level findings on
independent CARLA scenes under frozen protocols with stability gates and Holm correction. On eligible in-band far
cells of 21 routes in six towns, UFLD-v2's lane correctness drops under fog (route-level mean $+0.35$, Holm
$p=0.003$) and drops more than CLRNet's and LaneATT's (Holm $p\le6.4\times10^{-4}$); an exploratory split
attributes the loss to missing output rather than wrong geometry. On 14 STOP encounters in five towns, YOLO26s
misses fewer 25--40\,m signs than RF-DETR-L at the primary pre-specified thresholds (Holm $p=0.047$) but not at
the secondary ones; the primary thresholds give YOLO 3.4 times RF-DETR's spurious-box rate on the new scenes, and
an exploratory comparison at empirically matched rates is budget-dependent and not significant. Finally, a
CPU-only, frozen re-examination of the cheapest monitor families on the same independent scenes agrees with the
development route: image-only scores do not beat a distance oracle within a fog level and their alarms follow fog,
and for STOP misses confidence equals the no-box baseline (RF-DETR) or exceeds it by 0.03 AUROC (YOLO). Box-level
confidence, however, does separate correct from spurious accepted boxes (confirmatory, AUROC 0.84--0.85). Monitors
that need re-inference (UFLD existence probability, energy, Mahalanobis, CLRNet/LaneATT confidence) were not
re-evaluated and remain development-route findings.
""", "abstract")

# ---------------- contributions & evidence classes
P.between(r"(ii)~On a development route", r"(iv)~Corrections", r"""(ii)~On a development route, a comparison of label-free (not trained on failure labels) image-only,
model-dependent and task-specific monitors as per-task failure predictors, stratified by fog and distance, with oracle
baselines and a fixed false-alert budget; we identify \emph{decision coupling} as the reason confidence-type monitors
look strong for missed outputs.
(iii)~A confirmatory test of the task-level findings on independent CARLA scenes (21 lane routes in six towns, 14
STOP encounters in five towns) under frozen protocols, with pre-specified stability gates, documented amendments
and family-wise error control, followed by a CPU-only frozen re-examination of image-only and confidence monitors on
the same scenes.
""", "contrib")
P.sub(r"\conf{}: a pre-registered hypothesis tested on independent scenes with a frozen protocol and analysis plan, Holm-corrected.",
r"\conf{}: a pre-specified hypothesis tested on independent scenes with a frozen protocol and analysis plan, Holm-corrected. ``Pre-specified'' means frozen and hashed in a private repository before the outputs were read, not registered with an external registry.", "evcl")

# ---------------- related work
P.sub(r"We evaluate untrained generic measures (NIQE~\cite{mittal2013niqe},", r"We evaluate pretrained generic no-reference measures and label-free image statistics (NIQE~\cite{mittal2013niqe},", "rw1")
P.sub(r"To our knowledge no prior work compares untrained image-level, model-dependent and", r"To our knowledge no prior work compares label-free image-level, model-dependent and", "rw2")
P.sub(r"""development route, plus an independent-scene test of the \emph{task-level} findings. The monitor comparison itself
was not repeated on independent scenes.""", r"""development route, plus an independent-scene test of the \emph{task-level} findings. Only the monitor families that need no
re-inference were re-examined on independent scenes (\cref{sec:indepmon}).""", "rw3")

# ---------------- design
P.sub(r"""The development route was used to build the benchmark, select
models and operating points, and evaluate monitors; its findings then motivated pre-registered hypotheses that were
tested on independent scenes.""", r"""The development route was used to build the benchmark, select
models and operating points, and evaluate monitors; its findings then motivated pre-specified hypotheses that were
tested on independent scenes.""", "des1")
P.sub(r"""Independent lane & 21 confirmatory routes in Town03/04/05/06/07/10HD (route) & 12{,}600; 50 poses per route; 7 fogs
+ session-B repeat at fogs 0/60 & UFLD-v2, CLRNet, LaneATT & H-L1, H-L2 (\conf); failure types (\expl)\\""",
r"""Independent lane & 21 confirmatory routes in Town03/04/05/06/07/10HD (route) & 12{,}600 (28 routes $\times$ 450; 7{,}350 session-A frames in the 21 retained routes); 50 poses per route; 7 fogs
+ session-B repeat at fogs 0/60 & UFLD-v2, CLRNet, LaneATT & H-L1, H-L2 (\conf); failure types, monitors (\expl)\\""", "des2")
P.sub(r"""Independent STOP & 14 encounters in Town05/07/12/13/15 (encounter) & 5{,}568; 30 poses per encounter over 8--60\,m;
same session design & YOLO26s, RF-DETR-L (HSV, template descriptive) & H-S1--H-S3 (\conf); matched false positives
(\expl)\\""", r"""Independent STOP & 14 encounters in Town05/07/12/13/15 (encounter) & 4{,}320 RGB (3{,}360 session A + 960 session B; 16 encounters, 14 retained $=$ 2{,}940 evaluated frames per detector); 30 poses per encounter over 8--60\,m;
same session design & YOLO26s, RF-DETR-L (HSV, template descriptive) & H-S1--H-S3 and box-level confidence M-H2 (\conf); matched spurious boxes, other monitors (\expl)\\""", "des3")
P.sub(r"""RQ1 is answered on the development route (\dev) and RQ3 re-tests its
task-level claims under frozen protocols (\conf); RQ2 is answered on the development route only.""",
r"""RQ1 is answered on the development route (\dev) and RQ3 re-tests its
task-level claims under frozen protocols (\conf); RQ2 is answered on the development route and, for the monitor
families that need no re-inference, re-examined on the independent scenes (\cref{sec:indepmon}).""", "des4")

# ---------------- STOP methods (C7, C8, C9)
P.between(r"\paragraph{Operating points.}", r"\paragraph{Retained range (\dev).}", r"""\paragraph{Operating points.} A deep detector's behaviour is defined only together with its confidence threshold.
The original thresholds (YOLO 0.041, RF-DETR 0.043) were chosen on a clear pilot recording on which every threshold
up to these values gives frame-level F1$\,=1$; because frame-level precision ignores extra boxes, this criterion
does not constrain false positives, and the large false-positive gap at these thresholds is partly an
operating-point choice. We therefore add a common budget of \emph{nominally} 0.05 false-positive boxes per frame,
calibrated on the same clear pilot (\emph{\fpb}: YOLO 0.034, RF-DETR 0.292; 119 frames, 5 boxes). The calibration
counted \emph{one-to-one} false positives, i.e.\ accepted boxes minus one if any box hits the ego sign, so duplicate
boxes and boxes with IoU 0.1--0.5 count as false positives. The pilot uses the poses of one development variant, so
the budget is calibrated in-sample: it realises 0.083 one-to-one false positives per frame on all development
recordings and, measured as spurious boxes (below), 0.43 (YOLO) and 0.13 (RF-DETR) per frame on the independent
scenes (\cref{tab:fptransfer}). All four thresholds were then frozen. On the independent scenes, \fpb{} is the primary
and the original thresholds the secondary operating point; this was fixed in the analysis plan before any detector
ran on those renders.

\paragraph{Failure labels and spurious boxes.} A \emph{miss} is a frame with no correct box on the ego sign. A
\emph{spurious box} (SPUR) is an accepted box with IoU$\,<0.1$ to the ego sign's box; a \emph{spurious frame}
contains at least one. We call this quantity ``spurious'', never ``false positive'', because it is an
ego-relevance metric, not a conventional detection false-positive rate: duplicates (a second box with IoU$\,\ge0.5$)
and boxes with IoU 0.1--0.5 are neither hits nor SPUR, and a box on a real cross-street STOP sign counts as SPUR
although a conventional evaluation would score it as a true positive. At the primary operating point the
definitions agree closely over the 2{,}940 independent frames (YOLO: 3 duplicates, 1 box with IoU 0.1--0.5; RF-DETR: 0
and 3; one-to-one counts 1{,}265 vs.\ SPUR 1{,}261 and 376 vs.\ 373); at RF-DETR's original threshold they differ by
13\% (8{,}981 vs.\ 7{,}929). A spurious box is \emph{signage} if it overlaps (IoU$\,\ge0.1$) the projection of any
traffic-sign box taken from the CARLA level other than the ego sign; the sign type was not recorded, so signage may
include yield or speed signs and is not necessarily a STOP sign (the back of a cross-street STOP sign is the typical
case). We report two units: spurious boxes per frame (FPB, which therefore names SPUR per frame and differs from the
one-to-one quantity used for calibration) and the spurious-frame rate (SFR). ``Spurious'' does not mean
``hallucinated'': many spurious boxes are real but irrelevant signs.

""", "stopm")

# ---------------- monitors methods
P.sub(r"""Lane failure targets exist only for UFLD-v2, because CLRNet and LaneATT
have no far failures on this straight route.""", r"""Lane failure targets exist only for UFLD-v2, because CLRNet and LaneATT
have no far failures on this straight route; every UFLD-v2 failure there is a missing output (0 wrong outputs among
191, 43, 43 and 2 failures at 25, 23, 21 and 19\,m), so monitoring of \emph{wrong} lane outputs cannot be tested on
this route.""", "mon0")
P.sub(r"\paragraph{Monitor families.} All monitors are untrained.", r"""\paragraph{Monitor families.} No monitor is trained on failure labels. Several use pretrained components (the
detectors' own outputs, NIQE, BRISQUE) or reference statistics fitted on clear development frames (z-normalisation,
the pooled spectral reference, the Mahalanobis Gaussian).""", "mon1")

P.between(r"\paragraph{Calibration, metrics and decision coupling.}", r"\subsection{Independent-scene protocol}", r"""\paragraph{Calibration, alert budgets and score orientation.} Every score is oriented so that higher means riskier;
the orientation was fixed in code before any output was computed and never flipped, so scores below chance (BRISQUE,
spurious-box maximum confidence, candidate count) are genuine results. Scores are z-normalised on the clear frames of
the \emph{other four} variants of the same route (leave-one-variant-out); lane: the ground-truth-eligible frames at the
target row; STOP: within the \emph{true-distance band} of the target frame, so the STOP calibration uses the oracle
distance and the STOP budgets are not deployable as stated. The alert threshold at budget $\alpha$ is the $(1-\alpha)$
quantile (``higher'' interpolation) of the calibration scores; a frame alerts if its score is strictly larger. Failure
frames among the clear calibration frames are \emph{not} removed, so $\alpha$ is a budget on all clear frames, and for
discrete scores ties make the realised clear-weather rate differ from $\alpha$ (0--10\% over the evaluated monitors at
$\alpha=0.05$). The false-alert rate is false alerts over non-failure frames, summed over all distances and fog levels.
The calibration is same-scene (the other variants share road, sign and poses), so the budgets are optimistic by
construction. The distance oracle is oriented towards farther frames for misses and towards nearer frames for spurious
boxes; the rationale for the latter sign is documented in the frozen code but was not recorded in writing, so it favours
the oracle for ``oracle beats monitor'' comparisons only. We report AUROC and AUPRC (whose random value is the
prevalence) pooled, by distance band and by fog$\times$distance stratum, only where both classes have at least 30
frames; realised false-alert rates at $\alpha=0.05$; and risk--coverage curves. We call a score
\emph{decision-coupled} for a target when the target is (almost) a deterministic function of thresholding that
score: a STOP miss with no accepted box is, by construction, a frame whose maximum STOP confidence is below the
detector threshold, and a lane failure that is a missing output is, by construction, a frame whose lane-existence
decision is negative. A decision-coupled score can rank failures perfectly without carrying any information beyond
the detector's own decision, which is why we always report a \emph{missing-output baseline} (lane: no lane reported at
the row; STOP: no accepted box) next to the confidence scores.

""", "calib")

# ---------------- protocol 4.5 (C4)
P.sub(r"""Protocols, encounter lists, analysis plans and code hashes were frozen before the outputs they govern existed. The
lane and STOP protocols were frozen together; the STOP analysis plan (with \fpb{} primary) was frozen before any
detector ran on the new renders, and the lane analysis plan before any inference output was read.""",
r"""The lane and STOP protocols, the encounter list and the acquisition amendments were frozen before the outputs they govern
existed. The STOP analysis plan (with \fpb{} primary) was frozen before any detector ran on the new renders. The lane
analysis plan was frozen on 2026-11-21 at 17:32:41 UTC, after the CLRNet and LaneATT pass-1 inference had been written (17:25)
but before any inference output was opened (UFLD pass 1 was written at 17:34:05); for lanes the accurate statement is
therefore ``frozen before any output was read'', not ``before the outputs existed''.""", "c4")

# ---------------- new methods subsection 4.7
P.sub(r"""% =====================================================================
\section{Development-Route Results (RQ1)}""", r"""\subsection{Independent-scene monitoring protocol (IMON-1)}
\label{sec:imonmethods}

After the collaborator audit we re-examined the monitor families that need no re-inference on the independent scenes
(CPU only; no rendering, inference or retraining). The protocol, code and the hashes of every input and of all 10{,}290
PNG renders were frozen on 2026-11-26 at 16:43 UTC before any score was computed and before any label was joined to a
score; one technical amendment (a column collision in the STOP label merge, found by a permuted-label smoke test on pilot
scores before any real outcome existed) changed no definition. Units are the 21 retained lane routes and 14 retained STOP
encounters (session A, seven fogs). Monitors: RMS contrast, dark channel and pooled spectral distance (image-only);
STOP maximum confidence over the saved boxes; the missing-output baseline (no accepted box); box-level confidence; the
distance and fog oracles in both orientations; and a random score. Calibration is leave-one-town-out on fog-0 frames of
the other towns, label-free and without distance conditioning, with the same quantile rule as above. Missing and wrong
outputs are separate targets (lane: missing vs.\ wrong given an output; STOP: miss vs.\ spurious accepted box at box
level). Only M-H2 (box-level confidence ranks correct above spurious accepted boxes; two one-sided exact sign-flip
tests over encounters, Holm) is confirmatory; M-H1 (confidence minus no-box baseline), M-H3 (image monitors minus the
better orientation of the distance oracle, within fog) and M-H4 (clear-weather alert rate) are estimation with
pre-set criteria, and everything else is exploratory. The monitors were designed on the development route and never
tuned on these scenes, but the scenes share the simulator, camera and render pipeline.

% =====================================================================
\section{Development-Route Results (RQ1)}""", "imonm")

P.save()
print("PART1 OK", len(P.log))
