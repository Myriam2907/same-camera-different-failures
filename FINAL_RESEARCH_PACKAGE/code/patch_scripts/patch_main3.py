import sys
sys.path.insert(0, r"<SCRATCH_DIR>/work")
from patchlib import Patcher
P = Patcher(r"C:/UTA/Courses/Fall2026/Computer vision/project/FINAL_RESEARCH_PACKAGE/manuscript_v4.2/main.tex")

# ---------------- Section 7
P.sub(r"""\fpb{} unless marked; $^\dagger$secondary, descriptive, Holm-adjusted as if in the family.""",
r"""\fpb{} unless marked; $^\dagger$secondary, descriptive, Holm-adjusted within the four secondary tests (all 1.0).""", "c17")
P.sub(r"had one YOLO-favouring encounter been a tie, Holm $p$ would be 0.084.", r"had one YOLO-favouring encounter been a tie, Holm $p$ would be 0.086 (exact 0.0859, not significant).", "c5")

P.sub(r"""2,940 frames per detector). FPB: spurious boxes per frame; SFR: spurious-frame rate; non-sig.: FPB excluding real
ego-irrelevant signs.}""", r"""2,940 frames per detector). FPB: spurious (SPUR) boxes per frame, i.e.\ accepted boxes with IoU$\,<0.1$ to the ego sign; SFR:
spurious-frame rate; non-sig.: FPB excluding boxes that overlap any other traffic-sign box (type not recorded). One-to-one
false-positive counts, the quantity used for calibration, differ from SPUR by $<1$\% at the \fpb{} thresholds and by 13\%
for RF-DETR original (8{,}981 vs.\ 7{,}929 boxes).}""", "fpcap")

P.between(r"\paragraph{Why H-S1 must be read narrowly (\expl).}", r"\begin{figure*}[tb]", r"""\paragraph{Why H-S1 must be read narrowly (\expl).} The \fpb{} thresholds were calibrated to a nominal 0.05
one-to-one false positives per frame on a 119-frame development pilot (5 boxes) and do not equalise spurious boxes on the new
scenes: YOLO produces 3.4 times RF-DETR's spurious boxes per frame (approximately 16 times for non-signage boxes;
\cref{tab:fptransfer}). In an exploratory sweep that chooses thresholds on the evaluation scenes to match the
false-positive rate (\cref{fig:p4}), the point estimates favour RF-DETR at low budgets ($\le0.1$ boxes per frame; mean
difference $-0.08$ to $-0.20$, 10--11 of 14 encounters) and YOLO at high budgets ($\ge0.3$; $+0.07$ to $+0.08$), but no
matched comparison reaches unadjusted $p<0.05$ and only two of the threshold-recalibrated bootstrap intervals exclude zero
(one in each direction). At RF-DETR's frozen threshold, the YOLO threshold with the same false-positive rate has a slightly
higher miss rate ($\Delta=-0.04$ [$-0.17$, 0.09]; 4 vs.\ 10 encounters); the four encounters favouring YOLO at that anchor
are all in Town13. Leave-one-encounter-out and fog-0-only calibration give the same budget-dependent pattern, but the
crossover depends on what counts as a false positive: with spurious boxes it lies between budgets 0.1 and 0.2, whereas
counting only non-signage boxes (closer to a conventional definition) the sign changes between 0.02 and 0.05, and
YOLO then misses less at every budget $\ge0.05$ (mean difference $+0.055$ to $+0.071$; fixed-threshold intervals exclude
zero, unadjusted and in-sample; recalibrated intervals were not computed). These are brackets of the budget grid, not
fitted crossover points (supplementary Table~\suppref{tab:matched}). H-S1 is therefore a statement about two pre-specified
thresholds, not a ranking of the detectors, and the matched comparison is too uncertain to rank them either.

""", "whyhs1")

# new subsection 7.3 inserted before the Discussion section header
P.sub(r"""% =====================================================================
\section{Discussion}""", r"""\subsection{Monitors on independent scenes}
\label{sec:indepmon}

This subsection reports IMON-1 (\cref{sec:imonmethods}); numbers are in \cref{tab:imon} and supplementary
Section~\suppref{sec:imonsupp}. Evidence class: only M-H2 is \conf; the rest is estimation or \expl.

\paragraph{Missing and wrong outputs both exist here.} Unlike the development route, the independent lane routes contain
wrong outputs in volume. Of 12{,}908 eligible in-band cells per model, 7{,}501 (UFLD-v2), 5{,}799 (LaneATT) and 382
(CLRNet) have no reported lane, while CLRNet reports a wrong lane on 1{,}265 of its 12{,}526 reported cells and LaneATT on
535 of 7{,}109; UFLD-v2 has only 86 wrong cells among 5{,}407 reported (one to three eligible routes), so its wrong-output
monitoring is untestable. STOP at \fpb{}: YOLO has 658 misses (626 with no accepted box) and RF-DETR 1{,}034 (1{,}032).

\begin{table}[tb]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Monitors on independent scenes (IMON-1; 21 lane routes, 14 STOP encounters; session A). Only M-H2 is confirmatory;
CIs are unit-bootstrap 95\%; $\Delta$ is AUROC(max.\ confidence) minus AUROC(no-box indicator). Within-fog values are
image-monitor AUROC minus the better orientation of the distance oracle (fog 15--90, per unit).}
\label{tab:imon}
\begin{tabular}{@{}L{2.9cm}L{4.65cm}@{}}
\toprule
Question & Result\\
\midrule
M-H2 box-level confidence, spurious vs.\ correct accepted boxes (\conf) & mean per-encounter AUROC RF-DETR 0.852 (11/11
encounters $>0.5$), YOLO 0.841 (12/12); Holm $p=0.0005$ for both; pooled 0.849 [0.809, 0.889] and 0.828 [0.769, 0.871]\\
M-H1 confidence vs.\ no-box baseline, STOP misses at \fpb{} & $\Delta=+0.001$ [0.000, 0.002] RF-DETR (criterion $<0.02$
met); $+0.027$ [0.005, 0.060] YOLO (not met; 32 box-present misses)\\
M-H3 image monitors vs.\ distance oracle within fog & $-0.26$ to $-0.64$ for all image monitors and targets with $\ge3$
units; every CI below 0 (e.g.\ STOP RF-DETR contrast $-0.435$ [$-0.58$, $-0.31$], 12 encounters; UFLD-v2 contrast $-0.280$
[$-0.38$, $-0.16$], 16 routes)\\
M-H4 clear-weather alert rate at $\alpha=0.05$ & lane 5.9--9.5\% (met); STOP contrast 7.6\% (met), dark channel 11.4\% and
spectral 18.6\% (not met)\\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Box-level confidence is informative (M-H2, \conf).} Among accepted boxes at \fpb{}, confidence ranks correct
above spurious boxes in every eligible encounter (RF-DETR 11/11, YOLO 12/12; exact sign-flip $p=4.9\times10^{-4}$ and
$2.4\times10^{-4}$, both Holm 0.0005). The result also holds at the original thresholds (0.859, 0.840; descriptive) and
increases when spurious boxes that overlap another traffic sign are removed (0.949 for RF-DETR, from only 33 boxes, and
0.917 for YOLO). The distance oracle is below 0.5 here: boxes nearer the sign are more often spurious. Together with the
frame-level result (AUROC 0.21--0.24 for a spurious frame given an accepted box, as on the development route) this
replaces the development-route statement that confidence is ``blind'' to wrong boxes: confidence is informative at box
level and uninformative at frame level, where a confident correct detection masks the spurious box.

\paragraph{Decision coupling replicates for misses (M-H1).} Where misses are absences of output, maximum confidence adds
essentially nothing to the no-box indicator: pooled AUROC 1.000 vs.\ 0.999 for RF-DETR ($\Delta=+0.001$), and 0.993 vs.\
0.976 for YOLO ($\Delta=+0.027$), whose few box-present misses (32 of 658) leave a little room. At the original thresholds
the gap is larger for RF-DETR ($+0.122$ [0.041, 0.233], 8 encounters; 77 box-present misses). The claim that confidence
adds nothing beyond the decision is therefore exact for RF-DETR at \fpb{} and approximate for YOLO.

\paragraph{Image-only monitors do not beat the distance oracle within fog (M-H3).} Pooled over fogs, image scores are near
chance for STOP misses (AUROC 0.48--0.54) and weak for lane missing outputs (UFLD-v2: 0.56--0.63; supplementary
Table~\suppref{tab:imonpooled}), while the distance oracle reaches 0.93--0.94 for STOP misses. Within a fog level every
image monitor is below the better orientation of the distance oracle (\cref{tab:imon}). Image scores carry some signal for
UFLD-v2 only through fog, because its missing-output rate rises with fog (per-route mean AUROC 0.75 [0.66, 0.83] for
contrast, pooled over fogs). For STOP, fog barely changes failures on these encounters (YOLO misses at \fpb{}: 89 of 420
at fog 0 vs.\ 115 at fog 90), so an image-level fog detector cannot predict them. This agrees with H-S2 not being
rejected.

\paragraph{Wrong lane outputs (\expl).} No image monitor is reliable when an output exists: CLRNet pooled AUROC 0.43--0.59
(dark channel 0.587 [0.47, 0.68]); LaneATT dark channel 0.723 [0.58, 0.83] pooled but 0.528 within fog (3 routes). The
UFLD-v2 existence probability, CLRNet and LaneATT confidences were not saved and were not re-extracted, so confidence-based
monitoring of wrong lane outputs remains untested.

\paragraph{Alert budgets transfer poorly.} Calibrated on clear frames of other towns, the realised clear-weather alert rate
at nominal $\alpha=0.05$ is 5.9--9.5\% for lane frames and 7.6--18.6\% for STOP frames; the dark-channel and spectral STOP
monitors miss the pre-set 2--10\% band. False-alert rates among non-failure cells rise with fog: UFLD-v2 missing output,
contrast 0.07 at fog 0 and 1.00 from fog 45; STOP misses, contrast 0.05--0.08 at fog 0 and 0.70--0.78 from fog 45 (dark
channel 0.22--0.29 and spectral distance 0.50--0.58 at fog $\ge45$; supplementary Fig.~\suppref{fig:imonfog}). The
development-route statement ``near-constant alarms in fog'' therefore holds for lane monitors but is weaker for STOP.

\paragraph{Scope.} Not re-evaluated: UFLD existence probability, CLRNet/LaneATT confidence, STOP energy and Mahalanobis (they
need re-inference), NIQE/BRISQUE, and the track-loss, unsupported-box and width-instability scores (pose spacing differs).
The oracle comparison uses the better of two orientations, which favours the oracle; units are few (14 encounters, 21 routes,
single-unit towns); pooled AUROCs treat cells of a route as exchangeable (the unit bootstrap accounts for route clustering,
not for within-route pose correlation). Nothing here concerns driving safety or real fog.

% =====================================================================
\section{Discussion}""", "imon73")

# ---------------- Discussion
P.sub(r"""\Cref{tab:claims} separates what the evidence supports from what it only suggests.""",
r"""\Cref{tab:claims} separates what the evidence supports from what it only suggests; all statements refer to these CARLA
scenes.""", "disc0")
P.sub(r"""Image-only monitors detect fog, not task failure; confidence and energy are decision-coupled & \dev & one route,
about 35 scores $\times$ 8 targets; not tested on independent scenes\\""",
r"""Image-only monitors detect fog, not task failure; for STOP misses confidence equals the no-box decision (RF-DETR) or
nearly (YOLO) & \dev{} + \expl & development route (about 35 scores $\times$ 8 targets); independent scenes replicate it
for contrast, dark channel, spectral distance, maximum confidence only; energy, Mahalanobis, UFLD existence probability
not re-tested\\
Box-level confidence separates correct from spurious accepted boxes (AUROC 0.84--0.85) & \conf & 14 STOP encounters,
\fpb{}; frame-level confidence does not (0.21--0.24); spurious boxes are mostly real but irrelevant signs\\""", "claims")

P.between(r"\paragraph{Reliability belongs to the task, model, operating point and range.}", r"\paragraph{Detector comparisons are operating-point comparisons.}", r"""\paragraph{Reliability belongs to the task, model, operating point and range.} In these CARLA scenes, one RGB stream
yields different failure points for different consumers. At their original thresholds, classical STOP detectors fail
early and deep detectors do not; the far-lane fog loss on eligible in-band cells is a property of UFLD-v2 (confirmed on
independent routes) rather than of fogged lane perception in general; and the STOP ranking changes with the threshold
and the distance band. Clear-weather accuracy did not predict robustness: template matching had the best clear-weather
coverage and failed first. A benchmark that reports one curve per task would hide all of this. Reporting
availability and conditional correctness separately was essential: under a missing-output penalty, UFLD-v2's
withdrawal, LaneATT's mixture and CLRNet's extra wrong outputs would all appear as the same kind of error.

""", "disc1")

P.between(r"\paragraph{What this means for monitoring (development route).}", r"\paragraph{Simulation studies need stability gates.}", r"""\paragraph{What this means for monitoring.} In these scenes, image-level scores answer ``is there fog?'', which every
consumer shares, but not ``is this output wrong?'', which differs by task and failure type: on the development route and
again on independent scenes they did not separate failures within a fog level better than the distance oracle, and a
clear-weather alert budget turned into frequent alarms in fog (near-constant for lane monitors, 22--78\% for STOP monitors
at fog $\ge45$). Confidence-type scores add nothing beyond the accept/reject decision for failures that are absences of
output (exactly for RF-DETR at \fpb{}, by 0.03 AUROC for YOLO), and a lane monitor built from the reported lane is a
restatement of the label. Confidence is not useless, however: box-level confidence separates correct from spurious accepted
boxes, while frame-level confidence cannot flag a spurious box beside a confident correct detection. A useful monitor must
therefore be validated per task and per failure type, against the missing-output baseline, with oracle baselines and a fixed
false-alert budget, at the operating point at which the detector is deployed. Monitors that need re-inference, and
confidence-based monitoring of wrong lane outputs (which exist in volume for CLRNet and LaneATT), remain untested.

""", "disc2")

# ---------------- Limitations
P.sub(r"""\item \emph{Operating points.} H-S1 depends on the operating point, passes Holm by 0.003, and compares unequal
false-positive rates on the new scenes. The development-route \fpb{} budget was calibrated on poses of one
development variant.""", r"""\item \emph{Operating points.} H-S1 depends on the operating point, passes Holm by 0.003, and compares unequal
spurious-box rates on the new scenes. The development-route \fpb{} budget (nominally 0.05) was calibrated on one-to-one
false positives of a 119-frame pilot that shares poses with the evaluation route, and spurious boxes are an
ego-relevance metric, not conventional false positives; the crossover budget depends on that definition.""", "lim2")
P.sub(r"""\item \emph{Monitoring scope.} Monitors were evaluated only on the development route, where position, scene and fog
are entangled; about 35 scores were compared post hoc. No monitor was validated on independent scenes.""",
r"""\item \emph{Monitoring scope.} About 35 monitors were compared post hoc on the development route, where position, scene
and fog are entangled. On independent scenes only image-only scores, the missing-output baselines and detector confidence
were re-examined (CPU, 14 encounters, 21 routes, single-unit towns); alert budgets are calibrated on clear frames
(same-scene on the development route, other towns on the independent scenes, and the STOP development budgets use the
oracle distance). Monitors that need re-inference were not re-examined, and confidence-based monitoring of wrong lane
outputs is untested.""", "lim4")

# ---------------- Conclusion
P.between(r"Under fog, a shared camera does not have one reliability", r"\small", r"""In these CARLA scenes, a shared camera under fog does not have one reliability: it has one per task, model, operating
point and range. On a development route, image-level monitors detect fog rather than task failure, and confidence-type
monitors rank missed detections well only because a miss is an absence of output that they re-read. On independent
scenes under frozen protocols, the model-specific fog loss of UFLD-v2 on eligible in-band far cells is confirmed, and
exploratory analysis attributes it to output withdrawal; the STOP detector ranking holds only at the primary pre-specified
operating point, and matching spurious-box rates (exploratory) did not resolve it. A frozen CPU re-examination of the
cheapest monitors on the same scenes replicates the development-route conclusions for image-only scores and for
confidence on misses, and shows that box-level confidence does separate correct from spurious boxes. The natural next
steps are to re-extract the confidences that were not saved (UFLD-v2 existence probability, CLRNet and LaneATT scores,
detector logits and features) and test monitors against wrong lane outputs, and to extend the stressors beyond fog.

{
""", "concl")

P.save()
print("P3 ok", len(P.log))
