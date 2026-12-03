import sys
sys.path.insert(0, r"<SCRATCH_DIR>/work")
from patchlib import Patcher
P = Patcher(r"C:/UTA/Courses/Fall2026/Computer vision/project/FINAL_RESEARCH_PACKAGE/manuscript_v4.2/main.tex")

# ---------------- Section 6 (development monitoring)
P.sub(r"""All results in this section are \dev{}: one route, with about 35 scores evaluated against 8 targets after the frozen
monitoring analysis was extended post hoc. \textbf{No monitor was evaluated on the independent scenes.}""",
r"""All results in this section are \dev{}: one route, with about 35 scores evaluated against 8 targets after the frozen
monitoring analysis was extended post hoc. \Cref{sec:indepmon} reports which of them replicate on the independent scenes.""", "s6a")
P.sub(r"""This
single fact explains most of what follows.""", r"""This
single fact explains most of what follows, and it means that wrong-output lane monitoring is untestable on this route.""", "s6b")

P.sub(r"image-only & RMS contrast & 0.88 & 0.68 & 83--87\%\\", r"image-only & RMS contrast & 0.88 & 0.68 & 85--86\%\\", "t4a")
P.sub(r" & Fourier (pooled) & 0.93 & 0.78 & 83--87\%\\", r" & Fourier (pooled) & 0.93 & 0.78 & 83--84\%\\", "t4b")
P.sub(r" & NIQE & 0.75 & 0.63 & 56--59\%\\", r" & NIQE & 0.75 & 0.63 & 56--58\%\\", "t4c")
P.sub(r" & Mahalanobis & 0.89 & 0.66 & 83--87\%\\", r" & Mahalanobis & 0.89 & 0.66 & 85--86\%\\", "t4d")

P.between(r"\paragraph{Confidence-type monitors are decision-coupled.}", r"\paragraph{Image-only and novelty scores detect fog.}", r"""\paragraph{Confidence-type monitors are decision-coupled.} Maximum confidence and energy rank missed STOP
signs almost perfectly (\cref{tab:monitor}). For misses they add nothing beyond the accept/reject decision they
re-read: a plain no-accepted-box indicator reaches AUROC 0.998 (YOLO) and 1.000 (RF-DETR) pooled, against 1.000 for
maximum confidence. UFLD's existence probability reaches AUPRC 0.91--0.99 for lane failures. Lane reach (the farthest
row at which the worse ego boundary is still reported) reaches AUPRC 1.00 in every supported lane stratum, but only
because it is a deterministic function of the output that defines the failure label: lane reach $>18$ is equivalent to
``no lane at 25\,m'' (191/191 failures, 0 false positives), and a plain missing-output indicator scores identically
(\cref{fig:strata}); it is a restatement of the label, not a monitor result. Two observations show that ranking well is
not alerting well and not evidence of independent risk information. First, at the clear-calibrated budget, maximum
confidence and energy still miss 63--98\% of STOP failures. Second, for the other STOP failure type they are
uninformative at frame level: among frames that contain an accepted box, maximum confidence has AUROC 0.14 (YOLO) and
0.22 (RF-DETR) for spurious frames, and for spurious boxes on signage 0.15 and 0.38 (energy 0.16 and 0.37), below
chance, because a spurious box usually coexists with a confidently detected ego sign. Frame-level confidence therefore
cannot flag a spurious box next to a correct one; box-level confidence can: among accepted boxes at \fpb{} it ranks
correct above spurious boxes with AUROC 0.90 (0.902 YOLO, 0.899 RF-DETR) on this route (boxes within a frame are not
independent, and most spurious boxes here are real but ego-irrelevant signs, which are weaker evidence of ``wrongness''
than hallucinations). \Cref{sec:indepmon} tests the box-level statement on independent scenes.

""", "decoupled")

P.sub(r"""the contrast, dark-channel and pooled-spectrum monitors
alarm on 100\% of non-failure frames at every fog level (a brightness score on 25--100\%;""",
r"""the contrast, dark-channel and pooled-spectrum monitors
alarm on 100\% of non-failure frames at every fog level from 15 to 90 (5--7\% at fog 0; a brightness score on 25--100\%;""", "c11")
P.sub(r"""BRISQUE stays near budget only by
missing at least 90\% of failures.""", r"""BRISQUE stays near budget only by
missing at least 90\% of failures. At fog 0 the realised clear-weather alert rate over all monitors and targets lies
between 0\% and 10\% rather than at the nominal 5\% (ties and same-scene calibration).""", "clear")
P.sub(r"""gives an area under the risk--coverage curve of 0.115 (perfect ranking 0.106), image scores 0.26--0.28, and random
rejection 0.41.""", r"""gives an area under the risk--coverage curve of 0.115 (perfect ranking 0.106), the four primary image scores 0.26--0.40,
and random rejection 0.41.""", "c13")
P.sub(r"""the distance oracle (square) and the best decision-coupled score
(diamond; lane: lane reach, STOP: maximum confidence or confidence gap);""",
r"""the distance oracle (square) and the best decision-coupled score
(diamond; lane: lane reach, which equals the missing-output indicator and restates the label; STOP: maximum confidence or confidence gap);""", "figcap")

P.between(r"\paragraph{Why these findings do not establish generalisation.}", r"\section{Independent-Scene Validation (RQ3)}", r"""\paragraph{Why these findings do not establish generalisation.} Monitor scores were compared on one road, one sign
and one junction, so position, scene content and fog are entangled: an image score that ``works'' may be tracking
where the car is. The five variants are lateral shifts of the same drive, failure targets are specific to each
detector and threshold, and about 35 scores were compared over 8 targets without multiplicity control. These results
therefore describe how the monitor families behave on this route, and why; \cref{sec:indepmon} shows which of them
survive on independent scenes.

% =====================================================================
""", "why")
