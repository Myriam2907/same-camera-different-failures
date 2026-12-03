# Section 2: related work, contribution, monitoring baselines

Status: 2026-11-18. **Verification standard:** every citation below was confirmed against its DOI record
(Crossref/OpenAlex metadata of IEEE, ACM, Springer, AAAI, IS&T), the arXiv API, or the official proceedings pages
(proceedings.neurips.cc, proceedings.mlr.press). DBLP and OpenReview blocked automated access and were not used.
**Full texts were not read**: comparison cells come from the abstracts, and "not stated" means "not stated in the
abstract". Re-check cells against the full papers before submission. One candidate (a 2024 NAECON paper extending
Kong et al.) is excluded because its authors and title could not be confirmed.

Corrections to earlier informal citations:
- Rahman et al., IEEE Access 2021: the authors are Q. M. Rahman, P. Corke, F. Dayoub (not Milford).
- Yatbaz et al. T-ITS has three authors and appeared in vol. 25, 2024.
- UFLD-v2 appeared in TPAMI vol. 46, 2024 (early access 2022).
- Michaelis et al. 2019 is an arXiv preprint only; no peer-reviewed venue was confirmed.

## 2.1 Comparison of the closest work

| Work | Tasks | Conditions | Scene diversity | Monitor inputs | Reference / labels needed | Evaluation |
|---|---|---|---|---|---|---|
| Zhang et al. CVPR 2014 (ALERT) | several separate vision systems (segmentation, vanishing point, memorability, attributes) | not stated | several datasets | image features, model-independent | training labels (each system's accuracy) | two failure-prediction metrics (not named in abstract) |
| Daftry et al. IROS 2016 | MAV visual navigation | outdoor natural scenes | not stated | raw sensor input | failure labels for training | not stated |
| Hecker et al. IV 2018 | end-to-end driving | adverse weather/illumination mentioned, not controlled | real driving datasets | camera images | training labels (model vs human manoeuvre gap) | failure-score prediction |
| Rahman et al. IROS 2019 | traffic-sign detection (false negatives) | not stated | BTSD, GTSRB | detector internal features | training labels | precision at 80 % recall |
| Stocco et al. ICSE 2020 (SelfOracle) | end-to-end steering | injected anomalous contexts | Udacity simulator | input image, autoencoder reconstruction error | nominal data only | misbehaviours predicted, lead time |
| Stocco et al. ASE 2022 (ThirdEye) | end-to-end steering | out-of-distribution conditions | Udacity simulator | attention maps vs input autoencoder | nominal data only | misbehaviours predicted, lead time |
| Grewal et al. ICST 2024 | end-to-end steering | OOD and mutation-induced | 3 Udacity benchmarks | MC-Dropout, deep-ensemble uncertainty vs autoencoder and attention monitors | none at run time | detections, false alarms, lead time, overhead |
| Miller et al. ICRA 2018 | object detection | open-set | synthetic + real robot data | dropout-sampling uncertainty | none at run time | precision/recall |
| Schubert et al. IJCNN 2021 (MetaDetect) | object detection (box level) | not stated | KITTI, VOC, COCO | hand-crafted features of detector outputs | IoU training labels | accuracy, AUROC, R² |
| Rahman et al. IROS 2021 | object detection | varying environment | several driving datasets | detector internal features | mAP training labels | mAP prediction per frame window |
| Venkataramanan et al. EI 2022 | object detection | real camera distortions (flare, blur, exposure) | LIVE-RoadImpairs | no-reference image quality | failure-rate training labels | prediction of detection failure rates |
| Kong et al. IJMDEM 2019 *(full text)* | pedestrian detection, **3 detectors (DPM, HOG, LDCF)**; label = their averaged accuracy | blur, motion blur, noise, downsampling (synthetic; no fog) | 10 videos (MOT, Duke MTMC) | HOG + object-size features → bagged regression trees | trained on rFDA accuracy labels | RMSE/LCC/SROCC; **BRISQUE and BLIINDS-II correlate poorly with detection accuracy** |
| Zhang & Eskandarian T-ITS 2023 *(full text, arXiv v2)* | 2D detection, **YOLOv4 and DINO** | real cloudy/sunny/rainy/night + **graded synthetic fog** (Automold) | BDD100K, KITTI, nuScenes + own drive | image + superpixels (SPA-NET); target DQI uses saliency + detector output + GT | trained on DQI labels | R², SRCC, PLCC vs learned B-IQA |
| Sun et al. arXiv 2110.02549 *(full text)* | **several tasks from one image** (semantic seg., depth, normals, instance seg.) | Foggy Cityscapes, WildDash, Dark Zurich | Cityscapes-trained | attention monitor on task outputs | **trained** on per-task error maps | AUPR-Error/Success, FPR95 vs entropy, MC dropout |
| Keser et al. arXiv 2501.08083 *(full text)* | segmentation pipeline (DeepLabV3+) | Foggy Cityscapes (2 levels), ACDC fog/night/rain/snow | Cityscapes, ACDC | frozen foundation-model features + density (model-agnostic) **vs model-dependent** GradNorm/Energy/MaxLogit/ODIN | unsupervised on clear images | AUROC/AUPR/FPR95 on **OOD labels**, not per-frame failure |
| Becker et al. arXiv 2602.18394 *(full text, agent-read; re-check before citing)* | COCO detection (YOLO, RT-DETR) | synthetic corruptions incl. 5 fog severities; Seeing Through Fog; BDD rain | COCO + real adverse sets | degradation embedding vs NR-IQA vs detector uncertainty vs feature OOD | pristine-vs-degraded labels ("not per-instance correctness") | detection of degradation |
| Cheng et al. DATE 2019 | classification | not stated | not stated | neuron activation patterns | training data | misclassifications flagged vs false alarms |
| Guerin et al. AAAI 2023 | classification | OOD datasets | popular datasets | several OOD-style monitors | varies | argues monitors must be scored on wrong predictions, not OOD detection |
| Michaelis et al. arXiv 2019 | detection robustness benchmark (no monitor) | corruptions incl. weather | Pascal-C, COCO-C, Cityscapes-C | — | — | performance retained |
| **This study** | **lane detection + STOP detection (4 detectors) sharing one camera** | **controlled 7-level fog sweep, matched poses** | **1 development route (35 runs) + 16 new CARLA routes (lane, exploratory)** | **image-only (contrast, dark channel, Fourier, NIQE, BRISQUE), model-dependent (confidence, existence, MSP, energy, Mahalanobis), task-specific (width instability, track loss, unsupported boxes)** | **none trained; clear-weather calibration only; Fourier paired variant needs a same-pose clear image (diagnostic)** | **AUROC, AUPRC with prevalence, risk-coverage, alert budgets, within fog × distance strata, route-cluster bootstrap** |

**Is the question already answered?** No verified paper answers it (confirmed on full texts; see §2.1b).
Image-quality-for-detection work (Venkataramanan 2022, Kong 2019, Zhang & Eskandarian 2023) shows that learned
image-quality models can predict detector performance. It covers one task (detection) and is trained on specific
detectors' performance labels (one, three averaged, or two detectors), so it is effectively task-specific; only
Zhang includes graded synthetic fog.
The closest comparative design is the autonomous-driving testing line (SelfOracle, ThirdEye, Grewal et al.): it
compares input-level against model-level monitors, finding uncertainty monitors stronger in Grewal et al., but for a
single end-to-end steering task. Guerin et al. make the conceptual point that detecting a distribution shift is not
detecting errors, but only for classification. Hendrycks & Dietterich, Michaelis et al. and Sakaridis et al. measure
robustness to corruptions/fog without monitoring.

## 2.1b Full-text verification (2026-11-19) and corrections
Ten closest papers were read in full (PDF text; section numbers in the verification log). Corrections to the
abstract-level reading:
- **Image quality for detection** (Venkataramanan, Kong, Zhang): all three train on detector-derived performance
  labels, so they are effectively task-specific. They are not all single-detector: Kong averages 3 detectors and
  Zhang uses 2. They are not all fog-free: Zhang uses graded synthetic fog. Kong benchmarks BRISQUE/BLIINDS-II and
  finds poor correlation with detection accuracy, which is consistent with our NIQE/BRISQUE result.
- **AD-testing line:** SelfOracle compares only black-box input monitors (autoencoder vs DeepRoad). ThirdEye
  (white-box attention) and Grewal (MC-Dropout/ensembles) compare model-level monitors against SelfOracle; Grewal
  finds uncertainty stronger. All three cover one end-to-end steering task in Udacity with system-level failures,
  and all three include fog among their injected conditions.
- **Closest prior work on the multi-task aspect:** Sun et al. (2110.02549) predicts per-task failures for several
  tasks from one image, under Foggy Cityscapes, with a monitor trained on error maps and no image-quality monitors.
- **Input vs model monitors under fog:** Keser et al. and Becker et al. compare model-agnostic input monitors against
  model-dependent scores, for a single task, with OOD or degradation labels rather than per-frame task failure.
- **Rahman 2019** (missed traffic signs) is the closest STOP-specific work: a single detector, trained on that
  detector's false negatives, with synthetic rain/fog added to test images (not graded or pose-matched).

## 2.2 Proposed contribution (revised after the full-text check)

> To our knowledge, no prior work compares (i) task-agnostic image-level monitors (statistics, no-reference quality,
> Fourier), (ii) model-dependent uncertainty/OOD scores and (iii) task-specific consistency checks, all **untrained**,
> as **per-task failure predictors** for **heterogeneous driving tasks (lane and STOP-sign detection) sharing one
> camera**. We do this under a **pose-matched 7-level CARLA fog sweep** stratified by fog and distance.
> - Multi-task failure prediction exists, but with a trained monitor on dense-prediction tasks [Sun et al.].
> - Input-vs-model monitor comparisons target OOD or degradation detection for one task [Keser et al.; Becker et al.].
> - In AD testing, input- and model-level misbehaviour predictors have been compared for a single end-to-end steering
>   model [SelfOracle; ThirdEye; Grewal et al.].
> - Image-quality predictors of detection performance are trained on specific detectors' labels [Venkataramanan;
>   Kong; Zhang & Eskandarian].
>
> The three findings below (fog vs failure, decision coupling, task-dependent meaning of one warning) are unchanged.

## 2.2-old (superseded abstract-level statement, kept for traceability)

> When several perception tasks share one camera, we test whether task-agnostic image-level signals (image
> statistics, standard no-reference quality, Fourier spectra) can identify which task outputs are unreliable,
> compared with model-dependent and task-specific signals, under a controlled fog sweep with matched camera poses
> and with failures defined separately per task (missing/inaccurate lane output at a distance, missed STOP, spurious
> STOP). The study contributes:
> 1. A fair, frozen-protocol comparison showing that image-level signals mainly measure fog, not task failure. Within
>    fog × distance strata they rarely beat knowing the distance, and the same image warning has opposite meanings
>    for different tasks (e.g. Fourier AUROC about 0.8 for RF-DETR misses but about 0.33 for RF-DETR spurious boxes).
> 2. Evidence that most fog-induced failures here are output absences, so detector confidence and existence scores
>    look near-perfect partly because they are the decision variable (decision coupling). This is reported
>    separately from genuinely independent evidence.
> 3. Corrected evaluation protocols for the original findings (STOP operating points at a common FP budget, a lane
>    reliability range from a dense distance grid) and a Fourier ablation showing the Fog30 anomaly is not an artefact
>    of the score's formulation.
>
> We do not claim that task-specific monitoring beats every generic method, that the findings generalise beyond
> CARLA fog, or any driving-safety benefit.

## 2.3 Monitoring baselines (justified; status from tested code only)

| Family | Baseline | Source | Why included | Status |
|---|---|---|---|---|
| image-only | RMS contrast, gradient, Laplacian variance, saturation, brightness | standard image statistics | cheapest task-agnostic signals; fog lowers contrast | implemented, tested (M0) |
| image-only | dark channel | He et al. CVPR 2009 / TPAMI 2011 | established haze/fog proxy | implemented, tested (M0) |
| image-only | Fourier spectral distance (pooled, reference-free) + 4 ablation variants | this project (`monitor/spectrum.py`) | the manuscript's monitor; ablation required by plan §6 | implemented, tested (post-hoc, `fourier_ablation/`, `m0_ext/`) |
| reference-assisted diagnostic | Fourier distance to the same-pose clear image | this project | kept as diagnostic per plan §7 (needs a paired clear frame; not deployable) | implemented, tested |
| image-only | NIQE | Mittal et al. IEEE SPL 2013 | standard no-reference IQA, no training needed | implemented, tested (pyiqa 0.1.13) |
| image-only | BRISQUE | Mittal et al. IEEE TIP 2012 | standard no-reference IQA | implemented, tested (pyiqa `brisque_matlab`; the torch `brisque` crashed on ~40 % of fog frames) |
| model-dependent | maximum softmax probability (MSP) | Hendrycks & Gimpel ICLR 2017 | the canonical published confidence baseline | STOP: existing `stop_maxconf_neg` (max detection confidence); lane: `lane_msp_far` (new). Tested |
| model-dependent | energy score | Liu et al. NeurIPS 2020 | published logit-based alternative to MSP | lane: `lane_energy_far` (row-classification logits) and `lane_exist_energy_far` (existence logits, decision-coupled). Tested. STOP: **not implemented** (needs detector logits; would require re-running YOLO/RF-DETR) |
| model-dependent | Mahalanobis feature distance | Lee et al. NeurIPS 2018 (single-Gaussian variant, Ledoit-Wolf shrinkage) | published feature-space novelty detector | lane: `lane_maha_feat` on UFLD backbone features. Tested. STOP: **not implemented** (needs detector features; re-run required) |
| model-dependent | MC-Dropout / dropout sampling | Gal & Ghahramani ICML 2016; Miller et al. ICRA 2018 | widely used uncertainty baseline | **not implemented, not tested**: needs dropout at inference (not checked in the UFLD/YOLO/RF-DETR heads) and repeated GPU passes |
| model-dependent, learned | ConfidNet, MetaDetect, Rahman 2019/2021 | Corbière NeurIPS 2019; Schubert IJCNN 2021; Rahman IROS 2019/2021 | learned introspection baselines | **not implemented**: need failure-label training; plan §9 says only if justified (M0 decided against on one route) |
| task-specific | lane width instability, existence; STOP track loss, unsupported boxes | this project (M0) | task consistency without ground truth | implemented, tested (M0) |
| reference | fog oracle, distance oracle, random | — | bounds; oracles not deployable | implemented (M0) |
| evaluation | risk-coverage / selective risk | Geifman & El-Yaniv NeurIPS 2017 | standard selective-prediction evaluation | implemented (M0, M1, m0_ext figures) |

## References (verified)

- Corbière, Thome, Bar-Hen, Cord, Pérez. Addressing Failure Prediction by Learning Model Confidence. NeurIPS 32, 2019.
- Cheng, Nührenberg, Yasuoka. Runtime Monitoring Neuron Activation Patterns. DATE 2019. doi:10.23919/DATE.2019.8714971
- Daftry, Zeng, Bagnell, Hebert. Introspective Perception: Learning to Predict Failures in Vision Systems. IROS 2016. doi:10.1109/IROS.2016.7759279
- Dosovitskiy, Ros, Codevilla, Lopez, Koltun. CARLA: An Open Urban Driving Simulator. CoRL, PMLR 78, 2017.
- Gal, Ghahramani. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. ICML, PMLR 48, 2016.
- Geifman, El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS 30, 2017.
- Grewal, Tonella, Stocco. Predicting Safety Misbehaviours in Autonomous Driving Systems Using Uncertainty Quantification. ICST 2024. doi:10.1109/ICST60714.2024.00016
- Guerin, Delmas, Ferreira, Guiochet. Out-of-Distribution Detection Is Not All You Need. AAAI 37(12), 2023. doi:10.1609/aaai.v37i12.26732
- He, Sun, Tang. Single Image Haze Removal Using Dark Channel Prior. CVPR 2009 (doi:10.1109/CVPR.2009.5206515); TPAMI 33(12), 2011 (doi:10.1109/TPAMI.2010.168).
- Hecker, Dai, Van Gool. Failure Prediction for Autonomous Driving. IEEE IV 2018. doi:10.1109/IVS.2018.8500495
- Hendrycks, Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019. arXiv:1903.12261
- Hendrycks, Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR 2017. arXiv:1610.02136
- Kendall, Gal. What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? NeurIPS 30, 2017.
- Kong, Ikusan, Dai, Zhu, Ros. A No-Reference Image Quality Model for Object Detection on Embedded Cameras. IJMDEM 10(1), 2019. doi:10.4018/IJMDEM.2019010102
- Lee, Lee, Lee, Shin. A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks. NeurIPS 31, 2018.
- Liu, Wang, Owens, Li. Energy-based Out-of-distribution Detection. NeurIPS 33, 2020.
- Liu, Chen, Zhu, Tan. CondLaneNet: a Top-to-down Lane Detection Framework Based on Conditional Convolution. ICCV 2021. doi:10.1109/ICCV48922.2021.00375
- Michaelis et al. Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming. arXiv:1907.07484, 2019 (preprint).
- Miller, Nicholson, Dayoub, Sünderhauf. Dropout Sampling for Robust Object Detection in Open-Set Conditions. ICRA 2018. doi:10.1109/ICRA.2018.8460700
- Mittal, Moorthy, Bovik. No-Reference Image Quality Assessment in the Spatial Domain. IEEE TIP 21(12), 2012. doi:10.1109/TIP.2012.2214050
- Mittal, Soundararajan, Bovik. Making a "Completely Blind" Image Quality Analyzer. IEEE SPL 20(3), 2013. doi:10.1109/LSP.2012.2227726
- Qin, Zhang, Li. Ultra Fast Deep Lane Detection With Hybrid Anchor Driven Ordinal Classification. IEEE TPAMI 46(5), 2024. doi:10.1109/TPAMI.2022.3182097
- Rahman, Corke, Dayoub. Run-Time Monitoring of Machine Learning for Robotic Perception: A Survey of Emerging Trends. IEEE Access 9, 2021. doi:10.1109/ACCESS.2021.3055015
- Rahman, Sünderhauf, Dayoub. Did You Miss the Sign? A False Negative Alarm System for Traffic Sign Detectors. IROS 2019. doi:10.1109/IROS40897.2019.8968525
- Rahman, Sünderhauf, Dayoub. Online Monitoring of Object Detection Performance During Deployment. IROS 2021. doi:10.1109/IROS51168.2021.9635940
- Sakaridis, Dai, Van Gool. Semantic Foggy Scene Understanding with Synthetic Data. IJCV 126(9), 2018. doi:10.1007/s11263-018-1072-8
- Schubert, Kahl, Rottmann. MetaDetect: Uncertainty Quantification and Prediction Quality Estimates for Object Detection. IJCNN 2021. doi:10.1109/IJCNN52387.2021.9534289
- Stocco, Nunes, d'Amorim, Tonella. ThirdEye: Attention Maps for Safe Autonomous Driving Systems. ASE 2022. doi:10.1145/3551349.3556968
- Stocco, Weiss, Calzana, Tonella. Misbehaviour Prediction for Autonomous Driving Systems. ICSE 2020, pp. 359-371. doi:10.1145/3377811.3380353
- Venkataramanan, Facktor, Gupta, Bovik. Assessing the Impact of Image Quality on Object-Detection Algorithms. Electronic Imaging (IQSP-334), 2022. doi:10.2352/EI.2022.34.9.IQSP-334
- Sun et al. See Yourself in Others: Attending Multiple Tasks for Own Failure Detection. arXiv:2110.02549 (full text read; check venue before citing).
- Keser, Orhan, Amini-Naieni, Schwalbe, Knoll, Rottmann. Benchmarking Vision Foundation Models for Input Monitoring in Autonomous Driving. arXiv:2501.08083 (preprint).
- Becker et al. Self-Aware Object Detection via Degradation Manifolds. arXiv:2602.18394 (preprint; full text read by the verification agent; re-check before citing).
- Guerin, Ferreira, Delmas, Guiochet. Unifying Evaluation of Machine Learning Safety Monitors. ISSRE 2022. doi:10.1109/ISSRE55969.2022.00047 (CARLA pedestrian detection with a contrast-threshold image monitor).
- Yatbaz, Dianati, Woodman. Introspection of DNN-Based Perception Functions in Automated Driving Systems: State-of-the-Art and Open Research Challenges. IEEE T-ITS 25(2), 2024. doi:10.1109/TITS.2023.3315070
- Zhang, Eskandarian. A Quality Index Metric and Method for Online Self-Assessment of Autonomous Vehicles Sensory Perception. IEEE T-ITS 2023. doi:10.1109/TITS.2023.3303320
- Zhang, Wang, Farhadi, Hebert, Parikh. Predicting Failures of Vision Systems. CVPR 2014. doi:10.1109/CVPR.2014.456
- Zheng, Huang, Liu, Tang, Yang, Cai, He. CLRNet: Cross Layer Refinement Network for Lane Detection. CVPR 2022. doi:10.1109/CVPR52688.2022.00097
