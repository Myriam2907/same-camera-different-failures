# Reference audit (manuscript references + references needed by the revision)

- **Date:** 2026-11-23.
- **Method:** web search of publisher, proceedings, arXiv and indexing pages. Only paper titles were queried.
- **Earlier work:** the 2026-11-18 metadata verification in `docs/related_work_section2.md` (Crossref/OpenAlex, arXiv API, proceedings pages) is reused where noted. Full texts were not re-read today.

**Status labels:**
- **VERIFIED:** title, authors, venue and year confirmed against at least one authoritative page.
- **PARTIAL:** venue/year confirmed, but some field (DOI, pages, author order, edition) is not confirmed or sources conflict.
- **PREPRINT:** no peer-reviewed venue found.
- **NOT RE-CHECKED:** a standard reference not queried today. Verify before submission.

## 1. Manuscript references [1]-[10]

| # | Manuscript entry (abridged) | Status | Finding / action |
|---|---|---|---|
| [1] | Dosovitskiy et al., CARLA, CoRL 2017 | VERIFIED (2026-11-18) | PMLR vol. 78. Add "PMLR 78". The simulator version used (0.9.16) belongs in Methods, not the citation. |
| [2] | Jeon et al., CARLA-based lane-detection evaluation under heavy-rain sensor blockage, IEEE RA-L 7(4):9977-9984, 2022 | VERIFIED | IEEE Xplore document 9834062; DBLP `journals/ral/JeonKCPSLCL22`; 8 authors match. DOI string not captured: copy it from IEEE Xplore. |
| [3] | Belaroussi & Gruyer, fog impact on traffic-sign detection, IEEE IV 2014, pp. 1302-1306 | VERIFIED | Pages match; DOI 10.1109/IVS.2014.6856535 (one index source). Add the DOI after checking it on IEEE Xplore. |
| [4] | Bijelic et al., Seeing Through Fog Without Seeing Fog, CVPR 2020 | PARTIAL | Venue confirmed (CVF Open Access). Page ranges conflict: CVF 11682-11692 vs a university repository 11679-11689 (IEEE article 9157107). The manuscript gives no pages; if pages are added, use the IEEE Xplore range. |
| [5] | Sakaridis et al., ACDC, ICCV 2021 | NOT RE-CHECKED | Standard reference; verify DOI and pages. |
| [6] | Tian et al., DeepTest, ICSE 2018 | NOT RE-CHECKED | Standard reference; verify DOI and pages. |
| [7] | Gakhar, Gupta, Guha, Agarwal, Verma, Fourier domain adaptation for traffic light detection in adverse weather, ICCV Workshops 2025 | PARTIAL | Venue confirmed: 2COOOL workshop at ICCV 2025 (CVF Open Access supplemental). **Author order conflict:** the arXiv / ICCV listing found gives "I. Gakhar, A. Guha, A. Gupta, A. Agarwal, U. Verma", but the manuscript has Gupta before Guha. arXiv v1 (2411.07901) had a different title ("TLDR: …") and six authors. Check the CVF main paper page and correct the order. |
| [8] | Qin, Zhang, Li, UFLD-v2, IEEE TPAMI 46(5):2555-2568, 2024, doi 10.1109/TPAMI.2022.3182097 | VERIFIED (2026-11-18) | Early access 2022; the citation is correct. |
| [9] | Jocher et al., Ultralytics YOLO26, arXiv:2606.03748, 2026 | VERIFIED as **PREPRINT / technical report** | arXiv 2606.03748, "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models", submitted 2 Jun 2026, Jocher + 5 Ultralytics authors. Six authors listed in the manuscript; the individual names were not checked against the arXiv page. Do not confuse it with third-party YOLO26 analyses (arXiv 2601.12882, 2509.25164). |
| [10] | Robinson et al., RF-DETR, ICLR 2026, arXiv:2511.09554 | VERIFIED (venue PARTIAL) | arXiv v1 12-13 Nov 2025 and v2 exist; the five authors match; an ICLR 2026 poster page lists the title. Final camera-ready version not confirmed. Cite ICLR 2026 with the arXiv id. |

## 2. References needed by the revision (not in the manuscript list)

| Reference | Status | Note |
|---|---|---|
| Tabelini et al., LaneATT, CVPR 2021, pp. 294-302, doi 10.1109/CVPR46437.2021.00036 | VERIFIED | Required: LaneATT is a confirmatory-analysis model. |
| Zheng et al., CLRNet, CVPR 2022, doi 10.1109/CVPR52688.2022.00097 | VERIFIED (2026-11-18) | Required. |
| Sun, Xing, Blum, Siegwart, Cadena, See Yourself in Others, **ICRA 2022**, pp. 8409-8416 (arXiv:2110.02549) | PARTIAL | Venue and pages from a Researchr/DBLP-derived record and a library catalogue. **DOI suffix not confirmed.** Closest prior work: must be cited. |
| Keser et al., Benchmarking Vision Foundation Models for Input Monitoring in AD, **BMVC 2025** (arXiv:2501.08083) | PARTIAL | BMVA proceedings paper 1036. Sources conflict on the edition (35th vs 36th; the conference site says 36th BMVC 2025, Sheffield). Cite "BMVC 2025" and check the proceedings DOI. |
| Becker, Weiss, Hübner, Arens, Self-Aware Object Detection via Degradation Manifolds, arXiv:2602.18394 (2026) | PREPRINT | v1 only (20 Feb 2026). Cite as a preprint. Full text was read by an agent on 2026-11-19; re-read the relevant section before citing specifics. |
| Lee et al., NeurIPS 2018 (Mahalanobis) | VERIFIED (2026-11-18) | Required (STOP and lane Mahalanobis). |
| Liu et al., NeurIPS 2020 (energy) | VERIFIED (2026-11-18) | Required. State that it was adapted to sigmoid detection heads. |
| Hendrycks & Gimpel, ICLR 2017 (MSP) | VERIFIED (2026-11-18) | Required. |
| Mittal et al., NIQE (IEEE SPL 2013) and BRISQUE (IEEE TIP 2012) | VERIFIED (2026-11-18) | Required. |
| Ledoit & Wolf, "A well-conditioned estimator for large-dimensional covariance matrices", J. Multivariate Analysis 88(2), 2004 | NOT RE-CHECKED | Shrinkage estimator used for Mahalanobis. Verify the volume and pages. |
| Geifman & El-Yaniv, NeurIPS 2017 (risk-coverage) | VERIFIED (2026-11-18) | If risk-coverage figures are kept. |
| Kong et al., IJMDEM 10(1), 2019 | VERIFIED (2026-11-18) | Supports the NR-IQA finding. |
| Rahman, Sünderhauf, Dayoub, IROS 2019 | VERIFIED (2026-11-18) | Closest STOP-specific work. |
| Zhang & Eskandarian, IEEE T-ITS 2023, doi 10.1109/TITS.2023.3303320 | PARTIAL | Volume, issue and pages missing from the verified list. Add them from IEEE Xplore. |
| Michaelis et al., arXiv:1907.07484 | PREPRINT | No peer-reviewed venue found (2026-11-18). |
| Venkataramanan et al., Electronic Imaging 2022 (IQSP-334) | VERIFIED (2026-11-18) | — |

## 3. Software and model provenance that a reviewer may ask for (not bibliography)

- **RF-DETR-L:** the original Python package version is **unrecorded**. The checkpoint `rf-detr-large-2026.pth` was MD5-validated, and its behaviour was verified on all 3,045 development frames (S7 §2). State this in Methods.
- **Thresholds:** YOLO26s `yolo26s.pt` is Git-LFS-verified. The thresholds come from `stop_reeval/server_v2/operating_points.csv`.
- **Lane-model checkpoints:**
  - UFLD-v2 `culane_res18.pth`;
  - CLRNet R18 and LaneATT R18 (CULane-trained), from their environments `scdf-clrnet` / `scdf-laneatt` exported in the archive.
  - Record the exact checkpoint files and hashes in the appendix (source: `lane_baselines/` reports).
- **Simulator:** CARLA 0.9.16 (development and independent scenes); large maps Town12/13/15.

## 4. Summary of unverifiable or conflicting metadata (action before submission)

1. Sun et al. (ICRA 2022): DOI suffix.
2. Keser et al. (BMVC 2025): edition number and DOI.
3. Gakhar et al. [7]: author order (Guha vs Gupta).
4. Bijelic et al. [4]: page range conflict (only if pages are given).
5. YOLO26 [9]: individual author names against arXiv.
6. RF-DETR [10]: camera-ready vs arXiv version.
7. Jeon et al. [2], Belaroussi & Gruyer [3]: DOI strings to copy from IEEE Xplore.
8. Zhang & Eskandarian: volume, issue and pages.
9. Becker et al., Michaelis et al.: preprints only.
10. Not re-checked today: ACDC [5], DeepTest [6], Ledoit & Wolf.

## Sources consulted (2026-11-23)

- https://arxiv.org/abs/2606.03748 ; https://docs.ultralytics.com/models/yolo26/
- https://arxiv.org/abs/2511.09554v1 ; https://iclr.cc/virtual/2026/poster/10007257
- https://arxiv.org/abs/2411.07901v1 ; https://openaccess.thecvf.com/content/ICCV2025W/2COOOL/supplemental/Gakhar_Fourier_Domain_Adaptation_ICCVW_2025_supplemental.pdf
- https://ieeexplore.ieee.org/abstract/document/9834062 ; https://dblp.uni-trier.de/rec/journals/ral/JeonKCPSLCL22.html
- https://manuscript.isc.ac/Inventory/49/181826.htm (Belaroussi & Gruyer metadata)
- https://openaccess.thecvf.com/content_CVPR_2020/html/Bijelic_Seeing_Through_Fog_Without_Seeing_Fog_Deep_Multimodal_Sensor_Fusion_CVPR_2020_paper.html ; https://collaborate.princeton.edu/en/publications/seeing-through-fog-without-seeing-fog-deep-multimodal-sensor-fusi/
- https://researchr.org/publication/SunXBS022 ; https://arxiv.org/abs/2110.02549
- https://bmvc2025.bmva.org/proceedings/1036/ ; https://bmvc2025.bmva.org/ ; https://arxiv.org/abs/2501.08083
- https://arxiv.org/abs/2602.18394
- https://openaccess.thecvf.com/content/CVPR2021/html/Tabelini_Keep_Your_Eyes_on_the_Lane_Real-Time_Attention-Guided_Lane_Detection_CVPR_2021_paper.html ; https://arxiv.org/abs/2010.12035
