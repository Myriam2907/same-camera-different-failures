# Bibliography notes (manuscript V4, refs.bib)

V4 starts from the V3 bibliography (`../manuscript_v3/BIB_NOTES.md`, verified 2026-11-23) and resolves the open fields below.

**How V4 checked them:**
- Crossref records (`api.crossref.org/works/<DOI>`, or the title search when the DOI was the unknown), publisher and proceedings pages, and the authors' institutional files.
- Only paper titles were queried.
- DBLP and IEEE Xplore returned bot-check pages, so neither was read in this round.

**Page-range convention:** when an entry gives a DOI, its pages follow the IEEE/Crossref record for that DOI. CVF Open Access can number the same paper differently; CLRNet and ACDC are the two cases where they differ.

## Fields added or changed in V4

| Key | Change | Source | Status |
|---|---|---|---|
| zheng2022clrnet | pages 888–897 | Crossref record of DOI 10.1109/CVPR52688.2022.00097 | CVF BibTeX gives 898–907. The DOI record is used. |
| sun2022seeyourself | DOI 10.1109/ICRA46639.2022.9812310 | Crossref; the doi.org link resolves to IEEE Xplore document 9812310 | verified |
| sakaridis2021acdc | pages 10745–10755, DOI 10.1109/ICCV48922.2021.01059 | Crossref | CVF BibTeX gives 10765–10775. The DOI record is used. |
| bijelic2020seeing | full first names, pages 11679–11689, DOI 10.1109/CVPR42600.2020.01170 | Crossref; CVF 2020 BibTeX (names agree) | verified |
| stocco2020misbehaviour | Michael Weiss, Marco Calzana | Crossref record of DOI 10.1145/3377811.3380353 | verified |
| mittal2013niqe | Anish Mittal, R. Soundararajan, Alan C. Bovik | Crossref gives initials only; first names from the authors' NIQE release README and the UT LIVE site | **Soundararajan's first name unverified**, so the initial is kept |
| zhang2023quality | vol. 24, no. 12, pp. 13801–13812, 2023 | Crossref | verified |
| rahman2019did | pages 3748–3753 | Crossref | verified |
| belaroussi2014fog | DOI 10.1109/IVS.2014.6856535 | Crossref | verified |
| liu2020energy | pages 21464–21475 | NeurIPS proceedings page and its BibTeX | verified |
| qin2024ufldv2 | full first names: Zequn Qin, Pengyi Zhang, Xi Li | Crossref | verified |

## Still open
- **gakhar2025fourier:** author order confirmed on arXiv v2, not on the CVF main-paper page.
- **keser2025benchmarking:** proceedings pages are a single unverified record; cited as "BMVC 2025" with no edition number.
- **tabelini2021laneatt:** pages 294–302 come from CVF/mlanthology. They were not re-checked against the IEEE record of its DOI, so the convention above is not confirmed for this entry.
- Preprints: jocher2026yolo26 and becker2026selfaware (arXiv only); robinson2026rfdetr (ICLR 2026 camera-ready not seen).
