# Reference check for `paper/references.bib`

Checked 2026-10-13.

> **Checking metadata is not the same as reading the paper.** This check confirms that each entry's authors, title, venue, year, pages and DOI match the publisher's record. It does not show that anyone on the team has read the paper or that the paper supports the sentence citing it. The team rule still applies: cite a paper only after someone on the team has opened and read it, and that person checks the claim the paper is cited for.

## How it was checked

- **Crossref.** Each DOI was looked up at `https://api.crossref.org/works/<DOI>`, and the author list and order, title, container, volume, issue, pages or article number, and year were compared field by field.
- **DOI resolution.** Every DOI was checked through the doi.org Handle API (`https://doi.org/api/handles/<DOI>`). All 14 DOIs resolve (responseCode 1) to the publisher's page for the same paper.
- **Papers without a DOI.** For the NeurIPS and USENIX papers, the publisher's own page was used. DBLP could not be used because it returned a bot-protection page.
- **Spot checks.** Where a name or fact was in doubt, a second source was checked: OpenAlex, the nature.com article metadata, or the ACL Anthology BibTeX.
- **Status labels.**
  - VERIFIED: every field already in the entry was correct. Missing fields such as DOIs may have been added.
  - CORRECTED: at least one existing field was wrong or incomplete.
  - NOT VERIFIABLE: no authoritative source could be found for that field, so it was left as it was.

## Results

| # | Key | Short title | DOI | Verified against | Status |
|---|---|---|---|---|---|
| 1 | `ferrag2022edge` | Edge-IIoTset (IEEE Access 10, 40281–40306, 2022) | 10.1109/ACCESS.2022.3165809 | https://api.crossref.org/works/10.1109/ACCESS.2022.3165809 ; https://api.openalex.org/works/doi:10.1109/ACCESS.2022.3165809 | **CORRECTED:** the third author is **Djallel** Hamouda, not "Djalila" (Crossref, which is IEEE's own record, and OpenAlex agree). Added DOI. Braces added around `{Edge-IIoTset}`, `{IoT}` and `{IIoT}`. Title, volume, pages and year were already correct. |
| 2 | `neto2023ciciot` | CICIoT2023 (Sensors 23(13), 5941, 2023) | 10.3390/s23135941 | https://api.crossref.org/works/10.3390/s23135941 | **CORRECTED:** replaced "Neto, E. C. P. and others" with the full six-author list (Neto, Dadkhah, Ferreira, Zohourian, Lu, Ghorbani). Added volume 23, issue 13, article 5941 and the DOI. Title capitalisation now follows the publisher. |
| 3 | `moustafa2015unsw` | UNSW-NB15 (MilCIS 2015, pp. 1–6) | 10.1109/MilCIS.2015.7348942 | https://api.crossref.org/works/10.1109/MilCIS.2015.7348942 | **CORRECTED:** the full IEEE title ends with "(UNSW-NB15 network data set)", which was missing. Fixed booktitle capitalisation. Added DOI and location (Canberra, Australia). *Not cited in main.tex yet; TASK2 says to cite it only if B4 is included.* |
| 4 | `munilla2026xai` | Evaluation of XAI in IoT IDS under DeepFool adversarial conditions (Sensors 26(10), 2924, 2026) | 10.3390/s26102924 | https://api.crossref.org/works/10.3390/s26102924 | **CORRECTED:** the placeholder title "Explainable AI on Edge-IIoT" is replaced with the real title. Both author initials were wrong: "A. Munilla" is **Jorge** Munilla and "B. Khammas" is **Rana M.** Khammas. Added volume 26, issue 10 and article 2924. The DOI in TASK2 resolves to this paper, and the abstract matches its use in TASK2 (SHAP and LIME on BoT-IoT, Edge-IIoT and N-BaIoT, with DeepFool robustness). |
| 5 | `sharma2025self` | Interpretable intrusion detection for IoT using a self-attention-based XAI framework (Sci. Rep. 15, 39937, 2025) | 10.1038/s41598-025-23750-0 | https://api.crossref.org/works/10.1038/s41598-025-23750-0 ; https://www.nature.com/articles/s41598-025-23750-0 | **CORRECTED:** placeholder title replaced with the real title. The first author is **Kanta Prasad** Sharma, not "R." The full ten-author list replaces "and others". Added volume 15 and article 39937. The DOI in TASK2 resolves to this paper. |
| 6 | `wang2025shap` | Enhancing AI transparency in IoT intrusion detection using XAI techniques (Internet of Things 33, 101714, 2025) | 10.1016/j.iot.2025.101714 *(found)* | https://api.crossref.org/works/10.1016/j.iot.2025.101714 ; https://api.openalex.org/works/doi:10.1016/j.iot.2025.101714 | **CORRECTED:** placeholder title replaced with the real title. The first author is **Yifan** Wang, not "X." The full author list (Wang, Azad, Zafar, Gul) replaces "and others". Added the DOI. Crossref gives volume 33 and article 101714, matching TASK2. The abstract confirms the paper applies SHAP and LIME. |
| 7 | `udurume2026shap` | Enhancing IoT network security with explainable DL-based IDS (Sci. Rep., 2026) | 10.1038/s41598-025-34334-3 | https://api.crossref.org/works/10.1038/s41598-025-34334-3 ; https://www.nature.com/articles/s41598-025-34334-3 | **CORRECTED:** placeholder title replaced with the real title. The first author is **Miracle** Udurume, not "J."; full names are Vladimir Shakhov and Insoo Koo. The DOI in TASK2 resolves to this paper, and the abstract matches (SHAP with a 1D-CNN on UNSW-NB15 and WUSTL-IIoT-2021). **Volume and article number are NOT VERIFIABLE yet:** the paper was published online on 16 July 2026, and neither Crossref nor nature.com lists a volume or article number. Add them before submission. |
| 8 | `lundberg2017unified` | A Unified Approach to Interpreting Model Predictions (NeurIPS 2017) | none (NeurIPS assigns no DOIs) | https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html (and its `-Bibtex.bib`) | **VERIFIED** title, authors, venue and year. Added volume 30, publisher and URL. **Pages 4765–4774 are NOT VERIFIABLE:** the official NeurIPS record lists no page numbers, and DBLP, the usual source for this range, was unreachable. The pages were left as they were; delete them if no one can confirm them. |
| 9 | `ribeiro2016why` | "Why Should I Trust You?" (KDD 2016, pp. 1135–1144) | 10.1145/2939672.2939778 | https://api.crossref.org/works/10.1145/2939672.2939778 | **CORRECTED (formatting):** the title used straight quotes and a lowercase "i", which would print as "i". It now uses LaTeX quotes, puts the colon before the subtitle as ACM does, and protects `{Why}` and `{I}`. Added DOI. Authors, venue, pages and year were correct. |
| 10 | `chen2016xgboost` | XGBoost (KDD 2016, pp. 785–794) | 10.1145/2939672.2939785 | https://api.crossref.org/works/10.1145/2939672.2939785 | **CORRECTED (formatting):** "Xgboost" is now `{XGBoost}` so it prints correctly. Fixed booktitle capitalisation and added DOI. Authors, venue, pages and year were correct. |
| 11 | `cho2014learning` | RNN Encoder–Decoder / GRU (EMNLP 2014, pp. 1724–1734) | 10.3115/v1/D14-1179 | https://api.crossref.org/works/10.3115/v1/D14-1179 ; https://aclanthology.org/D14-1179.bib | **CORRECTED:** this was cited as an arXiv preprint (arXiv:1406.1078). It is now the peer-reviewed EMNLP 2014 paper (`@inproceedings`; the key is unchanged), with pages 1724–1734, location Doha, ACL as publisher, and the DOI. The title now uses "Encoder–Decoder" with an en dash, as the ACL Anthology does, and protects `{RNN}`. The author list was already correct. |
| 12 | `akiba2019optuna` | Optuna (KDD 2019, pp. 2623–2631) | 10.1145/3292500.3330701 | https://api.crossref.org/works/10.1145/3292500.3330701 | **VERIFIED:** all existing fields were correct. Added DOI and protected `{Optuna}`. |
| 13 | `arp2022dos` | Dos and Don'ts of ML in Computer Security (USENIX Security 2022, pp. 3971–3988) | none (USENIX assigns no DOIs) | https://www.usenix.org/conference/usenixsecurity22/presentation/arp | **VERIFIED:** title, all eight authors in order, venue, pages and year match the USENIX record. Added publisher, ISBN 978-1-939133-31-1 and URL. |
| 14 | `engelen2021trouble` | Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study (IEEE SPW 2021, pp. 7–12) | 10.1109/SPW53761.2021.00009 | https://api.crossref.org/works/10.1109/SPW53761.2021.00009 | **CORRECTED:** the title was wrong ("Trouble with the benchmark: CICIDS2017 case study") and the pages were wrong (200–209 instead of **7–12**). Author initials are replaced with full names (Gints Engelen, Vera Rimmer, Wouter Joosen). Added DOI. |
| 15 | `kapoor2023leakage` | Leakage and the reproducibility crisis in ML-based science (Patterns 4(9), 100804, 2023) | 10.1016/j.patter.2023.100804 | https://api.crossref.org/works/10.1016/j.patter.2023.100804 | **VERIFIED:** all existing fields were correct. Added article number 100804 and DOI. |
| 16 | `geirhos2020shortcut` | Shortcut learning in deep neural networks (Nat. Mach. Intell. 2(11), 665–673, 2020) | 10.1038/s42256-020-00257-z | https://api.crossref.org/works/10.1038/s42256-020-00257-z | **VERIFIED:** all existing fields were correct. Added DOI; "Felix A" is now "Felix A." |

## Summary

- **16 entries.** All 16 references in TASK2 §5 were already in the .bib, so none were added.
- **Verified unchanged (except added DOIs or URLs):** 5 (`akiba2019optuna`, `arp2022dos`, `kapoor2023leakage`, `geirhos2020shortcut`, `lundberg2017unified`). Lundberg's page range could not be verified.
- **Corrected:** 11. Four of the five XAI-for-IDS papers had placeholder titles and wrong author initials. Engelen had the wrong title and pages. Ferrag had a misspelled co-author name. Cho was cited as an arXiv preprint instead of the EMNLP paper. Neto and Moustafa were incomplete. Ribeiro and Chen were corrected for formatting only.
- **Fields not verifiable:** 2. The page range of `lundberg2017unified`, and the volume and article number of `udurume2026shap`, which have not been assigned yet.
- **DOIs given in TASK2:** all three (Munilla, Sharma, Udurume) resolve to the intended papers. The Wang reference (Internet of Things 33, 101714) matches DOI 10.1016/j.iot.2025.101714.

## Still to do before submission

1. Someone on the team opens and reads each cited paper (the team rule) and initials it here.
2. Add the volume and article number for `udurume2026shap` once Scientific Reports assigns them.
3. Confirm or delete the `pages` of `lundberg2017unified`.
4. Cite `moustafa2015unsw` only if the UNSW-NB15 experiment (B4) stays in the paper. If it is not cited, BibTeX leaves it out automatically.
