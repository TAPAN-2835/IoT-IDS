# Presentation Source Notes

This file maps every exact number used in the Gamma prompt (`gamma_prompt.md`) to its source file and location, as per the strict honesty rules.

## Numbers Mapping

| Number in Presentation | Slide | Exact Source File | Source Context / Line |
|---|---|---|---|
| **99.99% (Binary)** | Slide 4 | `docs/FINAL_RESULTS.md` | Section 6 Table (Ferrag 2022 row) |
| **97.9–99.6%** | Slide 4 | `docs/FINAL_RESULTS.md` | Section 6 Table (Sharma 2025 row) |
| **up to 99.8%** | Slide 4 | `docs/FINAL_RESULTS.md` | Section 6 Table (Wang 2025 row) |
| **97.5% F1** | Slide 4 | `docs/FINAL_RESULTS.md` | Section 6 Table (Udurume 2026 row) |
| **1.0** (leaky accuracy) | Slide 7 | `docs/FINAL_RESULTS.md` | Section 4 Table ("Original pipeline (leaky)") |
| **309,530** (dropped rows) | Slide 7 | `results/paper/dedup_counts.json` | Computed: `raw_count` (2,219,201) - `b1_count` (1,909,671) = 309,530 |
| **2,219,201** (raw rows) | Slide 7 | `results/paper/dedup_counts.json` | `"raw_count": 2219201` |
| **1,909,671** (b1 rows) | Slide 7 | `results/paper/dedup_counts.json` | `"b1_count": 1909671` |
| **0.995** (Macro-F1) | Slide 7 | `docs/FINAL_RESULTS.md` | Section 10 (B3 Munilla & Khammas 2026) |
| **7 out of 10** (features) | Slide 7 | `docs/FINAL_RESULTS.md` | Section 10 (B3 Munilla & Khammas 2026) |
| **11.1%** (overlap) | Slide 7 | `docs/FINAL_RESULTS.md` | Section 10 (B3 Munilla & Khammas 2026) |
| **0.858** (Macro-F1) | Slide 8 | `docs/FINAL_RESULTS.md` | Section 4 Table (CNN-GRU tuned) |
| **31.9%** (empirical ceiling) | Slide 8 | `docs/FINAL_RESULTS.md` | Section 4 "Why the score stops at ~0.86..." |
| **0.8584029238444397** | Slide 8 | `results/shap_fidelity.json` | `"baseline_macro_f1": 0.8584029238444397` |
| **0.6049053658279978** | Slide 8 | `results/shap_fidelity.json` | `"FID_drop_top5_shap": { "macro_f1": 0.6049053658279978 }` |
| **0.8583513456958889** | Slide 8 | `results/shap_fidelity.json` | `"FID_drop_random5": { "macro_f1": 0.8583513456958889 }` |
| **159 KB** | Slide 8 | `docs/FINAL_RESULTS.md` | Section 4 Table "Edge deployment" (CNN-GRU FP16 weights) |
| **492 KB** | Slide 8 | `docs/FINAL_RESULTS.md` | Section 4 Table "Edge deployment" (XGBoost) |

---

## List of [VERIFY] Items and Unconfirmed Details

1. **[Guide name]** (Slide 1): The name of the project guide/mentor was not found in `MENTOR_DEEP_DIVE_PROJECT_STATUS.md`, `README.md`, `CITATION.cff`, or `paper/main.tex`. It has been left as a placeholder to be filled in manually.
2. **[VERIFY: full authors] for Sharma et al. 2025** (Slide 10): The full author list for Sharma et al. could not be located in the provided references or research reports (kept as "and others" per `references.bib`).
3. **[VERIFY: full authors] for Neto et al. 2023** (Slide 10): The full author list for Neto et al. could not be located in the repository files (kept as "and others" per `references.bib`).
