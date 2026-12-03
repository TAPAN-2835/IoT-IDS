# Gamma AI Prompt for Final-Year Presentation

**Instructions for Gamma:**
Please generate a 10-slide presentation based exactly on the content below. 
- **Audience:** Faculty and evaluation panel for a B.Tech ICT Final-Year Project at Pandit Deendayal Energy University (PDEU).
- **Tone:** Academic, rigorously honest, clear, and professional.
- **Structure:** Exactly 9 main slides plus 1 References slide (10 slides total).
- **Visuals:** Use minimal text per slide. Use tables and diagrams where specified. 
- **Citations:** Use numbered citations [1]-[n] corresponding to the final references slide.
- **Notes:** Include the provided speaker notes for each slide (aiming for 60-90 seconds per slide).

---

## Slide 1: Title Slide
**Title:** Explainable, Lightweight Hybrid CNN-GRU Intrusion Detection System for IoT Networks
**Subtitle:** Final-Year B.Tech Project
**Presenters:** Anish Patel (23BIT144) and Tapan Patel (23BIT158)
**Guide:** Dr. Devlina Adhikari Ma'am
**Institute:** Pandit Deendayal Energy University (PDEU), Information and Communication Technology (ICT)
**Speaker Notes:** Welcome the panel. Introduce the project title, team members, and guide. State that the project addresses the need for a realistic, rigorously audited, and deployable intrusion detection system for IoT networks.

## Slide 2: Introduction and Motivation
**Title:** Introduction and Motivation
**Content:**
- **The Context:** IoT devices are vulnerable to attacks but lack the computing power for heavy security software.
- **The Goal:** Build an Intrusion Detection System (IDS) that is accurate, lightweight, and explainable.
- **The Problem with Prior Work:** Existing papers [1-5] report near-perfect accuracy (97-100%). However, our research reveals that these scores often rely on hidden dataset shortcuts (e.g., formatting artifacts like "0" vs "0.0") rather than true attack behavior.
- **Our Philosophy:** "Better" means more rigorous, honest, explainable, and deployable—not just achieving a higher, artificial accuracy score.
**Speaker Notes:** We need IoT security, but current research is chasing 100% accuracy using flawed data. For example, empty fields in Normal traffic are written as "0" but as "0.0" in Attack traffic. A model learning this is just reading formatting, not detecting attacks. We wanted to build an IDS that is actually honest and deployable.

## Slide 3: Objectives
**Title:** Objectives
**Content:**
1. **Audit:** Detect and remove hidden dataset shortcuts in IoT intrusion datasets (Edge-IIoTset, CICIoT2023).
2. **Ceiling:** Measure the honest performance feasibility ceiling on cleaned data.
3. **Fidelity:** Prove that our explainable AI (SHAP) is faithful to the model by physically removing features and retraining.
4. **Deployability:** Benchmark the model size and latency for real-world Edge IoT gateways.
**Speaker Notes:** Our four main goals were: audit the data to remove leaks, find out what the maximum honest accuracy actually is, prove our explanations are mathematically faithful, and ensure the model is small enough for an IoT gateway.

## Slide 4: Literature Survey
**Title:** Literature Survey
**Suggested Visual:** Table
**Content:**
| Authors (Year) | Dataset | Method | Reported Result | Limitation |
|---|---|---|---|---|
| Ferrag et al., 2022 [1] | Edge-IIoTset | DNN | 99.99% (Binary) | Unaudited dataset shortcuts (empty fields) |
| Munilla & Khammas, 2026 [2] | Edge-IIoT, etc. | XAI IDS | Not reported | Explanations never validated by removing features |
| Sharma et al., 2025 [3] | BoT-IoT, etc. | Self-attention XAI | 97.9–99.6% | Accuracy reported without a feasibility ceiling |
| Wang et al., 2025 [4] | UNSW-NB15, etc. | SHAP+LIME | up to 99.8% | Explanations never validated by removing features |
| Udurume et al., 2026 [5] | UNSW-NB15, etc. | SHAP 1D-CNN | 97.5% F1 | No edge-size/latency reporting |
**Speaker Notes:** We reviewed five key papers. Ferrag introduced the dataset and reported 99.99% accuracy but didn't audit for shortcuts. Munilla and Wang applied XAI but never validated if the model actually relies on those explanations. None of them reported a feasibility ceiling or edge hardware benchmarks. (Upload and reference results/figures/fig4_datasets.png if helpful).

## Slide 5: Research Gaps
**Title:** Research Gaps and Required Improvements
**Content:**
- **Unaudited Dataset Shortcuts:** High accuracy relies on data artifacts, not behavior (e.g., [1], [3], [4] did no shortcut checks).
- **Unvalidated Explanations:** Papers show SHAP/LIME plots but don't prove the model depends on those features via removal and retraining (e.g., [2], [4]).
- **Missing Feasibility Ceilings:** Assuming 100% accuracy is possible, even when attack packets are mathematically identical to normal ones [1, 3, 4, 5].
- **Lack of Edge Metrics:** Proposed IoT models lack hardware size/latency benchmarks [5].
**Speaker Notes:** The gaps map directly to our survey. High accuracy is meaningless if it comes from data leaks. Explanations are just pretty pictures unless you prove the model breaks when you remove those features. And finally, you cannot claim a model is for IoT if you don't benchmark its size and speed on a CPU.

## Slide 6: Proposed Methodology
**Title:** Proposed Methodology
**Suggested Visual:** Pipeline Diagram
**Content:**
- **Pipeline:** Raw Data → Leakage Audit → Strict Feature Policy (e.g., Strict-No-MQTT) → Train-only Preprocessing → Model Training (CNN-GRU & XGBoost) → SHAP + Fidelity Test → Edge Benchmark.
- **Datasets Used:** Edge-IIoTset (Primary) and CICIoT2023 (Secondary).
- **Tasks:** Binary (Normal vs. Attack) and Multiclass classification.
**Speaker Notes:** Our pipeline starts with a rigorous leakage audit to remove identifiers and shortcuts. We apply a strict feature policy. We train our CNN-GRU and an XGBoost baseline, extract SHAP explanations, run our fidelity test, and finally benchmark for the Edge.

## Slide 7: Work Done
**Title:** Work Done
**Content:**
- **Audited Shortcuts:** Found and removed the "0" vs "0.0" artifact in Edge-IIoTset and a window-size shortcut in CICIoT2023.
- **Replicated Ferrag [1] (B1):** Achieved 1.0 leaky accuracy. One column alone gave 100%. *(Note: Ferrag drops 309,530 of 2,219,201 rows after dropping identifiers; our clean pipeline does not deduplicate, so scores are not directly comparable).*
- **Tested Munilla [2] (B3):** Achieved 0.995 Macro-F1 on raw features. 7 of the top 10 features were dataset shortcuts, with only 11.1% overlap with our clean model's features.
**Speaker Notes:** We implemented tests for the gaps. We replicated Ferrag and proved the 100% score comes from leaks. Note that Ferrag deduplicated rows after dropping identifiers, dropping over 300,000 rows, making their test set different from ours. We also tested Munilla's raw feature approach and found that 7 of their top 10 features were dataset shortcuts.

## Slide 8: Results Obtained
**Title:** Results Obtained
**Suggested Visual:** Use fig1_fake_vs_honest.png, fig2_shap_fidelity.png, and fig5_detection_ceiling.png
**Content:**
- **Honest Baseline:** CNN-GRU achieves 0.858 Macro-F1 (Binary) on strictly cleaned Edge-IIoTset.
- **Empirical Ceiling:** CNN-GRU hits the empirical ceiling, as 31.9% of attack packets are indistinguishable from Normal packets.
- **SHAP Fidelity (Proof):** Retraining without the top-5 SHAP features drops Macro-F1 from 0.8584029238444397 to 0.6049053658279978. Removing 5 random features has negligible effect (0.8583513456958889).
- **Edge Benchmark:** CNN-GRU (FP16) is 159 KB; XGBoost is 492 KB.
**Speaker Notes:** On clean data, the honest score drops to 0.858. But we proved this is the ceiling, because 31.9% of attacks look exactly like normal traffic. Our SHAP fidelity is mathematically proven: removing the top 5 features crashes the score from 0.858 to 0.604, while removing random features does nothing. Finally, our FP16 CNN-GRU fits in just 159 KB, much smaller than XGBoost.

## Slide 9: Conclusion and Future Work
**Title:** Conclusion and Future Work
**Content:**
- **Conclusion:** Near-perfect accuracy in IoT IDS often indicates data leakage. Rigorous auditing, empirical ceilings, and fidelity testing are essential for trustworthy security research.
- **Future Work:** 
  - Live deployment and hardware test on a Raspberry-Pi-class device.
  - Adding sequence and flow-level modeling for the GRU to capture timing behavior over multiple packets.
**Speaker Notes:** To conclude, we cannot trust 100% accuracy in IDS without an audit. Honest evaluation is the only way forward. For future work, we plan to test this live on a Raspberry Pi and upgrade the GRU to process sequences of packets rather than individual rows.

## Slide 10: References
**Title:** References
**Content:**
[1] Ferrag, Mohamed Amine, et al. "Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning." IEEE Access 10 (2022): 40281-40306.
[2] Munilla, Jorge and Khammas, Rana M. "Evaluation of Explainable Artificial Intelligence in IoT Intrusion Detection Systems Under D eepFool Adversarial Conditions." Sensors (2026).
[3] Sharma, Kanta Prasad and others [VERIFY: full authors]. "Interpretable intrusion detection for IoT environments using a self-attention-based explainable AI framework." Scientific Reports (2025).
[4] Wang, Yifan, et al. "Enhancing AI transparency in IoT intrusion detection using explainable AI techniques." Internet of Things 33 (2025): 101714.
[5] Udurume, Miracle, Vladimir Shakhov, and Insoo Koo. "Enhancing IoT network security with explainable deep learning-based intrusion detection systems." Scientific Reports (2026).
[6] Neto, E. C. P. and others [VERIFY: full authors]. "CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment." Sensors (2023).
**Speaker Notes:** These are the primary references used to evaluate and replicate existing state-of-the-art approaches. Note that Sharma et al. and Neto et al. are currently lacking full author listings in our database.
