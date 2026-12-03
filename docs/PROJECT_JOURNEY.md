# Project Development Journey (Chronological Evolution)

This document traces the complete scientific and engineering evolution of **IoT-IDS** from initial conception to the final unified sequence-and-flow system, reconstructed directly from Git history (`abc913f` → `1394540`), `results/experiment_registry.csv`, `results/audit/`, and `results/paper/`.

---

## Stage 1: Problem Identification & Initial Design (Sept 2026)

- **Problem:** IoT devices (sensors, cameras, industrial controllers) face volumetric floods, botnets, and application attacks while lacking the compute to run heavy security appliances. Traditional ML/DL IDS models are either too heavy for edge gateways, opaque black boxes, or evaluated without auditing dataset shortcuts.
- **Goal:** Build an IDS that is **accurate**, **explainable (SHAP)**, and **lightweight**.
- **Initial Choices:** Primary dataset **Edge-IIoTset** (`DNN-EdgeIIoT-dataset.csv`, 2,219,201 packets, 63 columns, binary + 15-class `Attack_type`); hybrid **`CNN_GRU`** combining local `Conv1d` feature extraction with a `GRU` layer (`src/models.py`).
- **Early Foundation (`abc913f`, 2026-09-10, TAPAN-2835):** Built PyArrow streaming ingestion, keyword leakage auditor (`src/audit.py` dropping raw IPs, ports, timestamps, IDs → 49-column `operational` policy), dynamic >100-category payload dropping, stratified 70/15/15 train-only fitting (`src/preprocessing.py`), PyTorch models, Random Forest baselines, and the FastAPI monitoring dashboard (`dashboard/`).

---

## Stage 2: Initial Models & The Suspicious 100% Accuracy (`4cb541b`, Sept 15)

All initial binary models (`E01` Random Forest, `E03` 1D-CNN, `E04` GRU, `E05` CNN-GRU) scored **100.00% accuracy and 1.0000 Macro-F1** (0 false positives, 0 false negatives), while 15-class models scored `0.8813` (RF, **1.59 GB** model file) and `0.6445–0.7036` (DL).

Instead of accepting a perfect score, we treated it as a red flag for data leakage. Two early engineering flaws also surfaced:
1. **Unintended Schema Mismatch in SHAP (`run_shap_fix.py`):** Running binary SHAP while `data/processed/` held 91-column multiclass parquets caused `CNN1D` and `CNN_GRU` (`90 // 2 == 91 // 2 == 45`) to silently explain the wrong features.
2. **Undertrained / Smoke-Test Comparisons (`37384b9`, Oct 1):** Phase-2 multiclass loss runs (`E03_*`) ran only 5 epochs (`EPOCHS = 5`), falsely suggesting Focal Loss (0.408) beat Cross-Entropy (0.263), and `E02_*` `no_mqtt` baselines were 1-epoch smoke tests (`0.10–0.24` Macro-F1).

---

## Stage 3: Leakage Investigation — From MQTT Hypothesis to `"0"` vs `"0.0"` (`cf27aaf`, Oct 2)

1. **False Lead (E05 MQTT Ablation):** Early SHAP plots highlighted `mqtt.topic`, and an initial 500k-row audit showed 100% of MQTT rows were Normal. However, dropping all `mqtt.*` features (`E05_cnn_gru_no_mqtt`) **still gave 100.00% accuracy**—models immediately pivoted to `dns.qry.name.len`.
2. **True Root Cause (`audit_shortcuts.py --raw` → `results/audit/empty_token_audit.csv`):** Edge-IIoTset serializes empty string protocol fields as **`"0"`** in Normal captures and **`"0.0"`** in Attack captures (reversed for HTTP columns in web attacks):
   - `dns.qry.name.len`: **1,613,798** Normal rows use `"0"` (`"0.0"` = 0); **603,331** Attack rows use `"0.0"` (`"0"` = 0) — **zero overlap**.
   - Same pattern in `mqtt.topic`, `mqtt.protoname`, `mqtt.conack.flags`, and `mqtt.msg`.
   - One-hot encoding turned `"0"` and `"0.0"` into distinct columns; earlier SHAP name-cleaning (`_clean_name`) stripped `_0`/`_0.0`, disguising both as `"mqtt.topic"`.

---

## Stage 4: Strict Preprocessing, Clean Baselines & Detection Ceiling (`cf27aaf` → `705fd63`, Oct 2–3)

1. **Numeric Token Canonicalization (`CANONICALIZE_NUMERIC_TOKENS = True`):** Merging `"0"` and `"0.0"` collapsed 90 features to 83 (`C01–C06`). Binary Macro-F1 fell from `1.000` to **0.9599** (XGBoost) and **0.8795** (CNN-GRU), while multiclass fell to **0.8233 / 0.4225**.
2. **Per-Packet Capture Identifiers (`strict` policy):** Automatic decision-stump scanning (`audit_shortcuts.py --processed`) immediately flagged `tcp.seq` (0.72 balanced accuracy). Dropping 7 packet/capture identifiers (`tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, `icmp.seq_le`, `udp.stream`) dropped XGBoost multiclass from 0.8233 to **0.4294**, proving clean multiclass models had been tracking capture files.
3. **Removing MQTT Composition Bias (`strict_no_mqtt`, 51 features):** Because every MQTT packet in Edge-IIoTset is Normal, removing `mqtt.*` verified binary scores did not depend on it (`0.8579` → `0.8575` CNN-GRU; `0.8694` → `0.8679` XGBoost).
4. **Empirical Detection Ceiling (`audit_ceiling.py`):** Hashing all 1.55M training rows revealed only **11,122 distinct feature vectors** (`99.47%` of test rows match a training vector). **31.91%** of test attack packets (mainly background traffic in file-level-labelled web/application captures) share identical features with mostly-Normal rows, capping an oracle lookup table at **67.46%** detection (`0.53%` FPR).
5. **Pipeline Safeguards:** Added SHA-1 data fingerprints (`data/processed/metadata.json`) enforced by both training and SHAP, streaming PyArrow loading (~3.4 GB peak RAM), GPU-resident training (`~8 s/epoch`), GPU XGBoost (`QuantileDMatrix`), `run_queue.py`, and `watch_dashboard.py`.

---

## Stage 5: Tuning, Ablation, Loss Study, XAI Fidelity & Edge Benchmarking (`9c61cbe` → `8eb7e12`)

- **Optuna Tuning (`run_tune_cnn_gru.py`, 20 trials, 3 seeds):** Improved CNN-GRU only from `0.8575` (`N02`) to **`0.8584`** (`F_s42`, 3-seed mean `0.8583 ± 0.0001`), confirming the ceiling is data-limited.
- **Architecture Ablation (`run_final_studies.py`, 3 seeds):** `MLP` (**0.8584**, 24 KB), `1D-CNN` (**0.8582**), `GRU` (**0.8582**), and `CNN-GRU` (**0.8583**) all tied—proving honestly that on single-packet vectors without a temporal axis, the hybrid adds no accuracy over an MLP.
- **Multiclass Loss Study (3 seeds, 15 epochs):** Raw inverse-frequency weights collapsed (`C05` = `0.0156`), whereas **square-root class weights** reached **0.337 ± 0.033**, beating Focal Loss (**0.253 ± 0.008**) and Cross-Entropy (**0.238 ± 0.020**).
- **Retraining-Based SHAP Fidelity:** Removing top-5 SHAP features dropped Macro-F1 **0.8584 → 0.6049** (`−0.2535`) vs **0.0001 ± 0.0001** across 20 random draws (`B5`). Follow-up studies showed inference-time zeroing (`B2`) exaggerates drops (`0.620`) and global LIME (`B7`) fails fidelity (`−0.0001`).
- **Quantization & Pinned CPU Benchmarking:** FP16 halved model size (`314.7 KB → 159.5 KB`) with zero loss; INT8 on GRU+Linear dropped F1 to `0.7816`. Pinning threads to single P/E cores (`B10`) resolved earlier 5× unpinned variance (`0.87 ms` P-core CNN-GRU vs `0.04 ms` Decision Tree).
- **Dashboard Live Demo (`8eb7e12`):** Added `/api/predict` serving held-out test packets with live SHAP attributions.

---

## Stage 6: Second Dataset Validation — CICIoT2023 (`f80851c`, `7150eeb`)

To test whether flow-level timing features solve the single-packet bottleneck, we applied the identical audit pipeline to **CICIoT2023** (`src/ciciot.py`, 1.41M stratified sample from 46.8M rows, **87,418** exact duplicates removed before splitting):
- Discovered and removed a hidden **`packet_count` window-size shortcut** (`10` in ≥99.9% of Benign/Recon vs `100` in ≥99.4% of DDoS/DoS/Mirai) plus `total_sum`, converting flag counts into fractions (`strict` policy, 36 features).
- **Verified Results (`CS01–CS05`):** Binary XGBoost **0.9165** / CNN-GRU **0.8899**; 8-category XGBoost **0.7523** / CNN-GRU **0.6751** (`0.669 ± 0.005` over 3 seeds). SHAP ranked `rate` among top features.

---

## Stage 7: Paper Replication, Claims Audit & Final `UnifiedCNNGRU` (`26511b5`, `1394540`, Oct 16–18)

1. **Paper Validation (`26511b5`, Oct 16):** Replaced earlier placeholder B1–B11 scripts with real GPU implementations (`experiments/b1_*`–`b11_*`), including Ferrag replication (`B1`: 100% raw → 0.858/0.868 strict no-dedup), Munilla raw audit (`B3`: 1.000 with 8/10 shortcuts), UNSW-NB15 (`B4`), event-level alerting (`B9`: 16/16 sessions, median 8.9 s, 17 FA/h), and adversarial FGSM/PGD (`B11`). `experiments/verify_claims.py` verified **13/13** claims (`claims_check.md`), correcting 4 precision/measurement errors (`A7, A10, A11, A12`).
2. **Unified Sequence + Flow `UnifiedCNNGRU` — Stage B v1 (`1394540`, Oct 18), superseded by v2 below:**
   - Solved the two remaining structural gaps: gave the Edge-IIoTset GRU real **10-packet consecutive windows** (40 behavioral fields + relative `iat` + 53 summary features) and unified Edge-IIoTset + CICIoT2023 into **one 20-class network** trained with 5-fold out-of-fold XGBoost distillation (`α=0.8`).
   - Excluded `DDoS_UDP` and `MITM` after discovering a third Edge-IIoTset defect (column-shifted CSV rows with IP addresses in `frame.time`).
   - **3-Seed Test Results (v1):** Edge-IIoTset **0.9982** binary / **0.9953** 13-class (**0.9797 / 0.9695** on chronological time-ordered split); CICIoT2023 **0.9030 / 0.7317**; **1.5 MB (FP16)**, **0.71 ms** per 10-packet window (pinned P-core), and verified retraining SHAP fidelity (`−0.180` fine F1 vs `−0.003` worst random).
3. **Stage B v2 — the final model (Nov 3–14):**
   - **Recovered `DDoS_UDP` + `MITM`:** only their `frame.time` field was corrupt (not the whole row), so their windows are rebuilt in capture row order with timing imputed by sampling real windows (no capture-identifying shortcut). Both now reach F1 **1.000**, taking the label space to **22 classes**.
   - **Dropped distillation for focal loss:** replaced the XGBoost out-of-fold teacher with class-weighted **focal loss (γ=2)**, keeping the model **pure deep learning** (XGBoost remains only a reference baseline).
   - **3-Seed Test Results:** Edge-IIoTset **0.9973** binary / **0.9931** 15-class (**0.9819 / 0.9707** chronological); CICIoT2023 **0.8968 / 0.7164**; **1.55 MB (FP16)**; retraining SHAP fidelity **−0.1666** fine F1 vs **−0.0002** mean random. XGBoost reference: Edge 0.999 / 0.995, CICIoT2023 0.915 / 0.757.

---

## Evidence-Based Git Contribution Summary

From `git log --all` (34 commits across `fix/empty-token-leakage`, `main`, and `fix/remove-placeholder-results`; 20 commits by `TAPAN-2835`, 14 by `Anish`):
- **`TAPAN-2835`:** Initial codebase & E01–E08 pipeline foundation (`abc913f`), Phase 2 leakage/ablation scripts and mentor/research docs (`37384b9`), `main` edits (`d7e2070`), and placeholder-removal/BibTeX/dedup fixes (`c65a7db`..`a8ae480`).
- **`Anish`:** Phase 3–4 completion & SHAP fix (`4cb541b`), study/presentation guides (`4777f60`), `"0"`/`"0.0"` leakage fix, PyArrow streaming, `strict_no_mqtt`, Optuna/ablation/fidelity/edge/CICIoT2023 pipelines (`cf27aaf`..`a6c0f9a`), live SHAP dashboard demo (`8eb7e12`), real GPU `B1–B11` + `A1–A13` + `paper/main.tex` (`26511b5`), and final `UnifiedCNNGRU` (`1394540`).
- **Uncommitted Local Presentation Assets:** `Explainable-Lightweight-Hybrid-CNN-GRU-Intrusion-Detection-System-for-IoT-Networks.pptx` and `docs/presentation/`.
