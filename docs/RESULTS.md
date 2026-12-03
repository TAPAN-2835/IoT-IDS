# Verified Experimental Results & Comparisons

All numbers below come directly from saved files in `results/experiment_registry.csv`, `results/audit/`, `results/shap_fidelity.json`, `results/edge_benchmark.json`, `results/operating_points.csv`, and `results/paper/`.

---

## 1. Original (Leaky) vs. Cleaned Edge-IIoTset Results

| Stage / Policy | ID | Model | Accuracy | Precision | Recall | Macro-F1 | FPR |
|---|---|---|---|---|---|---|---|
| **Original Leaky (`operational`, no fix)** | `E01_random_forest_binary` | Random Forest | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 0.0000 |
| **Original Leaky (`operational`, no fix)** | `E05_cnn_gru_binary` | CNN-GRU | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 0.0000 |
| **Leaky (`no_mqtt`, no `"0"`/`"0.0"` fix)** | `E05_cnn_gru_no_mqtt` | CNN-GRU | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 0.0000 |
| **Canonicalized (`operational`, 83 feat)** | `C01_xgb_binary_clean` | XGBoost (GPU) | 0.9694 | 0.9991 | 0.8882 | **0.9599** | 0.0003 |
| **Canonicalized (`operational`, 83 feat)** | `C02_cnn_gru_binary_clean` | CNN-GRU | 0.9147 | 0.9973 | 0.6882 | **0.8795** | 0.0007 |
| **Strict (no packet IDs, 58 feat)** | `S01_xgb_binary_strict` | XGBoost (GPU) | 0.9073 | 0.9745 | 0.6770 | **0.8694** | 0.0066 |
| **Strict (no packet IDs, 58 feat)** | `S02_cnn_gru_binary_strict` | CNN-GRU | 0.9002 | 0.9709 | 0.6525 | **0.8579** | 0.0073 |
| **Strict + No MQTT (51 feat, Final Pkt)** | `N01_xgb_binary_strict_nomqtt` | XGBoost (GPU) | 0.9065 | 0.9753 | 0.6732 | **0.8679** | 0.0064 |
| **Strict + No MQTT (51 feat, Final Pkt)** | `F_strict_no_mqtt_binary_best_s42` | CNN-GRU (tuned) | **0.9005** | **0.9717** | **0.6531** | **0.8584** | **0.0071** |

- **Why single-packet detection stops at ~0.86 (`results/audit/detection_ceiling.json`):** 1,553,440 training rows reduce to **11,122** distinct patterns; **31.91%** of test attack packets match mostly-Normal patterns (94.0% from the 8 application-layer attack captures due to file-level labeling). Even an oracle lookup table detects only **67.46%** of attacks (`0.53%` FPR).
- **Optuna Tuning:** 20 trials (`best_val = 0.8596`) yielded test Macro-F1 `0.8584` (`0.8583 ± 0.0001` across seeds `42, 7, 2024`), practically identical to untuned `N02` (`0.8575`).

---

## 2. Single-Packet Ablation & Multiclass Loss Study (Edge-IIoTset)

### Binary Architecture Ablation (`strict_no_mqtt`, 3 seeds)
| Model | Macro-F1 (Mean ± SD) | Accuracy (s42) | FPR (s42) | Params | Size |
|---|---|---|---|---|---|
| **XGBoost (GPU)** (`N01`, s42) | **0.8679** | 90.65% | 0.64% | 226 trees | 492.0 KB |
| **MLP** (`A_mlp_s*`) | **0.8584 ± 0.0001** | 90.05% | 0.70% | 5,441 | **24.0 KB** |
| **CNN-GRU (tuned)** (`F_*`) | **0.8583 ± 0.0001** | 90.05% | 0.71% | 79,169 | 314.7 KB (159.5 KB FP16) |
| **1D-CNN** (`A_cnn1d_s*`) | **0.8582 ± 0.0002** | 90.01% | 0.78% | 25,857 | 103.3 KB |
| **GRU** (`A_gru_s*`) | **0.8582 ± 0.0001** | 90.05% | 0.69% | 24,577 | 96.7 KB |

### Multiclass (`Attack_type`, 15 classes, `strict` vs `operational`)
- **Leaky (`E08`):** `0.6445` Macro-F1; **Canonicalized (`C03` XGB / `C04` CNN-GRU):** `0.8233` / `0.4225`.
- **Strict (`S03` XGB / `S04` CNN-GRU CE):** **`0.4294`** / `0.2268`.
- **3-Seed Loss Study (`L_strict_*`, 15 epochs):** **Sqrt class weights `0.3367 ± 0.0331`** > Focal ($\gamma=2$) `0.2535 ± 0.0080` > Cross-Entropy `0.2382 ± 0.0199` (reversing the 5-epoch `E03` claim). Raw inverse-frequency weights (`C05`) collapsed at `0.0156`.

---

## 3. Explainability & Feature-Ablation Results

### Single-Packet CNN-GRU (`shap_fidelity.json`, `fidelity_methods.json`, `B2`, `B6`, `B7`)
- **Top-5 SHAP:** `tcp.flags`, `tcp.connection.rst`, `tcp.flags.ack`, `tcp.len`, `tcp.connection.fin`.
- **Retraining Fidelity (drop from `0.8584`):**
  - Permutation top-5: **`0.5447` (−0.3137)**
  - **SHAP top-5:** **`0.6049` (−0.2535)**
  - XGBoost gain top-5: `0.7457` (−0.1127)
  - **LIME global top-5:** **`0.8583` (−0.0001)** — fails fidelity (picks rare one-hot tokens)
  - 20 random 5-feature draws: `0.8583 ± 0.0001` (max drop `0.0005`); 10 random numeric draws: max `0.0013`
- **Zeroing at Inference (`B2`):** Overstates drops (`0.328` at mean, `0.620` at min), assigns up to `0.066` drop to random features, and correlates weakly with retraining (`Spearman ρ = 0.34–0.37`).
- **Stability (`B6`):** 3-seed top-10 SHAP Jaccard `0.77 ± 0.09` (`ρ = 0.995 ± 0.001`); bootstrap Jaccard `0.93 ± 0.09`; vs XGBoost TreeSHAP `ρ = 0.69`.

### Final `UnifiedCNNGRU` Fidelity (`unified_cnn_gru_fidelity.json`)
Both teacher and student retrained without the removed features:
- **Edge-IIoTset (13 types):** Removing top-5 SHAP (`flag_psh`, `tcp_len`, `iat`, `is_icmp`, `conn_syn`) drops fine Macro-F1 by **−0.1798** (binary **−0.1424**) vs **−0.0015** mean / **−0.0032** worst across 3 random draws (>50× margin).
- **CICIoT2023 (8 categories):** Removing top-5 SHAP (`max_packet_size`, `std_packet_size`, `packet_size_variance`, `mean_packet_size`, `header_length`) drops fine Macro-F1 by **−0.0376** vs **−0.022** worst random (1.7× margin).

---

## 4. Edge Quantization & Pinned CPU Pareto (`pareto.csv`, `edge_benchmark.json`)

| Setting / Model | Precision | Macro-F1 | Size | P-Core p50 | E-Core p50 | Throughput (P-Core) |
|---|---|---|---|---|---|---|
| **Decision Tree (`d=20`)** | FP64 | **0.8720** | 31.6 KB | **0.041 ms** | **0.093 ms** | **8.71M rows/s** |
| **LightGBM (98 trees)** | FP32 | 0.8712 | 675.8 KB | 0.032 ms | 0.078 ms | 230.5k rows/s |
| **XGBoost (`N01`)** | FP32 | 0.8680 | 492.0 KB | 0.139 ms | 0.378 ms | 138.6k rows/s |
| **MLP (`A_mlp_s42`)** | FP32 | 0.8584 | **24.0 KB** | 0.049 ms | 0.167 ms | 3.96M rows/s |
| **CNN-GRU (single-pkt)** | FP32 | 0.8584 | 314.7 KB | 0.877 ms | 2.317 ms | 10.5k rows/s |
| **CNN-GRU (single-pkt)** | **FP16 storage (FP32 run)** | **0.8584** | **159.5 KB** | **0.873 ms** | **2.298 ms** | 10.4k rows/s |
| **CNN-GRU (single-pkt)** | INT8 (GRU+Lin) | **0.7816** | 88.3 KB | — *(13.3 ms unpinned)* | — | — |
| **Stage B `UnifiedCNNGRU`** | **FP16 storage (FP32 run)** | **0.9973 / 0.9931** (Edge) | **1,553.9 KB** (~1.55 MB) | **0.710 ms** (10-pkt) / **0.969 ms** (CIC) | **1.562 ms** / **2.233 ms** | — |

---

## 5. CICIoT2023 & Operating-Point Trade-Offs (`CS01–CS05`, `operating_points.csv`)

| Dataset | Task | Model | Macro-F1 | Accuracy | Det. Rate | FPR | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **CICIoT2023 (`strict`)** | Binary (default 0.5) | XGBoost (`CS01`) | **0.9165** | 92.84% | 93.36% | 8.38% | 0.9787 |
| **CICIoT2023 (`strict`)** | Binary (val thr `0.43`) | CNN-GRU (`CS02`) | **0.8899** | 90.42% | 90.40% | 9.55% | 0.9663 |
| **CICIoT2023 (`strict`)** | Binary (`FPR ≤ 1%`, val thr) | XGBoost / CNN-GRU | 0.8931 / 0.8628 | — | **86.60% / 82.34%** | 1.05% / 1.07% | 0.9787 / 0.9663 |
| **CICIoT2023 (`strict`)** | 8 Categories (3 seeds, `B8`) | XGBoost (`CS03`) | **0.7523 ± 0.0000** | 85.34% | — | — | — |
| **CICIoT2023 (`strict`)** | 8 Categories (3 seeds, `B8`) | CNN-GRU (`CS05`, sqrt) | **0.6690 ± 0.0053** (`0.6751` s42) | 79.67% | — | — | — |

- On Edge-IIoTset (`strict_no_mqtt`), relaxing `FPR ≤ 10%` only raises CNN-GRU detection from `65.32%` (`0.72%` FPR) to `73.30%` (`6.56%` FPR) due to the `31.9%` ambiguous-packet ceiling.

---

## 6. Stage B (Exploratory Sequence Extension): `UnifiedCNNGRU` (v1 vs. v2)

Retained strictly as an **exploratory sequence extension** (precomputed results & archived checkpoints only — not wired into the Live Demo — pending flattened-window `MLP` ablation controls, full dataset Parquets, and reference XGBoost models). Two distinct exploratory snapshots are preserved separately without mixing metrics:

### 6.1 Stage B v1 (Oct 18 — 20 Classes, Distilled `α=0.8`, `DDoS_UDP` & `MITM` Excluded)
Source: `results/paper/unified_cnn_gru*.json`, `results/experiments/U_cnn_gru_seq_s*/config.json`:

| Split / Dataset | Model | Binary Macro-F1 | Binary Acc | Det. Rate / FPR | Fine Macro-F1 | Fine Acc |
|---|---|---|---|---|---|---|
| **Edge-IIoTset (10-pkt, random, 3 seeds)** | **`UnifiedCNNGRU`** | **0.9982 ± 0.0001** | 99.87% | 99.76% / **0.10%** | **0.9953 ± 0.0010** (13 cls) | 99.82% |
| **Edge-IIoTset (10-pkt, random)** | Unified XGBoost | 0.9991 | 99.94% | 99.92% / 0.06% | 0.9921 | 99.86% |
| **Edge-IIoTset (10-pkt, time-ordered, s42)** | **`UnifiedCNNGRU`** | **0.9797** | 98.54% | 99.13% / 1.63% | **0.9695** | 98.45% |
| **Edge-IIoTset (10-pkt, time-ordered)** | Unified XGBoost | 0.9946 | 99.62% | 99.78% / 0.43% | 0.9734 | — |
| **CICIoT2023 (`strict` branch, 3 seeds)** | **`UnifiedCNNGRU`** | **0.9030 ± 0.0007** | 91.75% | 93.35% / 11.95% | **0.7317 ± 0.0019** (8 cls) | 83.17% |
| **CICIoT2023 (`strict` branch)** | Unified XGBoost | 0.9147 | 92.79% | 94.46% / 11.10% | 0.7564 | 84.21% |

- **Per-Class Edge-IIoTset (s42, v1):** Every one of 13 classes ≥ `0.979` F1 (`DDoS_HTTP` `0.980`, `XSS` `0.990`).
- **Per-Class CICIoT2023 (s42, v1):** `Mirai` `0.998`, `DDoS` `0.886`, `Benign` `0.866`, `Spoofing` `0.817`, `DoS` `0.725`, `Recon` `0.690`, `BruteForce` `0.479`, `Web` `0.402`.

### 6.2 Stage B v2 (Nov 3–14 — 22 Classes, Recovered `DDoS_UDP` + `MITM`, Focal Loss `γ=2.0`, No Distillation)
Preserved separately in `results/stage_b_v2/` (`790,934`-param checkpoints `U_cnn_gru_seq_s{42,7,2024}` & `U_cnn_gru_seq_time_s42`, plus follow-up probes):
- **Random Split (3 seeds):** Edge-IIoTset Binary **0.9973 ± 0.0008**, Fine (15 cls) **0.9931 ± 0.0012**; CICIoT2023 Binary **0.8968 ± 0.0027**, Fine (8 cls) **0.7164 ± 0.0007**.
- **Time-Ordered Split (s42):** Edge-IIoTset Binary **0.9819**, Fine **0.9707** (`1.92%` FPR).
- **Retraining Fidelity (Nov 14):** Edge top-5 SHAP fine drop **−0.1666** vs **−0.0002** mean random; CICIoT top-5 SHAP drop **−0.0522** vs **−0.0207** worst random.
- **Follow-up Probes (`results/stage_b_v2/paper/`):** Frozen-encoder two-stage head reduced CICIoT fine F1 (`0.7157 → 0.6881`); focal weighting check (`weight_experiment_s42.json`) compared `sqrt` vs `balanced` weights.

---

## 7. Reference-Paper Experiments (`B1, B3, B4, B9, B11`) & Claim Checks (`A1–A13`)

- **B1 Ferrag Replication (`ferrag_replication.json`):** Raw replication reproduces **100.00%** binary / **94.31%** 15-class DNN (`mqtt.topic=0.0` stump = 1.00). Fixing `"0"`/`"0.0"` drops DNN to `90.56%` (`0.871` F1); strict deduplication leaves 16,085 rows (99.3% dropped, XGB `0.952`); strict without deduplication reproduces our main split (`XGB 0.868`, `DNN 0.858`).
- **B3 Munilla Raw-Feature Audit (`munilla_style.json`):** XGBoost on all 61 columns reaches **1.0000** Macro-F1; **8 of top-10 TreeSHAP** features are shortcuts (`dns.qry.name.len` = 10.97, 14× rank #2); cleaned strict (23 cols) gets **0.8672** with Jaccard `0.05`.
- **B4 UNSW-NB15 (`unsw_audit.json`):** XGBoost all 42 cols = `0.8644 ± 0.0008`, no TTL = `0.8623`, no TTL/seq = `0.8622`; 10.4% exact test-in-train overlap.
- **B9 Event-Level (`event_level.json`):** 16/16 timestamped attack sessions detected (median **8.9 s** / 25 raw packets, max 43 s); `≥3 flagged / 60 s` alerts 88% of attack windows with **17 false alerts/hour** on Normal.
- **B11 Adversarial (`adversarial.json`):** PGD ($\epsilon=0.1$ SD) all inputs: CNN-GRU `0.349`, MLP `0.305`; continuous-only $\epsilon=0.1$: CNN-GRU `0.757`, MLP `0.804`. XGBoost collapses (`0.867 → 0.213`) on a `-0.001` SD uniform shift.
- **Claim Checks (`results/paper/claims_check.md`):** **13 / 13 PASS** (after documented precision corrections for `A7, A10, A11, A12`).
