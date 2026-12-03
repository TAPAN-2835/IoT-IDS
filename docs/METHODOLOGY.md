# Methodology: Datasets, Leakage Auditing, Training & Validation

---

## 1. Datasets & Discovered Artifacts

| Dataset | Raw Scale | Preprocessed Splits | Leakage / Quality Issues Found & Fixed |
|---|---|---|---|
| **Edge-IIoTset** (`DNN-EdgeIIoT-dataset.csv`) | 2,219,201 packets, 63 columns | **Single-packet (`strict_no_mqtt`):** 51 encoded features; 1,553,440 train / 332,880 val / 332,881 test.<br>**10-packet windows (`edge_windows_w10`):** 209,633 windows (5 dupes removed), 13 classes. | 1. `"0"` vs `"0.0"` empty-field serialization across `dns.qry.name.len`, `mqtt.*`, `http.*`.<br>2. 7 per-packet capture IDs (`tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, `icmp.seq_le`, `udp.stream`).<br>3. All `mqtt.*` packets are Normal.<br>4. File-level labeling causes 31.91% of test attacks to match mostly-Normal rows.<br>5. `DDoS_UDP` and `MITM` have column-shifted CSV rows (excluded from 10-packet windows). |
| **CICIoT2023** (`ciciot2023.parquet`) | 46.8M flows → 1.41M stratified sample (≤40k/attack, 400k Benign) | **`strict` flow:** 36 features; 928,279 train / 198,917 val / 198,918 test (8 classes / binary). | 1. Dropped `source_file` and `rate_was_infinite`.<br>2. Removed **87,418** exact duplicates *before* splitting.<br>3. Dropped `packet_count` (10 in ≥99.9% Benign/Recon vs 100 in ≥99.4% DDoS/DoS/Mirai) & `total_sum`; converted flag counts to window fractions. |
| **UNSW-NB15** (`B4` probe) | 175,341 train / 82,332 test | Official train/test partition, 42 features. | No single-feature shortcut (`state` 0.77, `sttl` 0.74); 10.4% exact test-in-train overlap. |

---

## 2. Leakage Audit Protocol & Safeguards

1. **Raw Representation Scan (`audit_shortcuts.py --raw`):** Streams the CSV in 16 MB PyArrow blocks and counts `"0"` vs `"0.0"` per class for every string-typed policy column (`results/audit/empty_token_audit.csv`).
2. **Numeric Token Canonicalization (`src/data_loader.py: canonical_token`):** Enabled via `cfg.CANONICALIZE_NUMERIC_TOKENS = True`. Numeric-looking tokens in categorical columns parse as `float` and normalize via `repr()` (`"0"` → `"0.0"`) before `OneHotEncoder`.
3. **Strict Policy Progression:** `operational` (49 raw → 83 canonicalized encoded) → `strict` (minus 7 `STRICT_DROP` IDs → 58 encoded) → `strict_no_mqtt` (minus all `mqtt.*` → **51** encoded).
4. **Automated Post-Prep Shortcut Scan (`audit_shortcuts.py --processed`):** Fits a depth-1 decision stump per feature and a depth-3 tree on a validation sample (`300k` train / `100k` val). Under `strict_no_mqtt`, best stump (`num__tcp.flags`) = **0.70** and depth-3 tree = **0.73** (down from 1.00 pre-fix).
5. **Empirical Detection Ceiling (`audit_ceiling.py`):** Hashes exact feature vectors in train and test to compute the Bayes-optimal lookup upper bound (`67.46%` detection on seen attacks, `0.53%` FPR).
6. **Train-Only Fitting & SHA-1 Fingerprints (`src/preprocessing.py`):** Stratified 70/15/15 split (`seed=42`) happens *before* imputation, `StandardScaler`, `log1p` threshold discovery, or `OneHotEncoder`. `data/processed/metadata.json` records a SHA-1 `fingerprint`; `src/training.py` and `src/explainability.py` abort if target, feature count, or fingerprint mismatches.

---

## 3. Model Training & Optimization

### 3.1 Per-Packet / Per-Flow Training (`src/training.py`, `src/train.py`)
- **Deep Learning:** GPU-resident `float32` tensors, `Adam`, `batch_size=8192`, `epochs=15`, early stopping on `val_loss` (`patience=3`), `seed ∈ {42, 7, 2024}`.
- **XGBoost Baseline:** GPU `QuantileDMatrix` (`tree_method="hist"`, `max_depth=8`, `lr=0.1`, up to 500 trees, early stopping 20).
- **Validation-Only Thresholding:** `choose_threshold()` sweeps `[0.05, 0.95]` on `X_val` to maximize Macro-F1; `run_operating_points.py` calibrates FPR thresholds (`≤1%, 2%, 5%, 10%`) via `np.quantile` on `X_val` benign scores.
- **Optuna Search (`run_tune_cnn_gru.py`):** 20 TPE trials with `MedianPruner` optimizing validation Macro-F1 (`strict_no_mqtt`). Best trial (#16): `conv_filters=64`, `kernel_size=5`, `gru_units=128`, `dense_units=32`, `dropout=0.2388`, `lr=0.00301`, `batch_size=8192`, `loss=ce`.
- **Class-Imbalance Losses:**
  - `sqrt_weighted`: $w_c = \sqrt{N / (K \cdot N_c)}$ (reduces ~1600:1 Edge-IIoTset ratio to ~40:1).
  - `FocalLoss`: $\alpha (1 - e^{-\mathrm{CE}})^\gamma \mathrm{CE}$ with $\gamma = 2.0$.

### 3.2 Unified 10-Packet + Flow Training (`experiments/unified/`)
- **10-Packet Window Construction (`build_edge_windows.py`):** Non-overlapping consecutive 10-packet windows inside each capture block (`40` behavioral fields + relative `log1p(iat * 1000)` per step; `53` pooled summary statistics). Evaluated on both `split_random` (stratified 70/15/15) and `split_time` (first 70% / next 15% / last 15% chronologically inside each capture).
- **Out-of-Fold Knowledge Distillation (`distill_cnn_gru.py`):** 5-fold stratified XGBoost teacher generates out-of-fold soft probabilities (`data/processed_unified/teacher_oof*.npy`). `UnifiedCNNGRU` optimizes $(1-\alpha)\,\mathcal{L}_{\text{CE,sqrt}} + \alpha\,\mathrm{KL}(\text{student} \| \text{teacher})$ with $\alpha=0.8$, `Adam(lr=3e-3)`, `CosineAnnealingLR` (40 epochs, patience 6) on mixed Edge+CICIoT batches. **(Stage B v1 only.)** The final **Stage B v2** model drops this teacher and instead trains with class-weighted **focal loss** ($\gamma=2$), keeping it a pure deep-learning model with XGBoost as a reference baseline only (`--loss focal`).

---

## 4. Explainability, Fidelity & Edge Benchmarking Protocols

- **Attributions (`src/explainability.py`):** `shap.GradientExplainer` (`n_background=200`, `n_explain=1000` for per-packet; `500` per dataset for `UnifiedCNNGRU`), preserving exact `col=value` names.
- **Retraining Fidelity (`B5`, `fidelity_cnn_gru.py`):** Drop top-5 ranked features (from SHAP, Permutation Importance, XGBoost Gain, or LIME), **retrain from scratch** (both teacher and student for unified), and compare test Macro-F1 drop against **20 random 5-feature draws** (+ 10 random numeric draws in `B5`, 3 draws in unified).
- **Critique of Zeroing at Inference (`B2`):** Compares retraining drops against setting features to training mean (`0.0`) or training minimum without retraining across 33 feature sets.
- **Pinned CPU Edge Benchmarking (`B10`, `cnn_gru_deploy.py`):** Pins 1 thread explicitly to 1 P-core and 1 E-core via Win32 affinity (`experiments/common.py`) and measures median (`p50`), `p99`, and batch throughput (`rows/s`) across FP32, FP16 weights (halved storage, upcast on CPU), INT8 dynamic quantization, Decision Tree, LightGBM, XGBoost, MLP, and Logistic Regression.

---

## 5. Automated Paper Validation (`experiments/b1_*`–`b11_*` & `verify_claims.py`)

- **Replications & Probes:** `B1` (Ferrag et al. 2022 pipeline with/without `"0"`/`"0.0"` and deduplication), `B3` (Munilla & Khammas 2026 raw 61-col TreeSHAP vs strict), `B4` (UNSW-NB15 TTL/sequence removal), `B9` (contiguous capture block event-level latency & hourly false alarms), `B11` (FGSM/PGD + `-0.001 SD` tree shift sensitivity).
- **Claim Verification (`A1–A13`):** `experiments/verify_claims.py` recomputes every quantitative claim from raw/processed data or saved records and writes PASS/FAIL to `results/paper/claims_check.md`.
