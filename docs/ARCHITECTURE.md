# System Architecture & Technical Map

---

## 1. End-to-End Architecture

```
  Raw Datasets (Edge-IIoTset CSV | CICIoT2023 Parquet | UNSW-NB15)
        │
        ▼
  [Audit & Preprocessing]  src/audit.py · src/data_loader.py · src/preprocessing.py · src/ciciot.py
   • Streaming PyArrow CSV/Parquet reader (~3.4 GB peak RAM)
   • Numeric token canonicalization ("0" == "0.0") & strict feature policies
   • Stratified 70/15/15 split before fitting | SHA-1 data fingerprint (metadata.json)
        │
        ├─────────────────────────────────────────────────────────────┐
        ▼                                                             ▼
  [Stage A (Paper): Single-Packet / Flow]                     [Stage B (Exploratory): UnifiedCNNGRU]
   • src/models.py: CNN_GRU, MLP, CNN1D, GRUBaseline            • experiments/unified/build_edge_windows.py (W=10)
   • src/training.py (GPU PyTorch) & src/train.py (XGB GPU)     • experiments/unified/train_unified.py (OOF teacher)
   • src/explainability.py (SHAP + fingerprint guard)           • experiments/unified/train_cnn_gru_unified.py
   • run_edge_benchmark.py & experiments/b1–b11                 • 20-class shared classifier + KD (alpha=0.8)
        │
        ▼
  [Presentation & Live Demo]  dashboard/api.py · dashboard/demo.py · dashboard/static/
   • FastAPI REST API + SPA dashboard + live SHAP predictions on held-out test packets
```

---

## 2. Core Neural Architectures (`src/models.py`)

### 2.1 `CNN_GRU` (Single-Packet / Single-Flow, `F_strict_no_mqtt_binary_best_s42`)
- **Input:** `(N, D)` (`D = 51` for `strict_no_mqtt` Edge-IIoTset; `36` for `strict` CICIoT2023) → unsqueezed to `(N, 1, D)`.
- **Conv Block:** `Conv1d(1 → 64, kernel_size=5, padding=2)` → `BatchNorm1d(64)` → `ReLU` → `MaxPool1d(2)` → `Dropout(0.2388)`.
- **Recurrent Block:** Transposed to `(N, D//2, 64)` → `GRU(64 → 128, batch_first=True)` → final hidden state `(N, 128)`.
- **Classifier Head:** `Linear(128 → 32)` → `ReLU` → `Dropout(0.2388)` → `Linear(32 → C)`.
- **Size:** `79,169` parameters (`314.7 KB` FP32 / `159.5 KB` FP16 weights).
- **Baselines in `src/models.py`:** `MLP` (`5,441` params, `24.0 KB`), `CNN1D` (`25,857` params, `103.3 KB`), `GRUBaseline` (`24,577` params, `96.7 KB`).

### 2.2 `UnifiedCNNGRU` (Stage B Exploratory Sequence + Flow Network, `U_cnn_gru_seq_s*`)
- **Edge-IIoTset Branch:** Reads `(N, 10, 41)` windows of 10 consecutive packets (`40` behavioral fields + relative `iat`) via `Conv1d(41 → 128, k=3) → BN → ReLU → Dropout(0.2)` **over time**, then `GRU(128 → 256)` → last step `(N, 256)`. Merged with `53` window-summary features (`Linear(53 → 256) → ReLU`, concatenated and projected `Linear(512 → 256) → ReLU`).
- **CICIoT2023 Branch:** Reads `(N, 36)` flow records via `Conv1d(1 → 128, k=5) → BN → ReLU → MaxPool1d(2) → Dropout(0.2)` → `GRU(128 → 256)`.
- **Shared Classifier Head:** `Linear(256 → 128) → ReLU → Dropout(0.2) → Linear(128 → 20)` over a unified 20-class space (`Benign` + 12 Edge-IIoTset attacks + 7 CICIoT2023 categories).
- **Size:** `790,676` parameters (`3,098.7 KB` FP32 / `1,553.9 KB` FP16).

---

## 3. FastAPI Dashboard & Live SHAP Demo (`dashboard/`)

- **`dashboard/api.py`:** Serves the offline-ready static SPA (`index.html`, `pipeline.html`, `app.js`, `predict.js`, `style.css`, `vendor/chart.umd.min.js`) and REST endpoints:
  - `/api/status`, `/api/experiments`, `/api/experiments/{exp_id}`, `/api/results-explorer`, `/api/figures/{source}/{filename}`
  - `/api/audit`, `/api/labels` (binary + 15-class Edge + 8-class CICIoT mappings)
  - `/api/pipeline-status` (clean idle state), `/api/logs`, `/api/training-progress`
  - `/api/demo/info`, `/api/demo/sample`, `POST /api/predict`
- **`dashboard/demo.py`:** Strictly validates `F_strict_no_mqtt_binary_best_s42/best_model.pt` (`79,169` params, `fingerprint = 7552e1d5005b53a1`), loads 600 held-out test packets, un-scales numeric columns via `models/preprocessor.joblib`, and returns verdict, confidence, active packet features, interpretation, CPU latency, and top-6 live `shap.GradientExplainer` attributions.

---

## 4. Technical File Map

| Path | Role |
|---|---|
| `src/config.py`, `utils.py`, `run_status.py` | Paths, seeds, `CANONICALIZE_NUMERIC_TOKENS`, logging (`pipeline.log`), atomic `run_status.json` |
| `src/data_loader.py`, `preprocessing.py`, `audit.py`, `ciciot.py` | Streaming CSV/Parquet loaders, `"0"`/`"0.0"` fix, train-only preprocessing, CICIoT `strict` builder |
| `src/models.py`, `training.py`, `train.py`, `explainability.py` | Neural nets, GPU training, GPU XGBoost, SHAP with fingerprint/schema checks |
| `audit_shortcuts.py`, `audit_ceiling.py` | Raw `"0"`/`"0.0"` check, stump/tree shortcut scan, identical-pattern ceiling |
| `run_clean_baselines.py`, `run_tune_cnn_gru.py`, `run_final_studies.py` | Main Edge-IIoTset pipeline (`C*`, `S*`, `N*`, `L*`, `F*`, `A*`, `FID*`) |
| `run_edge_benchmark.py`, `run_operating_points.py`, `run_explainability.py`, `run_ciciot.py` | Quantization benchmark, FPR operating points, standalone SHAP, CICIoT2023 runner |
| `run_queue.py`, `watch_dashboard.py`, `make_figures.py`, `reproduce_paper.py` | Windows awake runner, terminal monitor, presentation charts, one-command paper reproduction |
| `experiments/b1_*`–`b11_*`, `experiments/verify_claims.py`, `experiments/unsw/` | Literature replications, XAI/Pareto/event/adversarial audits, 13-claim checker |
| `experiments/unified/*` | 10-packet Edge windows (`build_edge_windows.py`), unified XGBoost (reference baseline), `UnifiedCNNGRU` (final: focal loss, 22 classes; OOF distillation was a superseded v1 step) |
| `paper/` | `main.tex`, `references.bib`, `REFERENCES_CHECK.md`, `build_numbers.py` (192 macros), `figures/`, `tables/` |
| `legacy/` | Pre-fix Phase 1–4 scripts (`run_phase*.py`, `run_E0*.py`, `run_remaining_pipeline.py`, `run_shap_fix.py`, `pipeline_monitor.py`) — historical only |
| `tests/` | Unit & regression tests covering leakage, canonicalization, guards, splits, dashboard API/demo, and `UnifiedCNNGRU` |
