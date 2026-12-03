   # Reproducibility Guide & Known Setup Notes

---

## 1. Environment & Hardware

- **OS:** Windows 11 (tested); Linux/macOS compatible for training & dashboard.
- **Python:** Tested on Python **3.13.3** (`requirements-lock.txt` for paper runs) and Python **3.14.2** (local `.venv`).
- **Compute:** NVIDIA CUDA GPU recommended (`RTX 4060 Laptop 8 GB` used for paper runs; peak VRAM ~3.7 GB). Streaming preprocessing uses ~3.4 GB peak system RAM (`ARROW_DEFAULT_MEMORY_POOL=system`).
- **Windows Laptop Power Note:** Keep AC power connected and the lid open during long runs (battery mode throttles GPU ~2×). `run_queue.py` prevents idle sleep between queued commands.

### Installation
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r dashboard/requirements_dashboard.txt
# Optional exact paper environment (Python 3.13 + CUDA 12.8):
# pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# pip install -r requirements-lock.txt
```

---

## 2. Dataset Acquisition

1. **Edge-IIoTset (`~1.22 GB` CSV):**
   ```powershell
   python download_dataset.py
   ```
   Places `DNN-EdgeIIoT-dataset.csv` in `data/raw/`.
2. **CICIoT2023 (`~718 MB` Parquet):** Downloaded automatically to `~/.cache/kagglehub/` on first `run_ciciot.py` run (`dhoogla/ciciotdataset2023`).
3. **UNSW-NB15:** Downloaded automatically via `kagglehub` by `experiments/b4_unsw_audit.py`.

---

## 3. Exact Reproduction Commands

Monitor long runs from a second terminal with `python watch_dashboard.py`.

### A. Stage A — Audit, Single-Packet Edge-IIoTset & CICIoT2023
```powershell
python audit_shortcuts.py --raw                                        # "0" vs "0.0" audit (~1 min)
python run_clean_baselines.py --policy strict_no_mqtt --stage binary   # preprocess + N01/N02 (~6 min)
python run_tune_cnn_gru.py --trials 20 --prefix F --seeds 42 7 2024    # Optuna + 3-seed F_* (~45 min)
python run_final_studies.py                                            # A_*, SHAP, FID_*, edge (~30 min)
python run_operating_points.py                                         # FPR operating points (~1 min)
python audit_ceiling.py                                                # empirical ceiling (~1 min)
python run_clean_baselines.py --policy strict --study losses --seeds 42 7 2024  # L_* (~25 min)
python run_ciciot.py --policy strict                                  # CICIoT2023 CS01-CS05 (~10 min)
python make_figures.py                                                 # results/figures/*.png (~10 s)
```

### B. Paper Suite (`B1–B11`, `A1–A13`, `numbers.tex`)
Requires Stage A artifacts (`data/processed/` holding `strict_no_mqtt` binary data):
```powershell
python reproduce_paper.py          # all B1-B11 + verify_claims.py + figures + numbers.tex (several hrs)
python reproduce_paper.py --paper  # rebuild figures + paper/numbers.tex from existing JSONs (~15 s)
python experiments/verify_claims.py  # re-verify A1-A13 claims only (~3 min)
```

### C. Stage B (Exploratory) — Unified 10-Packet + Flow `UnifiedCNNGRU`
Requires `data/raw/DNN-EdgeIIoT-dataset.csv` and `data/processed_ciciot_strict/category` (`python run_ciciot.py --policy strict --stage data`):
```powershell
python experiments/unified/build_edge_windows.py --window 10
python experiments/unified/train_unified.py
python experiments/unified/distill_cnn_gru.py --variant seq_agg_w --alphas 0.5 0.8
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --distill 0.8
python experiments/unified/distill_cnn_gru.py --edge-split time --teacher-only
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --distill 0.8 --edge-split time --seeds 42
python experiments/unified/cnn_gru_deploy.py
python experiments/unified/fidelity_cnn_gru.py --variant seq_agg_w
python paper/make_unified_figures.py
```

---

## 4. Running Tests & the Live Dashboard

```powershell
# Run all 22 unit tests
python -m pytest tests/ -v

# Start FastAPI web dashboard + live SHAP prediction demo
python -m uvicorn dashboard.api:app --port 8000
# Open http://127.0.0.1:8000/#predict-demo
```

> **Important:** `data/processed/` holds one active target/policy at a time. If you run a multiclass preprocessing step, re-run `python run_clean_baselines.py --policy strict_no_mqtt --stage binary` before launching the dashboard demo or `reproduce_paper.py`.

---

## 5. Legacy Scripts (Do Not Use for Final Results)

Scripts in `legacy/` (`run_phase2.py`, `run_phase3_binary.py`, `run_phase3_multiclass.py`, `run_remaining_pipeline.py`, `run_shap_fix.py`, `pipeline_monitor.py`, `run_E02_*.py`, `run_E03_*.py`, `run_E05_*.py`) produced the pre-fix leaky (`E01–E08`) or undertrained (`E02`/`E03`) baselines and are preserved solely for historical traceability.

---

## 6. Known Minor Issues & Open Items

1. **Stage A Binary Demo Checkpoints Restored & Verified:** `results/experiments/F_strict_no_mqtt_binary_best_s{42,7,2024}/best_model.pt` (`322,421 B`, `79,169` params, `[1, 32]` binary output) have been restored from the recovery bundle and verified on `data/processed/X_test.parquet` (`0.8584` Macro-F1, `0.59` threshold), enabling `/api/demo/info`, `/api/demo/sample`, and `POST /api/predict`. Prior local checkpoints remain backed up under `legacy/checkpoints_archive/`; Anish's 8-class CICIoT copy of `models/cnn_gru_final.pt` is archived separately (`CS05_ciciot_8class_cnn_gru_final.pt`) so it cannot be mistaken for the binary model.
2. **Stage B Exploratory Snapshots (`v1` vs `v2`) & Regenerable Caches:** `results/stage_b_v2/` preserves the Nov 3–14 22-class focal-loss `UnifiedCNNGRU` checkpoints (`U_cnn_gru_seq_s*`, `790,934` params) separately from Oct-18 Stage B v1 (`results/paper/unified_*.json`). Processed Stage B / CICIoT Parquets (`data/processed_unified/edge_windows_w10.parquet`, `data/processed_ciciot_strict/`) and full unified XGBoost (`U_xgb_unified/model.ubj`) were excluded from the recovery bundle by size and remain gitignored/regenerable on GPU.
3. **`src/train.py` & `src/training.py` CSV Dataset Column:** Both call `infer_dataset_name()` for future runs; historical rows in `results/experiment_registry.csv` stay untouched on disk (normalized cleanly to `CICIoT2023` when served by `/api/experiments`).
4. **Offline-Ready Dashboard Architecture:** `dashboard/static/` bundles `vendor/chart.umd.min.js` locally (zero external CDN requirements), separates **Live Demo** (`/#predict-demo`) from **Results Explorer** (`/api/results-explorer`), switches Attack Class Analysis from leaky `E02` to strict multiclass (`S03_xgb_multiclass_strict`, `L_strict_sqrt_weighted_s42`, `CS03`, `CS05`), and exposes human-readable labels via `/api/labels` plus clean idle status on `/api/pipeline-status`.
5. **Local Python Environment Notes:** System `C:\Python314` runs CPU-only `torch`, `pytest`, and `fastapi` serving both the dashboard UI and live CPU binary inference/SHAP demo. `.venv` `torch_python.dll` is blocked by Windows Application Control (`WinError 4551`). `requirements.txt` includes all active pipeline packages (`kagglehub`, `lightgbm`, `lime`, `scipy`); `requirements-lock.txt` reflects the GPU paper environment (`Python 3.13.3` + CUDA `12.8`) minus optional UI extras (`rich`, `jupyter`, `fastapi`).
6. **Placeholder Paper Metadata (`paper/`):** `CITATION.cff` and `paper/main.tex` retain publication author/BibTeX review items (`paper/REFERENCES_CHECK.md`) outside university demo scope.
