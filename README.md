# Explainable, Lightweight Intrusion Detection for IoT Networks

An audited, explainable, and lightweight deep-learning **Intrusion Detection System (IDS)** for IoT networks using hybrid **CNN-GRU** architectures with **SHAP** explainability, evaluated on **Edge-IIoTset** (2,219,201 packets) and **CICIoT2023** (1.41M deduplicated flow sample from 46.8M records), plus an external shortcut probe on **UNSW-NB15**.

> **Core Scientific Finding:** Standard pipelines on Edge-IIoTset achieve **100% accuracy** by exploiting a CSV serialization shortcut—empty protocol fields written as `"0"` in normal captures and `"0.0"` in attack captures. After removing this and other non-behavioral shortcuts, single-packet detectors hit an empirical ceiling of **0.858 Macro-F1** (`31.9%` of attack packets are identical to normal ones). Our paper manuscript covers this verified **Stage A** audit, while **Stage B** retains **`UnifiedCNNGRU`** (10-packet consecutive windows + CICIoT2023 flows, **22 classes** with `DDoS_UDP`+`MITM` recovered, trained with **focal loss**) as an exploratory sequence extension achieving **0.997 / 0.993** Macro-F1 (random) and **0.982 / 0.971** (1-seed chronological) on Edge-IIoTset and **0.897 / 0.716** on CICIoT2023 in **1.55 MB (FP16-stored weights)**, pending windowed-MLP and multi-seed temporal controls.

---

## Research Objectives

1. **Leakage Auditing:** Detect and eliminate hidden dataset shortcuts (`"0"`/`"0.0"` serialization, per-packet IDs, protocol priors, and window-size artifacts) using automated stump/tree scans and SHA-1 data fingerprints.
2. **Honest Benchmarking:** Measure the irreducible detection ceiling on single-packet features and compare `CNN-GRU` fairly against `MLP`, `1D-CNN`, `GRU`, `Decision Tree`, and `XGBoost` across 3 random seeds.
3. **Faithful Explainability:** Validate SHAP attributions via **retraining-based feature ablation** against random controls, rather than relying solely on summary plots or inference-time zeroing.
4. **Edge Suitability:** Evaluate FP32, FP16, and INT8 trade-offs with pinned single-thread CPU latency on Performance (P) and Efficiency (E) cores, and unify both datasets into one deployable model.

---

## Key Features

- **Automated Shortcut & Ceiling Audits:** `audit_shortcuts.py` streams raw CSVs to detect empty-token leaks and fits depth-1 stumps / depth-3 trees after every preprocessing run; `audit_ceiling.py` quantifies identical-pattern ambiguity.
- **Schema & Fingerprint Safeguards:** Every processed split records a SHA-1 `fingerprint` (`metadata.json`); training and SHAP refuse to run on mismatched data.
- **Low-RAM Streaming + GPU-Resident Pipeline:** PyArrow streams raw CSVs (~3.4 GB peak RAM) and loads `float32` tensors onto CUDA VRAM (`~8 s/epoch` on RTX 4060).
- **Retraining-Verified XAI:** SHAP `GradientExplainer` is verified by retraining without top-5 SHAP features vs. 20 random draws (`experiments/b5_fidelity_methods.py`, `experiments/unified/fidelity_cnn_gru.py`).
- **Interactive Offline-Ready Dashboard (Live Demo vs. Results Explorer):** `dashboard/api.py` + `dashboard/static/` separate **Live Demo** (`/#predict-demo`, running real CPU inference + `GradientExplainer` SHAP on unseen held-out test packets with `F_strict_no_mqtt_binary_best_s42`) from **Results Explorer** (precomputed Stage A, clean multiclass, Stage B v1/v2 exploratory runs, Pareto table, and pre-rendered figures, using local `chart.umd.min.js`).

---

## System Architecture

```
Raw Data (Edge-IIoTset 2.22M pkts | CICIoT2023 46.8M flows)
   │
   ▼
[1. Audit & Preprocessing]  (src/preprocessing.py, src/ciciot.py, audit_shortcuts.py)
   ├── Canonicalize "0" == "0.0" | Drop packet IDs, MQTT bias, packet_count
   ├── Deduplicate before split  | Train-only StandardScaler + OneHotEncoder
   └── Write metadata.json (SHA-1 fingerprint) + automated shortcut scan
   │
   ├─────────────────────────────────────────────┐
   ▼                                             ▼
[2A. Stage A (Paper): Single-Packet / Flow Models]   [2B. Stage B (Exploratory): UnifiedCNNGRU]
├── CNN_GRU (79k params, 159.5 KB FP16 storage)     ├── Edge branch: Conv1d→GRU over 10 pkts + 53 summary
├── Baselines: XGBoost, MLP, 1D-CNN, GRU           ├── CICIoT branch: Conv1d→GRU over 36 flow features
└── SHAP + Retraining Fidelity + Pareto            └── Shared 22-class head + focal loss (1.55 MB FP16)
   │
   ▼
[3. FastAPI Dashboard & Live SHAP Demo]  (dashboard/api.py, dashboard/demo.py)
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **ML / Deep Learning** | Python 3.13 / 3.14, PyTorch (CUDA), XGBoost (`QuantileDMatrix`), LightGBM, scikit-learn, Optuna |
| **Explainability** | SHAP (`GradientExplainer`, `TreeExplainer`), LIME |
| **Data & Performance** | PyArrow (streaming CSV/Parquet), NumPy, Pandas, psutil |
| **Backend & UI** | FastAPI, Uvicorn, HTML/CSS/JS, Chart.js, Rich (terminal monitor) |
| **Testing & Paper** | Pytest (22 unit tests), Matplotlib, Seaborn, LaTeX (`IEEEtran`) |

---

## Datasets

| Dataset | Scope & Size | Key Audit Findings |
|---|---|---|
| **Edge-IIoTset** (`DNN-EdgeIIoT-dataset.csv`) | 2,219,201 packets (Normal + 14 attacks) | 1. `"0"` vs `"0.0"` empty-field leak across `dns.qry.name.len` & `mqtt.*`.<br>2. 31.9% of attack packets identical to Normal (`strict_no_mqtt`, 51 features).<br>3. `DDoS_UDP` & `MITM` have column-shifted rows (excluded from 10-pkt windows). |
| **CICIoT2023** (`dhoogla/ciciotdataset2023`) | 46.8M rows → 1.41M sample (Benign + 7 attack categories) | Removed `source_file`, 87,418 exact duplicates before split, and hidden `packet_count` window-size leak (10 vs 100) under `strict` (36 features). |
| **UNSW-NB15** (`B4` external probe) | 175,341 train / 82,332 test rows | No single-feature shortcut (`state` stump 0.77); TTL carries 38% SHAP share but removal drops F1 only `0.864→0.862`; 10.4% exact test-in-train overlap. |

---

## Key Verified Results

### 1. Edge-IIoTset Evolution & Final Unified Model (Test Macro-F1)

| Setting / Model | Edge Binary | Edge Attack Type | CICIoT Binary | CICIoT 8-Cat | Model Size | P-Core Latency |
|---|---|---|---|---|---|---|
| **Original Leaky Pipeline** (`E01` / `E05`) | 1.000* | 0.645* (`E08`) | — | — | 88 KB–1.6 GB | — |
| **Single-Packet `CNN_GRU`** (`F_s42`, 51 feat) | **0.8584** | 0.337 (`L_sqrt`) | 0.890 (`CS02`) | 0.675 (`CS05`) | **159.5 KB** (FP16 storage) | 0.87 ms / pkt |
| **Single-Packet `XGBoost`** (`N01`, 51 feat) | **0.8679** | 0.429 (`S03`) | **0.917** (`CS01`) | **0.752** (`CS03`) | 492.0 KB | 0.14 ms / pkt |
| **Stage B (Exploratory) `UnifiedCNNGRU`** (10-pkt, random, 3 seeds) | **0.9973** | **0.9931** (15 cls) | **0.8968** | **0.7164** | **1.55 MB** (FP16 storage) | **0.71 ms** / 10-pkt win |
| **Stage B (Exploratory) `UnifiedCNNGRU`** (Time-ordered split, s42) | **0.9819** | **0.9707** (15 cls) | 0.8986 | 0.7187 | 1.55 MB (FP16 storage) | 0.71 ms / 10-pkt win |

*\*Inflated by `"0"` vs `"0.0"` serialization and packet-identifier shortcuts.*

### 2. Explainability Fidelity & Quantization Highlights
- **SHAP Retraining Proof (Single-Packet):** Removing top-5 SHAP features (`tcp.flags`, `tcp.connection.rst`, `tcp.flags.ack`, `tcp.len`, `tcp.connection.fin`) drops Macro-F1 **0.8584 → 0.6049** (−0.2535), while 20 random 5-feature removals average **−0.0001 ± 0.0001**. Global LIME top-5 fails fidelity (**−0.0001**).
- **SHAP Retraining Proof (`UnifiedCNNGRU`):** Removing top-5 Edge SHAP features (`flag_psh`, `iat`, `tcp_len`, `is_udp`, `is_icmp`) drops 15-class Macro-F1 by **−0.1666** vs **−0.0002** mean random draw (~800× margin).
- **Weight-Storage Compression:** Storing PyTorch weights in FP16 and casting back to FP32 on CPU halves disk size (`159.5 KB` single-packet with identical F1; `1,553.9 KB` unified, CICIoT fine F1 `0.7164` unchanged at 3 decimals) without native FP16 compute speedup; INT8 dynamic quantization on GRU+Linear drops single-packet Macro-F1 to `0.7816`.
- **Claim Verification:** `experiments/verify_claims.py` independently verified **13/13** paper claims (`results/paper/claims_check.md`).

---

## Installation & Quick Start

```powershell
# 1. Clone and create virtual environment
git clone https://github.com/TAPAN-2835/IoT-IDS.git
cd IoT-IDS
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies (+ CUDA PyTorch from pytorch.org if using GPU)
pip install -r requirements.txt
pip install -r dashboard/requirements_dashboard.txt

# 3. Download Edge-IIoTset (~1.22 GB) into data/raw/
python download_dataset.py

# 4. Run clean strict preprocessing + shortcut audit + baseline models
python run_clean_baselines.py --policy strict_no_mqtt --stage binary
```

### Running the Dashboard, Results Explorer & Live Demo
```powershell
# Requires data/processed/ (strict_no_mqtt binary) and verified F_strict_no_mqtt_binary_best_s42/best_model.pt
python -m uvicorn dashboard.api:app --port 8000
# Overview & Results Explorer: http://127.0.0.1:8000/
# Live Binary Demo (presentation view): http://127.0.0.1:8000/#predict-demo
# Runtime Pipeline Monitor: http://127.0.0.1:8000/pipeline
```

### Running Tests
```powershell
python -m pytest tests/ -v
```

---

## Repository Structure

```
IoT-IDS/
├── src/                  Core library (data_loader, preprocessing, models, training, explainability, ciciot, audit)
├── dashboard/            FastAPI API, live binary SHAP demo (demo.py), and offline-ready UI (static/)
├── experiments/          Audit & replication suite (b1–b11, verify_claims, unsw/, unified/)
├── paper/                IEEE conference paper draft (Stage A: main.tex, build_numbers.py, references.bib, figures/, tables/)
├── tests/                Unit tests (regression suite for leakage, canonicalization, guards, splits, dashboard, UnifiedCNNGRU)
├── models/               Saved preprocessor (preprocessor.joblib), feature_columns.json, label_mapping.json
├── results/
│   ├── experiments/      Stage A experiment artifacts (incl. verified F_strict_no_mqtt_binary_best_s{42,7,2024}) & Stage B v1
│   ├── stage_b_v2/       Preserved Stage B v2 snapshot (Nov 3–14, 22-class recovered-label focal UnifiedCNNGRU)
│   ├── audit/, figures/, paper/  Audits, summary figures, JSON/CSV benchmark records & training logs
├── legacy/               Pre-fix historical scripts & checkpoints_archive/ (local pre-recovery backups)
├── docs/                 Consolidated technical & viva documentation (6 core docs)
├── README.md
├── requirements.txt / requirements-lock.txt
└── .gitignore
```

---

## Documentation Index

| Document | Contents |
|---|---|
| **[docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)** | **Complete single-document report:** scope & motivation, datasets, full ML pipeline, the CNN-GRU explained layer-by-layer with a real numerical example (shapes/params in→out), model comparison, pros/cons/limitations, and all results & evaluation. |
| [docs/PROJECT_JOURNEY.md](docs/PROJECT_JOURNEY.md) | Complete chronological story from initial 100% leaky baselines to `UnifiedCNNGRU`, plus Git contribution history. |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Datasets, leakage discoveries, preprocessing policies, training, Optuna, OOF distillation, and XAI fidelity protocols. |
| [docs/RESULTS.md](docs/RESULTS.md) | Full verified tables: leaky vs clean, ablations, ceiling, quantization, CICIoT2023, unified model, and B1–B11. |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Detailed breakdown of `src/`, `CNN_GRU`, `UnifiedCNNGRU`, FastAPI dashboard, and active vs legacy scripts. |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Environment setup, exact reproduction commands, test/demo workflows, and known local setup caveats. |
| [docs/VIVA_QA.md](docs/VIVA_QA.md) | Technical Q&A (15 questions) with evidence citations for faculty evaluation. |

---

## Limitations & Future Work

- **Per-packet hybrid tie:** On single-packet tabular inputs, `CNN_GRU` ties `MLP` (`0.858`) and trails `XGBoost` (`0.868`) and `DecisionTree` (`0.872`); a window-level `MLP` ablation on 10-packet Edge-IIoTset windows is pending.
- **Capture & window assumptions:** Edge-IIoTset captures record one class per file, so 10-packet windows never mix benign and attack packets; `DDoS_UDP` and `MITM` are excluded from windowing due to column-shifted raw CSV rows.
- **No physical IoT hardware test yet:** Single-thread CPU latency was measured on a pinned laptop core (`i7-14650HX`); Raspberry-Pi / ARM deployment and live NIC packet capture remain future work.
- **Rare attack categories:** CICIoT2023 `Web` (`0.402`) and `BruteForce` (`0.479`) remain challenging across all tested architectures.

---

## References & Acknowledgements

- **Edge-IIoTset:** M. A. Ferrag et al., *"Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning"*, *IEEE Access*, vol. 10, pp. 40281–40306, 2022 (`10.1109/ACCESS.2022.3165809`).
- **CICIoT2023:** E. C. P. Neto et al., *"CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment"*, *Sensors*, 23(13), 5941, 2023 (`10.3390/s23135941`).
- **UNSW-NB15:** N. Moustafa & J. Slay, *"UNSW-NB15: A comprehensive data set for network intrusion detection systems"*, *MilCIS*, 2015 (`10.1109/MilCIS.2015.7348942`).
- **Project Team:** Anish Patel & Tapan Patel (B.Tech ICT, PDEU), guided by Dr. Devlina Adhikari. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
