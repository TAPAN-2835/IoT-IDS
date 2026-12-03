# Explainable, Lightweight Intrusion Detection for IoT Networks

A **deep-learning intrusion detection system (IDS)** for IoT networks that is **accurate**,
**honest** (its scores survive a shortcut audit), **explainable** (it shows *why* it raised an
alarm), and **small enough for an IoT gateway** (1.55 MB).

The final model is **one CNN-GRU** that covers **two public IoT datasets** in a single network —
**Edge-IIoTset** (per-packet capture) and **CICIoT2023** (flow records with timing) — over **22
classes** (normal + 21 attack types).

> **The honesty angle (what makes this project different):** re-running the dataset authors' own
> pipeline gives ~100% accuracy, and a single formatting detail (empty fields written `"0"` in normal
> captures and `"0.0"` in attack captures) is enough to explain it. We found and removed such
> shortcuts, then measured how good a model can *honestly* be, audited every score (no single-feature
> shortcut, no train/test leakage, a time-ordered split), and tested the explanations by retraining.
> Most benchmark papers report ~99% without this check — our audited numbers are the contribution.

---

## 🏁 Final model: one CNN-GRU for both datasets (22 classes)

On Edge-IIoTset the model reads the **last 10 packets in order**, so the GRU works on real time
steps; CICIoT2023 flow records go through a second branch; one shared classifier decides. Trained
with **focal loss** — a pure deep-learning model, with **no XGBoost dependency** (XGBoost is kept
only as a reference baseline). Full write-up: **[docs/FINAL_MODEL_CNN_GRU.md](docs/FINAL_MODEL_CNN_GRU.md)**.

| Test Macro-F1 (mean of 3 seeds) | **Final CNN-GRU** | XGBoost (reference only) |
|---|---|---|
| Edge-IIoTset — attack vs normal | **0.997** (99.8% of attacks caught, 0.23% false alarms) | 0.999 |
| Edge-IIoTset — attack type (15 classes) | **0.993** | 0.995 |
| CICIoT2023 — attack vs normal | **0.897** | 0.915 |
| CICIoT2023 — attack category | **0.716** | 0.757 |
| Size | **1.55 MB** (FP16), sub-millisecond per 10-packet window on one CPU core | 22 MB |

* **Recovered attack types:** DDoS_UDP and MITM were previously dropped (a corrupt `frame.time`
  field); we verified only that one field was bad, rebuilt their windows, and both now reach
  **F1 1.000** — confirmed independently by the XGBoost reference.
* **Audited:** best single feature only **0.76** balanced accuracy (no shortcut); no test window
  repeats a training window; on a **time-ordered** split the scores hold (Edge 0.982 / 0.971,
  CICIoT2023 0.899 / 0.719), so the model is not memorising neighbouring windows.

![Scores](paper/figures/unified_scores.png)

---

## 📌 Contents

1. [The project in one minute](#-the-project-in-one-minute)
2. [How we got there](#-how-we-got-there)
3. [Quick start](#-quick-start)
4. [Reproduce the final model](#-reproduce-the-final-model)
5. [Live demo](#-live-demo)
6. [Results in detail](#-results-in-detail)
7. [Project structure](#-project-structure)
8. [Limitations (stated honestly)](#-limitations-stated-honestly)
9. [Documentation guide](#-documentation-guide)
10. [Datasets and credits](#-datasets-and-credits)

---

## ⏱ The project in one minute

| | |
|---|---|
| **Problem** | IoT devices (sensors, cameras, meters) are easy to attack and too weak to run heavy security software. |
| **Goal** | An IDS that is **accurate, honest, explainable and lightweight**. |
| **What we found first** | Published pipelines score ~100% — because the dataset writes empty fields as `"0"` in normal traffic and `"0.0"` in attack traffic. Models read the formatting, not the attack. |
| **What we did** | Removed that and other shortcuts (per-packet IDs, MQTT, a `packet_count` shortcut in CICIoT2023), added an automatic shortcut scan, and audited every result. |
| **Final model** | One CNN-GRU for both datasets, 22 classes: Edge-IIoTset **0.997** (attack vs normal) / **0.993** (attack type); CICIoT2023 **0.897** / **0.716**. |
| **Explainable?** | Yes, and **tested by retraining**: removing the features SHAP points to drops the score far more than removing random features. |
| **Lightweight?** | Yes — **1.55 MB** (FP16), sub-millisecond per 10-packet window on one CPU core. |
| **Honest?** | Yes — audited for shortcuts and leakage, with a time-ordered robustness split, and limitations stated up front. |

---

## 🧭 How we got there

```
Audit the datasets ─► Remove the shortcuts ─► Build 10-packet windows ─► Train CNN-GRU (focal loss, GPU)
  "0" vs "0.0",         clean, strict           + CICIoT2023 flows        one model, 22 classes
  packet IDs, MQTT      feature set                                              │
                                                                                 ▼
          Audit the scores ◄─ Explain (SHAP) ◄─ Recover DDoS_UDP + MITM ◄─ Compress to 1.55 MB (FP16)
          no shortcut/leak,   test by retrain    (only frame.time was bad)
          time-ordered split
```

The journey — from the leaky 100% to the audited final model — is documented in
[docs/LEAKAGE_FIX_AND_CLEAN_BASELINES.md](docs/LEAKAGE_FIX_AND_CLEAN_BASELINES.md) and
[docs/MENTOR_FEEDBACK_RESPONSE.md](docs/MENTOR_FEEDBACK_RESPONSE.md).

---

## 🚀 Quick start

**Requirements:** Python 3.10+ (tested on 3.13), Windows/Linux/macOS. A CUDA GPU is optional but much
faster (tested on an RTX 4060 Laptop GPU). Install the CUDA build of PyTorch from <https://pytorch.org>
for GPU training; everything also runs on CPU, more slowly.

```bash
git clone https://github.com/TAPAN-2835/IoT-IDS.git
cd IoT-IDS

python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -r dashboard/requirements_dashboard.txt   # only for the web dashboard / live demo

python download_dataset.py             # Edge-IIoTset (~1.2 GB) into data/raw/
```

The runs keep data on the GPU and stream the raw CSV in 1 MB blocks, so they use little system RAM
(~3.4 GB peak). Run GPU experiments **one at a time**.

---

## 🔁 Reproduce the final model

Each command saves to `results/paper/` (every JSON starts with a provenance block: script, git commit,
time, data fingerprint).

```bash
# 1. Build the Edge-IIoTset 10-packet windows (recovers DDoS_UDP + MITM; 22-class label space)
python experiments/unified/build_edge_windows.py --window 10

# 2. XGBoost reference baseline only (comparison — NOT used by the model)
python experiments/unified/train_unified.py --skip-cnn

# 3. Pick the architecture on the validation set
python experiments/unified/train_cnn_gru_unified.py --mode search

# 4. The official model: pure deep learning, focal loss, 3 seeds
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --loss focal

# 5. Stricter time-ordered split (robustness check)
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --loss focal --edge-split time --seeds 42

# 6. Size / latency benchmark, SHAP fidelity test, figures
python experiments/unified/cnn_gru_deploy.py
python experiments/unified/fidelity_cnn_gru.py --variant seq_agg_w
python paper/make_unified_figures.py
```

| Step | Time* |
|---|---|
| Build windows | ~1 min |
| XGBoost reference (4-config grid) | ~16 min |
| CNN-GRU final (3 seeds + SHAP) | ~15 min |
| Fidelity retrain test | ~20 min |

\* On an RTX 4060 laptop, plugged in.

**Built-in safety checks:** a shortcut scan runs after the window build; every processed dataset has a
fingerprint and training refuses to run on mismatched data; thresholds and architecture are chosen on
the validation set only, and the test set is used once.

---

## 🎬 Live demo

A FastAPI web dashboard runs the model on **real test records it has never seen** and shows the verdict,
the attack probability, whether it was correct, the CPU time, and the top reasons (SHAP).

```bash
python -m uvicorn dashboard.api:app --port 8000
```

Open **<http://127.0.0.1:8000/>**. The model loads in the background when the server starts; the final
model must be trained first (step 4 above) with the matching data in `data/processed_unified/`.

---

## 📊 Results in detail

All numbers are on the held-out test set (`results/paper/unified_cnn_gru.json`, mean of seeds 42/7/2024).

<details>
<summary><b>Per-class F1 (seed 42)</b></summary>

**Edge-IIoTset (15 classes)** — every class ≥ 0.971; the recovered DDoS_UDP and MITM both reach 1.000:

| Weakest | F1 | | Strongest | F1 |
|---|---|---|---|---|
| DDoS_HTTP | 0.971 | | DDoS_UDP (recovered) | 1.000 |
| XSS | 0.981 | | MITM (recovered) | 1.000 |
| Uploading | 0.990 | | DDoS_ICMP / TCP, Fingerprinting, Port_Scanning | 1.000 |

**CICIoT2023 (8 categories):** Mirai 0.997, DDoS 0.875, Benign 0.857, Spoofing 0.795, DoS 0.706,
Recon 0.667, BruteForce 0.449, Web 0.378. The two rare application-level categories (Web, BruteForce)
and the DoS↔DDoS / Web↔Recon confusion are a **shared feature ceiling** — the XGBoost reference fails
on the same classes (see [docs/MENTOR_FEEDBACK_RESPONSE.md](docs/MENTOR_FEEDBACK_RESPONSE.md)).
</details>

<details>
<summary><b>The honesty audit</b></summary>

* **No single-feature shortcut:** the best single window feature reaches only 0.76 balanced accuracy on
  attack-vs-normal (a shortcut would be ~1.0).
* **No leakage:** 0% of test windows are exact duplicates of training windows.
* **Time-ordered split** (train on the first 70% of each capture, test on the last 15%): Edge
  0.982 / 0.971, CICIoT2023 0.899 / 0.719 — essentially the random-split scores.
* **Recovery is real, not a trick:** DDoS_UDP/MITM timing is imputed by sampling real windows (no
  capture-identifying flag), and the XGBoost reference recovers them too.
</details>

<details>
<summary><b>What did NOT work (reported honestly)</b></summary>

* A **two-stage head** (specialist classifiers for the confusable CICIoT2023 clusters) **lowered** the
  category score by 0.028 — because the confusion lives in the learned representation, not the
  classifier. Evidence of a feature ceiling, documented rather than hidden.
* Heavier class weighting (full inverse-frequency) raised false alarms and hurt the rarest class;
  **focal loss** was the right, lighter choice.
</details>

---

## 🗂 Project structure

```
IoT-IDS/
├── src/
│   ├── models.py             UnifiedCNNGRU (the final model) + MLP / 1D-CNN / GRU baselines
│   ├── data_loader.py        low-RAM streaming CSV loader
│   ├── preprocessing.py      cleaning, the "0"/"0.0" fix, encoding, data fingerprint
│   └── config.py             paths, seeds, settings
│
├── experiments/unified/      THE FINAL MODEL
│   ├── build_edge_windows.py     Edge-IIoTset → 10-packet windows (recovers DDoS_UDP + MITM)
│   ├── train_cnn_gru_unified.py  the CNN-GRU (--loss focal); search / final / time-split modes
│   ├── train_unified.py          XGBoost reference baseline (--skip-cnn)
│   ├── two_stage_head.py         two-stage experiment (honest negative result)
│   ├── fidelity_cnn_gru.py       SHAP fidelity test (retrain without top features)
│   └── cnn_gru_deploy.py         size / latency benchmark
│
├── dashboard/                web dashboard + live prediction demo (FastAPI)
├── results/paper/            every result JSON/CSV (provenance block in each)
├── paper/                    LaTeX audit paper + figure/number build scripts
├── docs/                     the write-ups (see the guide below)
└── tests/                    unit tests (python -m pytest tests)
```

Older `run_*.py` scripts at the repo root and `experiments/b*.py` produced the earlier per-packet
audit experiments; they are kept for history. The final model lives in `experiments/unified/`.

---

## 🔭 Limitations (stated honestly)

1. Edge-IIoTset decisions are **per window of 10 packets**, not per packet.
2. For the recovered DDoS_UDP and MITM captures the timing features are **imputed** (their `frame.time`
   is corrupt); the model detects them from behaviour. MITM has only 18 test windows, so its F1 1.000
   is not statistically robust.
3. On CICIoT2023 the model trails the XGBoost reference on the category metric, and Web / BruteForce
   stay weak for every model (a shared feature ceiling).
4. Each dataset was recorded in separate captures, so a window never mixes normal and attack traffic;
   real networks interleave them (a planned interleaved-traffic test).
5. Latency was measured on a laptop CPU; no on-device IoT test yet.

---

## 📚 Documentation guide

| If you want… | Read |
|---|---|
| **The final model** — what, why, how, all numbers | **[docs/FINAL_MODEL_CNN_GRU.md](docs/FINAL_MODEL_CNN_GRU.md)** |
| The model at code level (filters, kernels, units) | [docs/ARCHITECTURE_EXPLAINED.md](docs/ARCHITECTURE_EXPLAINED.md) |
| How the weak classes were diagnosed and fixed | [docs/MENTOR_FEEDBACK_RESPONSE.md](docs/MENTOR_FEEDBACK_RESPONSE.md) |
| How the shortcut was found and removed | [docs/LEAKAGE_FIX_AND_CLEAN_BASELINES.md](docs/LEAKAGE_FIX_AND_CLEAN_BASELINES.md) |
| A friendly, non-technical explanation | [docs/FRIENDLY_PROJECT_EXPLANATION.md](docs/FRIENDLY_PROJECT_EXPLANATION.md) |
| Hard viva questions, answered | [docs/VIVA_QA.md](docs/VIVA_QA.md) |

---

## 🙏 Datasets and credits

* **Edge-IIoTset:** M. A. Ferrag et al., *"Edge-IIoTset: A New Comprehensive Realistic Cyber Security
  Dataset of IoT and IIoT Applications for Centralized and Federated Learning"*, IEEE Access, 2022.
  Kaggle `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`; file `DNN-EdgeIIoT-dataset.csv`.
* **CICIoT2023:** E. C. P. Neto et al., *"CICIoT2023: A real-time dataset and benchmark for large-scale
  attacks in IoT environment"*, Sensors, 2023. Kaggle mirror `dhoogla/ciciotdataset2023` (CC BY-NC-SA 4.0).

Datasets and trained weights are not committed (see `.gitignore`); every result regenerates with the
commands above. Minor project, 2026. Contributors: see the commit history.
