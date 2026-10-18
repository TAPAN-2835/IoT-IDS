# One model for both datasets (Edge-IIoTset + CICIoT2023)

*Status: superseded by the final CNN-GRU, see [FINAL_MODEL_CNN_GRU.md](FINAL_MODEL_CNN_GRU.md); this page keeps the XGBoost reference results. Checkpoint of 2026-10-16. Numbers from `results/paper/unified_model.json`,
`unified_model_time.json` and `edge_windows_w10.json`; the compact model, latency and explanation-fidelity
results are in `results/paper/unified_compact.json` once `experiments/unified/compact_and_explain.py` has finished.*

## What changed and why

* **Edge-IIoTset as windows of 10 consecutive packets** (`experiments/unified/build_edge_windows.py`).
  One packet cannot separate the 31.9% of attack packets that are identical to normal ones; a window adds packet
  rate, inter-arrival times, protocol and TCP-flag mix, HTTP request types. No addresses, ports, identifiers, MQTT
  or absolute time are used. Audit of the windows: best single feature 0.73 balanced accuracy (no one-feature
  shortcut), depth-3 tree 0.93, no test window repeats a training window.
* **Excluded:** the DDoS_UDP and MITM captures. Their rows are shifted by one column in the published CSV
  (`frame.time` holds an IP address), so they have no timestamps and their protocol fields are misplaced.
  This is a third data-quality problem of Edge-IIoTset (after the "0"/"0.0" spelling and per-packet IDs).
* **One model, one label space** (`experiments/unified/train_unified.py`): features = [Edge-IIoTset block | CICIoT2023
  block], 20 classes (Benign + 12 Edge-IIoTset attack types + 7 CICIoT2023 attack categories). CICIoT2023 keeps its
  previous train/validation/test rows, so its scores compare directly with CS01–CS05.

## Results (test sets)

| | Before (separate models) | Unified XGBoost | Unified CNN-GRU (3 seeds) |
|---|---|---|---|
| Edge-IIoTset binary Macro-F1 | 0.868 (single packets) | **0.999** (99.9% detected, 0.06% false alarms) | 0.988 ± 0.004 |
| Edge-IIoTset attack types Macro-F1 | 0.429 (15 types, packets) | **0.992** (13 types) | 0.965 ± 0.003 |
| CICIoT2023 binary Macro-F1 | 0.917 | 0.915 | 0.892 ± 0.001 |
| CICIoT2023 8 categories Macro-F1 | 0.752 (CNN-GRU 0.669) | **0.756** | **0.708 ± 0.002** |
| Overall binary accuracy (both test sets) | – | **93.8%** | 92.0% |

* **Stricter check (chronological split inside each capture, test = last 15%):** Edge-IIoTset binary 0.995,
  attack types 0.973 (weakest XSS 0.86). The window result is not an artefact of neighbouring windows.
* **Combining costs nothing:** XGBoost trained on each dataset alone gives Edge-IIoTset 0.986 (attack types) and
  CICIoT2023 0.756; the unified model matches or beats both.
* **CICIoT2023 weak spots:** Web (F1 0.46) and BruteForce (0.50); Mirai and DDoS are easy.

## Deployable size and speed (one CPU thread, per 10-packet window)

| Model | Size | P-core | E-core |
|---|---|---|---|
| Unified XGBoost, full (≈2,000 rounds) | 117 MB | 9.2 ms | 17.6 ms |
| Unified XGBoost, compact (depth 8, 300 rounds) | 22 MB | 2.6 ms | 4.1 ms |
| Unified CNN-GRU, FP16 | 161 KB | 3.4 ms | 9.0 ms |

Compact model: validation score 0.873 vs 0.876 for the full model.

## Explanation fidelity (compact model, retrain without 5 features)

* Edge-IIoTset: SHAP top-5 removed → attack-type Macro-F1 −0.0067; 5 random sets −0.0002 … −0.0048. SHAP's
  choice hurts most, but the margin is small: the window features are redundant.
* CICIoT2023: SHAP top-5 removed → −0.022; 5 random sets −0.0014 … −0.0194. SHAP's choice beats every random set,
  but only narrowly against the strongest: the flow features overlap too (`unified_compact.json`).

## Still to do

1. Finish the CICIoT2023 fidelity controls; read `unified_compact.json`.
2. Decide which model to present: compact XGBoost (most accurate) or CNN-GRU (smallest, the project's model).
3. Add the unified model to `docs/FINAL_RESULTS.md`, the README and (as an extension) the paper.
