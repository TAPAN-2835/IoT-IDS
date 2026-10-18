# The final model: one CNN-GRU for Edge-IIoTset and CICIoT2023

*Plain-language summary of what we built after the faculty presentation (3 October 2026), why, how, and what it
achieves. Every number comes from a result file in `results/paper/` (named in brackets).*

## 1. In one paragraph

Our final IDS is **one CNN-GRU network** that handles two IoT environments and **20 classes** (normal traffic,
the 12 Edge-IIoTset attacks and the 7 CICIoT2023 attack categories). On Edge-IIoTset it reads the **last 10 packets
in order**, so the GRU finally works on real time steps. It reaches **0.998** Macro-F1 for attack vs normal and
**0.995** for the attack type on Edge-IIoTset (we showed 0.858 and 0.337 at the presentation), **0.903 / 0.732** on
CICIoT2023 (was 0.890 / 0.669), and it is **1.5 MB** with FP16 weights.
[`unified_cnn_gru.json`, mean of 3 seeds]

## 2. Where we were at the presentation, and the two problems

| At the presentation | Problem |
|---|---|
| Honest single-packet score 0.858; 31.9% of attack packets are identical to normal packets | A **ceiling**: no model that sees one packet can do much better |
| CNN-GRU = MLP = 1D-CNN (all 0.858) | The GRU ran over positions *inside one packet's feature vector* — there was no time for it to model, so the "hybrid" added nothing |
| Two separate models for two datasets | Not one deployable system |

## 3. What we changed — what, why and how

| # | What | Why | How |
|---|---|---|---|
| 1 | **Windows of 10 consecutive packets** instead of single packets (Edge-IIoTset) | A single packet lacks timing and context; a short window adds packet rate, time gaps, and the mix of TCP flags, protocols and request types | `experiments/unified/build_edge_windows.py`: the raw CSV is streamed, each packet becomes 40 behavioural fields + the time since the previous packet; addresses, ports, per-packet IDs, MQTT and time of day are **not** used |
| 2 | **The GRU reads packets 1 → 10 in order** | This is what a CNN-GRU is for: the CNN finds patterns across neighbouring packets, the GRU follows them through time | `src/models.py: UnifiedCNNGRU`, Edge branch: Conv1D over time → GRU over time |
| 3 | **One network for both datasets** | One deployable IDS for two IoT environments, one label space | Two input branches (Edge packet sequence; CICIoT2023 flow record) → one shared classifier with 20 outputs; batches mix both datasets |
| 4 | **Architecture chosen on validation only** | Fair comparison; the test set is used once | 5 variants compared (`unified_cnn_gru_search*.json`); the best is the wider sequence + window-summary model |
| 5 | **Knowledge distillation** during training | The CNN-GRU was 0.035 behind XGBoost on CICIoT2023 | XGBoost's *out-of-fold* predictions (each training row predicted by a model that never saw it) are an extra soft target; only the CNN-GRU is kept. +0.01 on CICIoT2023 (`unified_cnn_gru_distill.json`) |
| 6 | **Same audit as before, on the new data** | A higher score must not come from a new shortcut | Best single feature only 0.73 balanced accuracy; no test window repeats a training window; a stricter time-ordered test (§5) |
| 7 | **Two Edge-IIoTset captures left out** of the window model | In DDoS_UDP and MITM the published rows are shifted by one column (`frame.time` holds an IP address): no timestamps, misplaced fields | Documented as a third data problem of the dataset (after the "0"/"0.0" spelling and per-packet IDs) |

## 4. The model

```
Edge-IIoTset: last 10 packets                   CICIoT2023: one flow record
(40 packet fields + time since previous)        (36 flow features)
        │                                                │
 Conv1D over TIME, 128 filters, BN, ReLU         Conv1D over features, 128 filters, MaxPool
        │                                                │
 GRU, 256 units: packet 1 → 10                    GRU, 256 units
        │   + window summary (53 features, Dense)        │
        ▼                                                ▼
     256 numbers ─────────────┬──────────────────── 256 numbers
                              ▼
      shared classifier: Dense 128 → ReLU → Dense 20 → "Benign" or one of 19 attacks
```

* **790,676 parameters** · **3.1 MB** (FP32) · **1.5 MB** with FP16 weights (same scores) [`unified_cnn_gru_deploy.json`]
* **Latency (one laptop CPU thread):** **0.71 ms** per Edge-IIoTset window of 10 packets (≈ 0.07 ms per packet) and
  0.97 ms per CICIoT2023 record on a performance core; 1.56 / 2.23 ms on an efficiency core. FP16 weights give the
  same test scores to four decimals.
* **Output:** every 10 packets a label; "attack vs normal" = not Benign.

## 5. Results (test sets; mean ± SD over seeds 42, 7, 2024)

| | At the presentation (our CNN-GRU) | **Final CNN-GRU** | Unified XGBoost (reference) |
|---|---|---|---|
| Edge-IIoTset attack vs normal | 0.858 | **0.998 ± 0.000** (99.8% of attacks caught, 0.10% false alarms) | 0.999 |
| Edge-IIoTset attack type | 0.337 (15 types, packets) | **0.995 ± 0.001** (13 types, windows) | 0.992 |
| CICIoT2023 attack vs normal | 0.890 | **0.903 ± 0.001** | 0.915 |
| CICIoT2023 attack category | 0.669 | **0.732 ± 0.002** | 0.756 |
| Size | 315 KB (one dataset) | **1.5 MB** (both datasets) | 22 MB compact / 117 MB full |

* **Stricter test** (inside each capture, train on the first 70% of windows, test on the last 15%; seed 42)
  [`unified_cnn_gru_time.json`]: Edge-IIoTset attack vs normal **0.980** (99.1% of attacks caught, 1.6% false
  alarms) and attack type **0.970**; CICIoT2023 unchanged (0.901 / 0.728). The model still works on later, unseen
  traffic of every capture, but it loses more than XGBoost does under this test (XGBoost: 0.995 / 0.973,
  0.4% false alarms). Weakest types here: DDoS_HTTP 0.83 and vulnerability scanning 0.90.
* **Per class, Edge-IIoTset (seed 42):** every attack type ≥ 0.979 F1 (lowest DDoS_HTTP 0.980, XSS 0.990).
* **Per class, CICIoT2023 (seed 42):** Mirai 0.998, DDoS 0.886, Benign 0.866, Spoofing 0.817, DoS 0.725, Recon 0.690,
  BruteForce 0.479, Web 0.402 — the two rare application-level categories remain hard for every model.
* Figure: `paper/figures/unified_scores.png`.

## 6. Explainability

SHAP (GradientExplainer, 500 test samples per dataset) explains the "attack" probability:
* **Edge-IIoTset:** the most important packet fields are the TCP PUSH flag, TCP payload length, the time between
  packets, ICMP and HTTP presence, HTTP GET requests and the SYN/RST flags; **69%** of the attribution comes from
  the packet sequence and 31% from the window summary.
* **Which packet matters:** attribution is spread over all 10 positions (0.029–0.049): the model uses the whole
  window, not one packet.
* **CICIoT2023:** packet-size statistics (max, std, variance, mean), header length, SYN share, TTL, HTTPS.
* **Does SHAP name what the model needs?** We retrained the final model without SHAP's top-5 inputs of each dataset,
  and, as controls, without 5 random inputs (3 draws); with distillation, the teacher was retrained without them
  too, so no removed information could leak back [`unified_cnn_gru_fidelity.json`]:

  | Retrain without… | Edge-IIoTset attack type | CICIoT2023 category |
  |---|---|---|
  | SHAP's top 5 | **−0.180** (attack vs normal −0.142) | **−0.038** |
  | 5 random inputs (mean / worst of 3) | −0.0015 / −0.0032 | −0.015 / −0.022 |

  On Edge-IIoTset SHAP's choice (TCP PUSH flag, payload length, time between packets, ICMP, SYN) hurts **more than
  50× as much** as the worst random set: the explanation names what the model really uses. On CICIoT2023 it passes
  with a smaller margin (1.7×), because its flow features overlap. For comparison, the same test on the unified
  XGBoost gave only −0.007 on Edge-IIoTset — the CNN-GRU's explanations are much more decisive.
* Figure: `paper/figures/unified_shap.png`.

## 7. How it compares

* **With our presentation model:** +0.14 (attack vs normal) and +0.66 (attack type) on Edge-IIoTset; +0.06 on
  CICIoT2023 categories; one model instead of two; the GRU now models time.
* **With XGBoost** (strongest baseline, same data): better on Edge-IIoTset attack types (0.995 vs 0.992), equal on
  Edge-IIoTset attack vs normal, behind on CICIoT2023 (0.903 vs 0.915; 0.732 vs 0.756); **14× smaller and about 3.5×
  faster** than the compact XGBoost (1.5 MB vs 22 MB; 0.71 ms vs 2.6 ms per window on one CPU core).
* **With the reference papers:** they report ~99% on these benchmarks without a shortcut check; we reproduced such a
  score (100%) and showed it comes from one formatting column. Our scores are audited (no single-feature shortcut,
  no duplicates across train/test, time-ordered check) and the explanations are tested by retraining.

## 8. Limitations (say them first)

1. Edge-IIoTset results are **per window of 10 packets**, not per packet; a decision comes every 10 packets.
2. DDoS_UDP and MITM are not in the window model (corrupted rows in the published file).
3. On CICIoT2023 the CNN-GRU is still behind XGBoost, and Web/BruteForce stay weak for every model; its false-alarm
   rate on CICIoT2023 is 12% at the default decision rule (a threshold can be chosen for an acceptable alarm rate).
   Under the time-ordered test on Edge-IIoTset it also falls further than XGBoost (0.980 vs 0.995 attack vs normal).
4. Each dataset was recorded in separate captures, so a window never mixes normal and attack traffic; real
   networks interleave them.
5. We have not compared against a plain MLP on the same windows, so we do not claim that the GRU part alone beats it.
6. Latency was measured on a laptop CPU; no IoT device test yet.

## 9. Reproduce

```bash
python experiments/unified/build_edge_windows.py --window 10
python experiments/unified/train_unified.py                       # XGBoost reference
python experiments/unified/train_cnn_gru_unified.py --mode search  # (+ --round 2)
python experiments/unified/distill_cnn_gru.py --variant seq_agg_w --alphas 0.5 0.8
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --distill 0.8
python experiments/unified/distill_cnn_gru.py --edge-split time --teacher-only
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --distill 0.8 --edge-split time --seeds 42
python experiments/unified/cnn_gru_deploy.py
python experiments/unified/fidelity_cnn_gru.py --variant seq_agg_w
python paper/make_unified_figures.py
```
All runs keep the data on the GPU and stream the raw CSV, so they need little system RAM.
