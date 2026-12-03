# The final model: one CNN-GRU for Edge-IIoTset and CICIoT2023

*Plain-language summary of what we built after the faculty presentation (3 October 2026), why, how, and what it
achieves. Every number comes from a result file in `results/paper/` (named in brackets).*

## 1. In one paragraph

Our final IDS is **one CNN-GRU network** — a **deep-learning** model, and the centrepiece of the project; XGBoost
appears only as a reference baseline, never inside the model. It handles two IoT environments and **22 classes**
(normal traffic, the **14** Edge-IIoTset attacks and the 7 CICIoT2023 attack categories). On Edge-IIoTset it reads
the **last 10 packets in order**, so the GRU works on real time steps. It reaches **0.997** Macro-F1 for attack vs
normal and **0.993** for the attack type on Edge-IIoTset (we showed 0.858 and 0.337 at the presentation), **0.897 /
0.716** on CICIoT2023, and it is **1.55 MB** with FP16 weights. It is trained with **focal loss** (a deep-learning
technique for class imbalance), so it needs no XGBoost teacher to reach these scores.
[`unified_cnn_gru.json`, mean of 3 seeds: 42, 7, 2024]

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
| 3 | **One network for both datasets** | One deployable IDS for two IoT environments, one label space | Two input branches (Edge packet sequence; CICIoT2023 flow record) → one shared classifier with 22 outputs; batches mix both datasets |
| 4 | **Architecture chosen on validation only** | Fair comparison; the test set is used once | 5 variants compared (`unified_cnn_gru_search*.json`); the best is the wider sequence + window-summary model |
| 5 | **Focal loss** for the class imbalance (replaces the earlier XGBoost distillation) | The minority attack types were under-detected; we wanted the deep-learning model to stand on its own, not lean on an XGBoost teacher | Class-weighted focal loss (γ = 2), `--loss focal` in `train_cnn_gru_unified.py`. This keeps the model **pure deep learning**; it costs ~0.016 on the hardest CICIoT2023 metric vs distillation, the deliberate price of not depending on XGBoost (see `docs/MENTOR_FEEDBACK_RESPONSE.md`) |
| 6 | **Same audit as before, on the new data** | A higher score must not come from a new shortcut | Best single feature only 0.76 balanced accuracy; no test window repeats a training window (`edge_windows_w10.json`) |
| 7 | **DDoS_UDP and MITM recovered** (previously left out of the window model) | Their `frame.time` field is corrupt (an IP address / a bare number instead of a timestamp) — but **only** that field | **Verified 2026-10-30:** the rows are *not* column-shifted — all 63 fields are present and aligned and the 40 behavioural packet features are intact; only `frame.time` is bad. So we build their windows in capture **row order** and impute the timing features by **sampling real windows** (no capture-identifying flag, so no shortcut). This adds **DDoS_UDP (+12,156 windows) and MITM (+121)**; both now reach **F1 1.000**. See `docs/MENTOR_FEEDBACK_RESPONSE.md` |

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
      shared classifier: Dense 128 → ReLU → Dense 22 → "Benign" or one of 21 attacks
```

* **≈ 791,000 parameters** · **3.1 MB** (FP32) · **1.55 MB** with FP16 weights (same scores) [`unified_cnn_gru.json`]
* **Latency (one laptop CPU thread):** **0.71 ms** per Edge-IIoTset window of 10 packets (≈ 0.07 ms per packet) and
  0.97 ms per CICIoT2023 record on a performance core; 1.56 / 2.23 ms on an efficiency core. FP16 weights give the
  same test scores to four decimals.
* **Output:** every 10 packets a label; "attack vs normal" = not Benign.

## 5. Results (test sets; mean ± SD over seeds 42, 7, 2024)

| | At the presentation (our CNN-GRU) | **Final CNN-GRU (pure deep learning)** | Unified XGBoost (reference only, 22-class) |
|---|---|---|---|
| Edge-IIoTset attack vs normal | 0.858 | **0.997 ± 0.001** (99.8% of attacks caught, 0.23% false alarms) | 0.999 |
| Edge-IIoTset attack type | 0.337 (15 types, packets) | **0.993 ± 0.001** (15 classes, windows) | 0.995 |
| CICIoT2023 attack vs normal | 0.890 | **0.897 ± 0.003** | 0.915 |
| CICIoT2023 attack category | 0.669 | **0.716 ± 0.001** | 0.757 |
| Size | 315 KB (one dataset) | **1.55 MB** (both datasets, 22 classes) | 22 MB compact / 117 MB full |

The XGBoost reference leads modestly (most on CICIoT2023 category), the deliberate price of a pure deep-learning
model that is **≈14× smaller**. It independently **recovers the same two captures** — DDoS_UDP F1 1.000, MITM 0.971
— which confirms our recovery is a real signal, not an artefact of how the CNN-GRU is trained. [`unified_model.json`]

* **Per class, Edge-IIoTset (seed 42):** every one of the 15 classes ≥ 0.971 F1 (lowest DDoS_HTTP 0.971, XSS 0.981);
  the two **recovered** captures **DDoS_UDP and MITM both reach F1 1.000**, as do DDoS_ICMP, DDoS_TCP, Fingerprinting
  and Port_Scanning.
* **Per class, CICIoT2023 (seed 42):** Mirai 0.997, DDoS 0.875, Benign 0.857, Spoofing 0.795, DoS 0.706, Recon 0.667,
  BruteForce 0.449, Web 0.378 — the two rare application-level categories remain hard for every model (XGBoost fails
  on the same ones; see `docs/MENTOR_FEEDBACK_RESPONSE.md`).
* **Two-stage head — tried, did not help (honest negative result):** a frozen-encoder + per-cluster
  logistic-regression specialist for {DoS, DDoS} and {Web, Recon, BruteForce} **lowered** the CICIoT2023 category
  Macro-F1 by 0.028 (0.716 → 0.688) [`two_stage_head.json`, `experiments/unified/two_stage_head.py`]. On the *same*
  256-d embedding a specialist cannot out-separate the flat head, which shows the confusion lives in the learned
  **representation**, not the classifier — more evidence of a feature ceiling. Separating these would need a stronger
  representation (end-to-end hierarchical training, or richer per-flow features); noted as future work.
* **Stricter time-ordered split** (22-class, focal; train on the first 70% of each capture's windows, test on the
  last 15%) [`unified_cnn_gru_time.json`]: Edge attack-vs-normal **0.982** (99.8% caught, 1.9% false alarms),
  attack-type **0.971**; CICIoT2023 **0.899 / 0.719** — essentially the random-split scores, so the model is not
  merely memorising neighbouring windows.
* The SHAP fidelity retrain (§6) and the figures (`paper/figures/unified_scores.png`, `unified_shap.png`) have been
  regenerated on the 22-class focal model.

## 6. Explainability

SHAP (GradientExplainer, 500 test samples per dataset) explains the "attack" probability of the final 22-class focal
model [`unified_cnn_gru.json` → `explanation`]:
* **Edge-IIoTset:** the most important packet fields are the **TCP PUSH flag, the inter-packet time, TCP payload
  length, and UDP / ICMP presence**; the attribution is split ~69% packet sequence / 31% window summary.
* **Which packet matters:** attribution is spread over all 10 positions — the model uses the whole window, not one packet.
* **CICIoT2023:** **packet-size statistics** (max, variance, std, mean) and **header length** dominate.
* **Does SHAP name what the model needs?** We retrained the final model (focal loss, no distillation) after removing
  SHAP's top-5 inputs of each dataset, and, as controls, without 5 random inputs (3 draws)
  [`unified_cnn_gru_fidelity.json`]:

  | Retrain without… | Edge-IIoTset attack type (score drop) | CICIoT2023 category (score drop) |
  |---|---|---|
  | **SHAP's top 5** | **−0.167** | **−0.052** |
  | 5 random inputs (mean / worst of 3) | ~0.000 / ~0.000 | −0.011 / −0.021 |

  On Edge-IIoTset removing SHAP's choice (PUSH flag, inter-packet time, TCP length, UDP, ICMP) hurts the score about
  **800× more** than removing random inputs — the explanation decisively names what the model uses. On CICIoT2023 it
  still passes but by a smaller margin (~3–5×), because its flow features overlap. Baseline fine Macro-F1 for the test:
  Edge-IIoTset 0.995, CICIoT2023 0.716.
* Figure: `paper/figures/unified_shap.png`.

## 7. How it compares

* **With our presentation model:** +0.14 (attack vs normal) and +0.66 (attack type) on Edge-IIoTset; +0.05 on
  CICIoT2023 categories; one model instead of two; the GRU now models time; two more attack types recovered.
* **With XGBoost** (kept only as a **reference baseline** — we do *not* distil from it): on the 22-class data XGBoost
  leads 0.757 vs 0.716 on the CICIoT2023 category and 0.915 vs 0.897 on CICIoT2023 attack-vs-normal, and is roughly
  even on Edge (0.995 vs 0.993; 0.999 vs 0.997). This gap is the deliberate cost of a pure deep-learning model; in
  return the CNN-GRU is **≈14× smaller** than the compact XGBoost (1.55 MB vs 22 MB) and sub-millisecond per window
  on one CPU core. [`unified_model.json`]
* **With the reference papers:** they report ~99% on these benchmarks without a shortcut check; we reproduced such a
  score (100%) and showed it comes from one formatting column. Our scores are audited (no single-feature shortcut,
  no duplicates across train/test) and the explanations are tested by retraining — this audit honesty is the
  project's main distinguishing contribution.

## 8. Limitations (say them first)

1. Edge-IIoTset results are **per window of 10 packets**, not per packet; a decision comes every 10 packets.
2. For the recovered DDoS_UDP and MITM captures the timing features are **imputed** (sampled from real windows),
   because their `frame.time` is corrupt; the model detects them from behaviour only (both reach F1 1.000). MITM has
   just 18 test windows, so its 1.000 is not statistically robust.
3. On CICIoT2023 the CNN-GRU trails the XGBoost reference on the category metric, and Web / BruteForce stay weak for
   every model, with DoS↔DDoS and Web↔Recon a shared feature ceiling (XGBoost fails on the same classes); the
   CICIoT2023 false-alarm rate is ~10% at the default decision rule (a threshold can be tuned). On the time-ordered
   (stricter) split the 22-class model holds (Edge 0.982 / 0.971, CICIoT2023 0.899 / 0.719).
4. Each dataset was recorded in separate captures, so a window never mixes normal and attack traffic; real
   networks interleave them. (Planned: an interleaved-traffic robustness test.)
5. We have not compared against a plain MLP on the same windows, so we do not claim that the GRU part alone beats it.
6. Latency was measured on a laptop CPU; no IoT device test yet.

## 9. Reproduce

```bash
python experiments/unified/build_edge_windows.py --window 10        # builds 22-class windows (DDoS_UDP + MITM recovered)
python experiments/unified/train_unified.py --skip-cnn              # XGBoost reference only (comparison, not used by the model)
python experiments/unified/train_cnn_gru_unified.py --mode search   # (+ --round 2)
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --loss focal   # the official pure-DL model
python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --loss focal --edge-split time --seeds 42
python experiments/unified/cnn_gru_deploy.py
python experiments/unified/fidelity_cnn_gru.py --variant seq_agg_w
python paper/make_unified_figures.py
```
All runs keep the data on the GPU and stream the raw CSV, so they need little system RAM.
