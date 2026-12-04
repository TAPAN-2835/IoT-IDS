# IoT Intrusion Detection with an Explainable, Lightweight CNN-GRU — Complete Project Report

*Authors: Anish Patel (23BIT144), Tapan Patel (23BIT158). Every number in this report comes from a committed
result file in `results/`; the exact architecture is `src/models.py: UnifiedCNNGRU`. This document is self-contained —
the modular docs (`ARCHITECTURE.md`, `METHODOLOGY.md`, `RESULTS.md`, `REPRODUCIBILITY.md`, `VIVA_QA.md`) go deeper on
individual parts.*

---

## 1. Scope and motivation — why we did this project

**The problem.** IoT devices — sensors, IP cameras, smart meters, industrial controllers — are everywhere, but they
are *easy to attack* and *too weak to run heavy antivirus/firewall software*. A compromised IoT device becomes part of
a botnet (e.g. Mirai) that launches DDoS attacks. So we need an **Intrusion Detection System (IDS)** that is:

1. **Accurate** — catches attacks, few false alarms.
2. **Lightweight** — small and fast enough to run on a gateway/edge device.
3. **Explainable** — tells *why* it flagged traffic, so a human can trust and act on it.
4. **Honest** — scores that hold up under scrutiny, not inflated by dataset quirks.

**The scope** of this project: build *one* deep-learning IDS that works across *two* different public IoT datasets and
**22 traffic classes** (normal + 21 attack types), audit it rigorously for shortcuts, explain its decisions, and shrink
it to deploy on an edge device.

**Why it matters / our contribution.** Most published IoT-IDS papers report ~99% accuracy and stop there. We found
that this near-100% is often a **shortcut**: a dataset formatting artifact, not real attack detection. The core
contribution of this project is **honesty under audit** — we remove the shortcuts, measure how good a model can
*actually* be, and prove our explanations are faithful. An audited 0.90 that holds is worth more than a fake 1.00.

---

## 2. The key discovery that shaped the project

Re-running the dataset authors' own pipeline on **Edge-IIoTset** gave us **100% accuracy**. That is too good to be
true. We traced it to a single formatting detail:

> Empty protocol fields are written as `"0"` in *normal* captures but `"0.0"` in *attack* captures.

A model can read that punctuation and "detect" attacks without learning anything about attacks. We canonicalised these
tokens, removed per-packet identifiers (IP, ports, packet IDs) and MQTT fields (which identify the *recording session*,
not the attack), and added an **automatic shortcut scan** after every preprocessing step. After cleanup, a single
packet can only be classified to **0.858 Macro-F1** — because **31.9% of attack packets are byte-for-byte identical to
normal packets** (a flood packet looks like a normal packet; only the *rate* is different). That ceiling finding is why
the final model reads **windows of packets**, not single packets.

---

## 3. The datasets — what they are and why we chose them

We deliberately chose **two datasets of different kinds** so one model has to generalise across IoT environments.

| | **Edge-IIoTset** | **CICIoT2023** |
|---|---|---|
| Granularity | **Per-packet** (one row = one packet) | **Per-flow** (one row = a summary of many packets) |
| Size | ~2.2 M packets | ~1.4 M flow records (sampled) |
| Timing info | frame timestamps → we build packet sequences | flow stats (rate, inter-arrival, counts) |
| Attack families | 14 (DDoS variants, scans, injection, malware, MITM…) | 7 categories (DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce) |
| Why we chose it | Classic packet-level IoT benchmark; lets the GRU model *packet order* | Modern flow-level benchmark *with timing*, where attack *types* are learnable |

**Why two datasets?** A single packet cannot show *packet rate*, which is what separates a flood from normal traffic.
Edge-IIoTset gives us raw packets (so we reconstruct timing ourselves into windows); CICIoT2023 already provides
flow-level timing. Training one model on both proves the approach is not tied to one data format — it is a genuinely
**unified** IDS.

**What is inside the dataset (features).** Edge-IIoTset packets carry TCP flags (SYN/ACK/RST/PSH…), protocol presence
(TCP/UDP/ICMP/ARP/HTTP/DNS/Modbus), payload and content lengths, DNS/HTTP fields, and timestamps. CICIoT2023 flows
carry header length, TTL, packet-rate, packet-size statistics (min/max/mean/std/variance), flag counts, and protocol
indicators.

---

## 4. How we classify — attack vs normal, and attack type

The model has **22 output classes** = **Benign** + **14 Edge-IIoTset attacks** + **7 CICIoT2023 categories**:

- Edge attacks: `Backdoor, DDoS_HTTP, DDoS_ICMP, DDoS_TCP, DDoS_UDP, Fingerprinting, MITM, Password, Port_Scanning,
  Ransomware, SQL_injection, Uploading, Vulnerability_scanner, XSS`
- CICIoT2023 categories: `BruteForce, DDoS, DoS, Mirai, Recon, Spoofing, Web`

From one 22-way prediction we derive **both** tasks:

- **Attack vs Normal (binary):** the prediction is "attack" if the top class is **anything except `Benign`**. This is
  the operational alarm.
- **Attack type (fine-grained):** the predicted class *name itself* (e.g. `Mirai`, `DDoS_UDP`). Reported as Macro-F1
  over the per-dataset classes so rare attacks count as much as common ones.

This single-head design means we never train two separate models; the same network answers "is it an attack?" and
"what kind?".

---

## 5. The ML pipeline — every step, as an ML engineer

```
 Raw capture            Audit & clean           Feature engineering          Train                Evaluate & explain      Deploy
 ──────────             ─────────────           ───────────────────          ─────                ──────────────────      ──────
 Edge-IIoTset CSV  ─►   find the "0"/"0.0"  ─►   Edge: 10-packet windows ─►   UnifiedCNNGRU   ─►   test set (used once) ─►  FP16
 (2.2M packets)         shortcut; drop IDs,      (41 pkt feats + 53          focal loss, 3        + per-class, time-      1.55 MB
 CICIoT2023 parquet     MQTT, addresses;         window summaries)           seeds, class         ordered split,          + FastAPI
 (1.4M flows)           canonicalise tokens;     CICIoT2023: 36 strict       weights, Adam +      SHAP + retraining       live demo
                        automatic shortcut       flow features (packet_      cosine decay,        fidelity test
                        scan every run           count shortcut removed)     early stopping
```

Step by step:

1. **Load (low-RAM):** the 1.2 GB CSV is *streamed* in 1 MB blocks; training tensors live on the GPU, so the pipeline
   peaks at ~3.4 GB system RAM.
2. **Audit:** compare how each class writes empty fields → catch the `"0"`/`"0.0"` leak; a shortcut scan flags any
   single feature that predicts the label too well.
3. **Clean:** canonicalise `"0"`/`"0.0"`; drop addresses, ports, per-packet IDs, MQTT, absolute time (they identify the
   capture, not the attack). For CICIoT2023 we use the **strict** feature policy that removes `packet_count` (= window
   size: 10 for benign/recon, 100 for floods — a shortcut) and converts raw flag counts to *fractions*.
4. **Feature engineering.**
   - *Edge-IIoTset:* group packets into **non-overlapping windows of 10 consecutive packets**. Each packet → **41
     numbers** (40 behavioural fields + time-since-previous-packet). Each window also gets **53 summary features**
     (means of the flags, mean/std/max of lengths, packet rate, inter-arrival statistics). Two captures (DDoS_UDP,
     MITM) had a corrupt `frame.time` field — we **recovered** them by ordering their windows by row position and
     imputing the timing from real windows (no shortcut flag), so no attack type is excluded.
   - *CICIoT2023:* each flow → **36 strict flow features** (already a summary; no windowing needed).
5. **Split:** stratified 70/15/15 (train/val/test), seed-controlled, duplicates removed before splitting. A second
   **time-ordered** split (train on the first 70% of each capture, test on the last 15%) checks robustness.
6. **Train:** mixed Edge+CICIoT batches through `UnifiedCNNGRU`; **focal loss (γ=2)** with square-root class weights
   for imbalance; Adam (lr 3e-3) + cosine decay; early stopping on the validation score; **3 seeds (42/7/2024)** so
   results are stable, not lucky. The test set is touched **once**.
7. **Evaluate:** binary + fine Macro-F1 per dataset, per-class F1, detection/false-alarm rates, time-ordered split.
8. **Explain & verify:** SHAP ranks the features behind each decision; a **retraining fidelity test** removes the
   top-5 SHAP features and checks the score drops far more than removing random features.
9. **Deploy:** store weights in FP16 → **1.55 MB**, sub-millisecond per window on one CPU core; a FastAPI dashboard
   serves a live demo.

---

## 6. The model — `UnifiedCNNGRU`

### 6.1 Why a CNN-GRU, and the tech stack

- **CNN (Convolutional Neural Network)** is a *pattern detector*: a small filter slides over the input and fires when
  it sees its pattern (e.g. "three packets of SYN flags with tiny gaps"). It finds **local patterns** across
  neighbouring packets/features.
- **GRU (Gated Recurrent Unit)** is a *memory*: it reads a sequence step by step, carrying a hidden state that
  summarises everything seen so far. It models **order and time** — how traffic evolves across the 10 packets.
- **Together:** the CNN first turns raw packets into higher-level pattern activations, then the GRU follows those
  patterns *through time*. A flood is exactly this: a *pattern* (small identical packets) *sustained over time* (high
  rate). Neither alone captures it; the hybrid does. At our October presentation the GRU ran over positions *inside one
  packet* (no time axis), so CNN-GRU = MLP = plain CNN (all 0.858). Switching to **10-packet windows** is what finally
  gave the GRU a real sequence to model.

**Tech stack:** Python 3.13 · **PyTorch** (the deep-learning model) · XGBoost (a *reference* baseline only, not part of
the model) · SHAP (explanations) · pyarrow/pandas (streaming data) · scikit-learn (metrics/splits) · FastAPI +
three.js (the dashboard & 3D demo).

### 6.2 The architecture (two branches, one shared head)

```
Edge-IIoTset: 10 packets in order                    CICIoT2023: one flow record
(N, 10, 41)  40 behavioural + time-since-prev         (N, 36)  strict flow features
     │                                                     │  unsqueeze → (N, 1, 36)
Conv1D over TIME, 128 filters, kernel 3               Conv1D over FEATURES, 128 filters, kernel 5
BatchNorm → ReLU → Dropout → (N, 10, 128)             BatchNorm → ReLU → MaxPool(2) → (N, 128, 18)
     │                                                     │  → (N, 18, 128)
GRU, 256 units, read packet 1→10                      GRU, 256 units
take state after packet 10 → (N, 256)                 take last state → (N, 256)
     │  + window summary (N,53)→Linear→(N,256)              │
     └── concat (N,512) → Linear → (N,256)                  │
                     ▼                                       ▼
          256-number window summary ──────┬──────── 256-number flow summary
                                          ▼
       SHARED CLASSIFIER:  Linear 256→128 → ReLU → Dropout → Linear 128→22  →  logits
                                          ▼
                         softmax → argmax → one of 22 classes
```

### 6.3 Numbers in / numbers out — a layer-by-layer walkthrough with a REAL example

Below is a **real forward pass** of one held-out **Mirai** flow through the CICIoT2023 branch (captured from the
trained seed-42 model). "In → Out" are actual tensor shapes; "Params" are the exact learnable weights in that layer.

| # | Layer | What it does | Shape **in** | Shape **out** | Params | Param formula |
|---|---|---|---|---|---|---|
| 0 | Input | one flow = 36 features | — | `(1, 36)` | 0 | — |
| 1 | unsqueeze | add a channel axis for Conv1D | `(1, 36)` | `(1, 1, 36)` | 0 | — |
| 2 | **Conv1D** (1→128, k=5) + BN | 128 filters, each reads 5 neighbouring features | `(1, 1, 36)` | `(1, 128, 36)` | 768 + 256 | 1·128·5 + 128 |
| 3 | ReLU → **MaxPool(2)** | keep the strongest of each pair | `(1, 128, 36)` | `(1, 128, 18)` | 0 | — |
| 4 | transpose | put the 18 positions as the sequence | `(1, 128, 18)` | `(1, 18, 128)` | 0 | — |
| 5 | **GRU** (128→256) | read 18 positions, keep a 256-memory | `(1, 18, 128)` | `(1, 18, 256)` | 296,448 | 3·(128·256 + 256·256 + 2·256) |
| 6 | take last state | the window's summary vector | `(1, 18, 256)` | `(1, 256)` | 0 | — |
| 7 | **Linear** 256→128 + ReLU | mix the summary | `(1, 256)` | `(1, 128)` | 32,896 | 256·128 + 128 |
| 8 | **Linear** 128→22 | one score per class | `(1, 128)` | `(1, 22)` | 2,838 | 128·22 + 22 |
| 9 | softmax → argmax | scores → probabilities → label | `(1, 22)` | `(1,)` | 0 | — |

**The GRU parameter count explained:** a GRU has **3 gates** (reset, update, candidate). Each gate has an input weight
(128×256), a recurrent weight (256×256) and two bias vectors (256 each). So
`3 × (128·256 + 256·256 + 256 + 256) = 3 × 98,816 = 296,448`. The two GRUs (Edge + CICIoT2023) are ~75% of the whole
model — that is where the "memory" lives.

**The Edge branch, same idea (shapes by construction):**
`(1,10,41) → transpose (1,41,10) → Conv1D(41→128,k=3) (1,128,10) → transpose (1,10,128) → GRU → last (1,256)`; the
window summary `(1,53) → Linear → (1,256)`; `concat (1,512) → Linear → (1,256)`; then the **same** head → `(1,22)`.

**Total: 790,934 parameters** → **3.1 MB** FP32 / **1.55 MB** FP16.

| Block | Params |
|---|---|
| Edge Conv1D(41→128,k=3) + BN | 15,872 + 256 |
| Edge GRU(128→256) | 296,448 |
| Edge window-summary Linear(53→256) + merge Linear(512→256) | 13,824 + 131,328 |
| CIC Conv1D(1→128,k=5) + BN | 768 + 256 |
| CIC GRU(128→256) | 296,448 |
| Shared head Linear(256→128) + Linear(128→22) | 32,896 + 2,838 |
| **Total** | **790,934** |

### 6.4 How those numbers become a prediction (the real Mirai example)

The 22 output scores (logits) for our real Mirai flow, after softmax, were:

| Class | Probability |
|---|---|
| **Mirai** | **0.9965** ✅ (true label = Mirai) |
| Spoofing | 0.0020 |
| Recon | 0.0013 |
| DDoS | 0.0000 |
| …18 others | ≈ 0 |

So: the 36 input numbers (e.g. standardised `rate = 0.862`, `header_length = −1.805`, `time_to_live = −0.597`) flow
through 128 convolution filters → an 18-step GRU memory → a 256-number summary → 128 → **22 scores**. `argmax` picks
**Mirai (0.9965)**. Because `Mirai ≠ Benign`, the binary alarm is **ATTACK**, and the fine label is **Mirai** — both
from one pass. SHAP then attributes that decision to packet-size statistics and header length (§8).

---

## 7. Why this model is better than the alternatives

We compared the hybrid against simpler and classical models **on the same data**:

- **On single packets**, a plain MLP, a 1D-CNN, a GRU and the CNN-GRU *all* reach 0.858 — because one packet simply
  has no more information (31.9% are identical to normal). This is an honest negative result: on per-packet data the
  hybrid is **not** better, and we say so.
- **On 10-packet windows + flows** (the final setting), the hybrid earns its keep: the CNN extracts packet patterns and
  the GRU models their evolution over time, reaching 0.997 / 0.993 (Edge) and 0.897 / 0.716 (CICIoT2023).
- **vs XGBoost** (our strongest *reference* baseline — we do **not** build on it): XGBoost leads slightly on the
  hardest CICIoT2023 metric (0.757 vs 0.716) but the CNN-GRU is **~14× smaller** (1.55 MB vs 22 MB) and sub-millisecond
  on CPU — the deliberate trade for a deployable, pure deep-learning model.
- **vs reference papers:** they report ~99% without a shortcut check; we reproduced that 100% and showed it comes from
  one formatting column. Our numbers are **audited**.

---

## 8. Explainability and its proof

SHAP (GradientExplainer) explains each "attack" decision:
- **Edge-IIoTset:** TCP PUSH flag, inter-packet time, TCP payload length, UDP/ICMP presence (≈69% from the packet
  sequence, 31% from the window summary).
- **CICIoT2023:** packet-size statistics (max, variance, std, mean) and header length.

**Is the explanation faithful?** We retrained the model after deleting SHAP's top-5 features, and, as controls, after
deleting 5 *random* features (3 draws):

| Retrain without… | Edge-IIoTset score drop | CICIoT2023 score drop |
|---|---|---|
| **SHAP's top 5** | **−0.167** | **−0.052** |
| 5 random features | ~0.000 | −0.011 to −0.021 |

On Edge, SHAP's choice hurts **~800× more** than random — the explanation names what the model truly uses.

---

## 9. Pros, cons and limitations

**Pros**
- One **deployable** model for two IoT environments and 22 classes; **1.55 MB**, sub-ms on a CPU core.
- **Audited**: no single-feature shortcut (best single feature only 0.76 balanced accuracy), no train/test leakage,
  robust under a time-ordered split.
- **Explainable and verified**: SHAP explanations proven faithful by retraining.
- Recovered two attack types (DDoS_UDP, MITM) others exclude — both reach F1 1.000.

**Cons / limitations (stated honestly)**
1. Edge-IIoTset decisions are **per window of 10 packets**, not per packet.
2. On CICIoT2023 the model trails the XGBoost reference on the fine category metric; **Web (0.38)** and
   **BruteForce (0.45)** stay weak for *every* model — a shared **feature ceiling** (a frozen-encoder two-stage head we
   tried actually *lowered* the score by 0.028, confirming the confusion is in the features, not the classifier).
3. Each dataset is recorded in separate captures, so a window never mixes normal + attack traffic; real networks
   interleave them (a planned test).
4. Latency measured on a laptop CPU; no physical Raspberry-Pi / live-NIC test yet.
5. For the recovered DDoS_UDP/MITM, timing features are **imputed** (sampled), so the model detects them from behaviour
   only; MITM has just 18 test windows, so its F1 1.000 is not statistically robust.

---

## 10. Results and evaluation

**Headline (mean of 3 seeds; test set used once)** [`results/paper/unified_cnn_gru.json`]

| Metric | **CNN-GRU (final, focal, pure DL)** | XGBoost (reference only) |
|---|---|---|
| Edge-IIoTset — attack vs normal | **0.997 ± 0.001** (99.8% caught, 0.23% false alarms) | 0.999 |
| Edge-IIoTset — attack type (15 cls) | **0.993 ± 0.001** | 0.995 |
| CICIoT2023 — attack vs normal | **0.897 ± 0.003** | 0.915 |
| CICIoT2023 — category (8 cls) | **0.716 ± 0.001** | 0.757 |
| Size | **1.55 MB** (FP16) | 22 MB |

**Robustness — time-ordered split** (train on first 70% of each capture, test on last 15%): Edge **0.982 / 0.971**,
CICIoT2023 **0.899 / 0.719** — essentially the random-split scores, so the model is not memorising neighbouring
windows.

**Per-class F1 (seed 42).** Edge-IIoTset: every one of the 15 classes ≥ 0.971; the recovered **DDoS_UDP and MITM both
reach 1.000**, as do DDoS_ICMP, DDoS_TCP, Fingerprinting, Port_Scanning. CICIoT2023: Mirai 0.997, DDoS 0.875, Benign
0.857, Spoofing 0.795, DoS 0.706, Recon 0.667, BruteForce 0.449, Web 0.378.

**Audit evidence.** Best single window feature: only **0.76** balanced accuracy (a shortcut would be ~1.0). Test
windows duplicated in training: **0%**. SHAP fidelity: top-5 drop **−0.167** vs ~0 random (Edge).

---

## 11. Conclusion

We built **one explainable, 1.55 MB deep-learning CNN-GRU** that detects intrusions across two IoT datasets and 22
classes, trained purely with focal loss (no XGBoost dependency). Its scores are **audited** (no shortcut, no leakage,
time-ordered-robust) and its explanations are **proven faithful**. The honest headline — ~0.90–0.99 depending on the
task, with every weakness stated — is a far stronger scientific result than the fake 100% the benchmarks invite. The
model is small and fast enough for a real IoT gateway, and the next steps (interleaved-traffic test, on-device
benchmark, richer features for the Web/BruteForce ceiling) are clearly scoped.
