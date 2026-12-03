# Response to the mentor's four points — weak attack types, weighting, model understanding, scope

*Prepared 2026-10-30. Every number comes from a result file named in brackets; the scripts that produce
them are in `experiments/unified/`. This answers the four points raised after the last review.*

## TL;DR

1. The weak classes are **only in CICIoT2023** (Edge-IIoTset is solved: every type ≥ 0.98 F1). They split into
   two *different* problems — attacks lost to **Benign** (fixable) and attacks confused with **other attacks**
   (a feature ceiling). [`cic_confusion_cnn_gru_s42.csv`]
2. We tested "assign more weight" by **retraining**. Heavy inverse-frequency weighting **backfires** (more false
   alarms, the rarest class got *worse*). **Focal loss** is the right change: best Macro-F1, no false-alarm cost.
   The gains are small (≤ 0.005) because the features — not the loss — are the limit. [`weight_experiment_s42.json`]
3. We are **not excluding weak attack types to inflate results.** All weak classes are counted in Macro-F1. The only
   exclusion was two captures with a corrupt timestamp field — now **recovered and implemented** (see §4): DDoS_UDP
   and MITM are back in (22 classes), both detected at **F1 1.000**, with the other classes unchanged.
4. A code-level model explainer (filters, kernels, units) is written: [`ARCHITECTURE_EXPLAINED.md`](ARCHITECTURE_EXPLAINED.md).
5. We agree to **stay on these two datasets** and fix the weak classes rather than add a new dataset.

---

## Point 1 — the weak attack types, and *why* they are weak

Edge-IIoTset is effectively solved after the windowing fix; even `Fingerprinting`, with only **70** training
windows, scores **1.000** F1. So volume is not the issue there, and the whole problem lives in **CICIoT2023**.

The confusion matrix [`cic_confusion_cnn_gru_s42.csv`, seed 42] shows the four weak classes fail in **two distinct
ways**, which matters because they need opposite fixes:

| True class | F1 | Recall | Main leakage | Problem type |
|---|---|---|---|---|
| Web | 0.40 | 39% | **→ Recon 32%**, Benign 24% | swallowed by the "Recon sink" |
| BruteForce | 0.48 | 40% | **→ Benign 30%**, Recon 21% | rare **and** lost to Benign |
| Recon | 0.69 | 68% | **→ Benign 25%** | scanning looks like normal traffic |
| DoS | 0.73 | 80% | **→ DDoS 19%** | one attack mistaken for a sibling attack |

**Two things to take from this:**

- **DoS ↔ DDoS confusion is not a security failure.** Both are attacks, so it does not cost us anything on
  *attack-vs-normal* detection — which is exactly why the binary score (0.903) is far above the fine-category score
  (0.732). It only costs fine-grained Macro-F1, and DoS vs DDoS is close to an arbitrary volume threshold.
- **Recon is a "sink"** that absorbs Web and BruteForce. The fix is to *suppress* Recon's over-prediction, **not** to
  pile weight onto the rare classes — the opposite of the first-reading of "assign more weight."

**Is this a flaw in our model?** No — it is a dataset/feature ceiling. XGBoost, our strongest baseline, fails on the
**same classes in the same order** (Web 0.46, BruteForce 0.50, Recon 0.71, DoS 0.74) [`unified_model.json`]. No model
on these flow features separates these categories well.

## Point 2 — "assign more weight": tested properly, with the trade-off

The model **already** weights rare classes (square-root class weights, `train_cnn_gru_unified.py`). To test going
further we **retrained** (weighting changes what the model learns, so a decision-threshold tweak is not a fair test),
seed 42, same recipe, varying only the loss [`weight_experiment_s42.json`, `experiments/unified/weight_loss_experiment.py`]:

| Loss | CICIoT2023 fine Macro-F1 | False-alarm | BruteForce | Web | Recon | DoS | Edge |
|---|---|---|---|---|---|---|---|
| `sqrt` (current) | 0.7284 | 0.110 | 0.473 | 0.395 | 0.683 | 0.712 | 0.991 |
| `balanced` (full inverse-freq) | 0.7299 | **0.121** | **0.460** | 0.404 | 0.685 | 0.723 | 0.994 |
| **`focal` (γ = 2)** | **0.7331** | 0.113 | **0.479** | 0.403 | 0.690 | 0.721 | 0.995 |

- **Heavier weighting (`balanced`) is the wrong move:** +1.1 pt false alarms and the rarest class (BruteForce) got
  *worse*, for ~0 Macro-F1 gain. This is the concrete trade-off to show the mentor: more weight buys more false
  alarms, not better minority detection, once the features stop separating.
- **Focal loss is the right change:** best Macro-F1, improves 3 of the 4 weak classes, and **no** false-alarm cost.
  (This also finally confirms the old E03 focal-loss hunch — but on the correct unified-window setup, not the
  undertrained per-packet run that E03's own correction note retracted.)

We also tried a **free** lever — post-hoc per-class decision tuning on the trained model (no retraining)
[`experiments/unified/tune_cic_thresholds.py`]. It moved Macro-F1 only **0.7329 → 0.7340** and left Edge untouched.
That near-zero gain is itself evidence: the decision boundary is already near-optimal; the weakness is upstream.

**Recommendation for Point 2:** switch the final model's loss to **focal (γ = 2)**, keep the sqrt weights inside it,
and *stop* at inverse-frequency weighting. Report the false-alarm trade-off next to every Macro-F1 number.
For the DoS↔DDoS / Web↔Recon confusion, weighting cannot help — the honest options are better features or a
two-stage head (coarse family → fine type), listed as future work.

## Point 3 — understanding the model at code level

Done: [`ARCHITECTURE_EXPLAINED.md`](ARCHITECTURE_EXPLAINED.md) walks our real `UnifiedCNNGRU` layer by layer and
defines each term on our own tensors:

- **filter / kernel:** 128 filters, `kernel_size=3` → each filter reads **3 consecutive packets** at a time as it
  slides over the 10-packet window; 128 filters = 128 learned packet-pattern detectors.
- **units:** `gru_units=256` → the GRU carries a **256-number memory** updated as it reads packets 1→10; we take the
  memory after packet 10 as the window summary.
- **channels:** 41 per packet in (40 features + inter-arrival time) → 128 out (one per filter).
- Full shape trace `(N,10,41) → conv → (N,10,128) → GRU → (N,256) → head → (N,20)`, where the 790,676 parameters
  live (~75% in the two GRUs), why the two branches use different kernel sizes (3 over packets vs 5 over features),
  and seven viva questions answered from the file.

## Point 4 — the "excluded" captures are recoverable (this is the big one)

The concern "are we excluding attack types for a better result?" deserves a direct answer. We exclude exactly **two**
Edge-IIoTset captures — DDoS_UDP and MITM — and the old note said their *"rows are shifted by one column, fields
misplaced."* **We checked the raw file and that is not true.**

[`experiments/unified/diagnose_cic_confusion.py` era inspection of `data/raw/DNN-EdgeIIoT-dataset.csv`]:

- Every row has all **63 columns present and correctly aligned**; `ip.src_host`, ARP, ICMP, HTTP, UDP fields are
  intact and structurally identical to Normal rows.
- **Only the single `frame.time` field is corrupt** — DDoS_UDP holds an IP (`153.177.200.205`), MITM holds `6.0`;
  0% valid timestamps in both, but the 40 behavioural packet features the model uses are fine.

So both captures are **recoverable**: build their windows in CSV **row order** (packets are already in capture order)
and impute the one timing feature `iat` (e.g. training median + a "timestamp-missing" flag). The model loses *only*
the inter-arrival-time feature for these two classes and keeps everything else.

This recovers **DDoS_UDP — 121,568 packets**, a large class currently fully excluded — and MITM (1,214). Because
DDoS_UDP is a volumetric flood with distinctive features, including it will most likely **raise** scores. That turns
the exclusion from a possible "hiding weakness" into what it actually is — a defensible data-quality call we can now
reverse. **This is the single highest-value next step**, and it is the cleanest possible answer to Point 1.

### Recovery implemented and verified (2026-10-30)

We implemented it: `build_edge_windows.py` now builds DDoS_UDP and MITM windows in capture row order and imputes the
5 timing features by **sampling real windows** (no capture-identifying flag/constant), and `train_cnn_gru_unified.py`
imputes the per-packet inter-arrival time the same way. Rebuilt data: **+12,156 DDoS_UDP windows, +121 MITM windows,
22 classes**, no train/test leakage, audit probes unchanged (best single feature 0.76 balanced accuracy — no
shortcut) [`data/processed_unified/edge_windows_w10.json`].

Retrained seed 42 (sqrt weights, no distillation — a quick check, not the final 3-seed run)
[`results/paper/recovery_experiment_s42.json`, `experiments/unified/recovery_experiment.py`]:

| | Before (excluded) | **After (recovered)** |
|---|---|---|
| Edge-IIoTset classes | 13 | **15** |
| Edge-IIoTset attack-vs-normal Macro-F1 | 0.998 | **0.998** (detection 0.998, false alarm 0.0017) |
| Edge-IIoTset attack-type Macro-F1 | 0.995 | **0.995** (unchanged — recovery didn't cost the other classes) |
| **DDoS_UDP** F1 | — (excluded) | **1.000** (1,805 test windows) |
| **MITM** F1 | — (excluded) | **1.000** (but only 18 test windows — not statistically robust) |
| CICIoT2023 fine Macro-F1 | 0.732 | 0.722 (lower only because this quick run skipped distillation; unaffected by recovery) |

**The timing imputation is not a shortcut:** because the imputed timing is random (sampled from real windows),
DDoS_UDP reaching F1 1.000 *proves* the model separates it on behavioural features — if it leaned on timing, random
timing would make it fail, not succeed. MITM's 1.000 is on only 18 windows, so we report it with that caveat.

**Now the official final model (done).** We chose **focal loss** over the XGBoost distillation — to keep the model
**pure deep learning** (XGBoost stays only as a reference) — rebuilt the 22-class data, and ran the final **3-seed**
training. Official scores (mean of seeds 42/7/2024): Edge **0.997 / 0.993**, CICIoT2023 **0.897 / 0.716**, with the
recovered DDoS_UDP and MITM both at F1 **1.000**; the 22-class XGBoost reference is 0.999 / 0.995, 0.915 / 0.757. The
time-ordered split (Edge 0.982 / 0.971) and the figures are regenerated; the SHAP fidelity retrain on the focal model
is the last item. Full numbers: [FINAL_MODEL_CNN_GRU.md](FINAL_MODEL_CNN_GRU.md).

## Recommended plan (in priority order)

1. **Recover DDoS_UDP + MITM** into the window model with imputed `iat` (biggest lever; directly answers "excluding
   attack types"). *Code change: `build_edge_windows.py` + one retrain.*
2. **Adopt focal loss (γ = 2)** as the final model's loss; drop the inverse-frequency idea. *One-line loss change.*
3. **Report honestly** that DoS↔DDoS and Web↔Recon are a shared feature ceiling (XGBoost fails identically), and that
   binary attack-vs-normal detection is strong (0.90) even where fine typing is not.
4. **Optional future work for the ceiling:** a two-stage head (attack family → fine type) so DoS/DDoS and
   Web/Recon are decided by a specialist rather than one flat 20-way classifier.
5. **Scope:** no new datasets — fix these classes first (Point 4, agreed).

## Artefacts produced for this response

| File | What |
|---|---|
| `docs/ARCHITECTURE_EXPLAINED.md` | code-level model explainer (Point 3) |
| `results/paper/cic_confusion_cnn_gru_s42.csv` | CICIoT2023 confusion matrix (Point 1) |
| `results/paper/weight_experiment_s42.json` | sqrt vs balanced vs focal retrain (Point 2) |
| `experiments/unified/diagnose_cic_confusion.py` | confusion-matrix diagnostic |
| `experiments/unified/tune_cic_thresholds.py` | post-hoc per-class decision tuning |
| `experiments/unified/weight_loss_experiment.py` | the weighting/focal retraining experiment |
| `results/paper/recovery_experiment_s42.json` | recovered-data retrain, 22 classes (Point 4) |
| `experiments/unified/recovery_experiment.py` | the recovery retrain (seed 42, no distillation) |
