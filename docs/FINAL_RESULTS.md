# Final Results: Explainable Lightweight IDS for IoT

*Presentation-era snapshot (2026-10-03), kept for history. Every number here comes from a committed
result file named next to each table.*

> **⚠️ Superseded for the final model.** The current, authoritative model is the **22-class focal
> CNN-GRU** described in **[FINAL_MODEL_CNN_GRU.md](FINAL_MODEL_CNN_GRU.md)**. Sections 1–10 below are the
> clean per-packet audit (still valid as the foundation); section 11 has been updated to the final numbers.
> Where any older number here differs, FINAL_MODEL_CNN_GRU.md wins.

---

## 1. Problem statement

IoT devices are easy to attack and too weak to run heavy security software. Goal: an intrusion
detection system (IDS) that is

1. **accurate**: detects attacks with few false alarms,
2. **explainable**: shows *why* it raised an alarm, and
3. **lightweight**: small and fast enough for an IoT gateway.

Proposed model: hybrid **CNN-GRU** (1D convolution then a GRU) with **SHAP** explanations.
Main dataset: **Edge-IIoTset** (2,219,201 packets, Normal + 14 attack types). Second dataset:
**CICIoT2023** (flow-level, 33 attacks in 7 categories + Benign).

---

## 2. What went wrong first: the 100% accuracy was fake

All first models (Random Forest, CNN, GRU, CNN-GRU) scored **100%** on Normal vs Attack. We
investigated instead of celebrating.

**Root cause:** the dataset writes an empty protocol field as `"0"` in the Normal captures and as
`"0.0"` in the attack captures. After one-hot encoding these become different columns, so one
column alone gives away the label.

| Empty `dns.qry.name.len` written as | Normal rows | Attack rows |
|---|---|---|
| `"0"` | 1,613,798 | 0 |
| `"0.0"` | 0 | 603,331 |

The same holds for `mqtt.topic`, `mqtt.protoname`, `mqtt.conack.flags`; the HTTP columns use
`"0"` only for web attacks (leaking the attack *type*). Evidence: `results/audit/empty_token_audit.csv`
(`python audit_shortcuts.py --raw`).

Removing MQTT features (the earlier "fix") did **not** help, because the DNS column carries the
same artifact. SHAP plots had hidden it by stripping the `_0` / `_0.0` suffix from feature names.

---

## 3. What we did, and why

| Step | What | Why |
|---|---|---|
| 1 | Canonicalised numeric-looking text (`"0"` = `"0.0"`) before encoding | Removes the formatting shortcut |
| 2 | Strict feature policy: removed 7 per-packet identifiers (`tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, `icmp.seq_le`, `udp.stream`) | They identify the capture file, not attack behaviour |
| 3 | Removed all `mqtt.*` fields as a check | Every MQTT packet in the dataset is Normal |
| 4 | Automatic shortcut scans (single-feature stumps, depth-3 tree) | Detects any remaining one-feature giveaway |
| 5 | Guards: processed-data fingerprint; training and SHAP refuse mismatched data | An earlier SHAP plot explained a model with the wrong inputs |
| 6 | GPU training with data held on the GPU; streaming, low-RAM preprocessing | Runs on the laptop (≈8 s/epoch vs ≈31 s; preprocessing peak 6.1 → 3.4 GB RAM) |
| 7 | 3 random seeds for every comparison; thresholds chosen on validation only | Results must be stable and the test set untouched |

---

## 4. Results on Edge-IIoTset (strict features, no MQTT: final setting)

**Binary (Normal vs Attack)**, test set, `results/experiment_registry.csv`:

| Model | Macro-F1 | Accuracy | False alarms | Attacks detected | ROC-AUC |
|---|---|---|---|---|---|
| Original pipeline (leaky) | 1.000 | 100% | 0% | 100% | - |
| **CNN-GRU (tuned, ours)** | **0.858** | **90.0%** | **0.7%** | **65.3%** | 0.904 |
| XGBoost (GPU) | 0.868 | 90.7% | 0.6% | 67.3% | 0.917 |

Figure: `results/figures/fig1_fake_vs_honest.png`

**Robustness checks**

* Without MQTT vs with MQTT: 0.8575 vs 0.8579, so the MQTT shortcut is not used.
* 3 seeds (tuned CNN-GRU): 0.8584 / 0.8583 / 0.8582.
* Optuna, 20 trials: best validation 0.8596; test 0.858, same as untuned. Tuning cannot help.

**Why the score stops at ~0.86: a measured ceiling** (`results/audit/detection_ceiling.json`,
`python audit_ceiling.py`)

* The 1,553,440 training packets contain only **11,122 distinct feature patterns**.
* **31.9% of attack packets** have exactly the same features as patterns that are mostly Normal.
* Even a perfect "memorise every pattern" classifier detects only **67.5%** of attacks (at 0.5%
  false alarms). Our models detect 65.3% (CNN-GRU) and 67.3% (XGBoost): **they are at the ceiling**.

Figure: `results/figures/fig5_detection_ceiling.png`

**Detection vs false-alarm trade-off** (`results/operating_points.csv`, thresholds chosen on
validation): on Edge-IIoTset, lowering the threshold raises detection to 73.3% at 6.6% false
alarms (CNN-GRU), because the remaining attacks are indistinguishable from Normal packets.

**Is the hybrid needed? Ablation**, same training settings, 3 seeds each:

| Model | Macro-F1 (mean) | Parameters | File size |
|---|---|---|---|
| MLP | 0.858 | 5,441 | 24 KB |
| 1D-CNN | 0.858 | 25,857 | 106 KB |
| GRU | 0.858 | 24,577 | 99 KB |
| CNN-GRU (tuned) | 0.858 | 79,169 | 315 KB |
| XGBoost | 0.868 | 226 trees | 492 KB |

Honest finding: on these per-packet features **the hybrid gives no accuracy gain**; all networks hit
the same ceiling. Figure: `results/figures/fig3_model_comparison.png`

**Explainability, and proof that it is faithful** (`results/shap_fidelity.json`)

* SHAP top features (final CNN-GRU): `tcp.flags`, `tcp.connection.rst`, `tcp.flags.ack`,
  `tcp.len`, `tcp.connection.fin`: real TCP behaviour.
* Retrain without the **top-5 SHAP features**: Macro-F1 **0.858 → 0.605** (−0.253).
* Retrain without **5 random features**: 0.858 → 0.858 (−0.0001).
* So SHAP identifies what the model really depends on. Figure: `results/figures/fig2_shap_fidelity.png`

**Edge deployment** (1 CPU thread pinned to one core of the i7-14650HX laptop CPU; `results/paper/pareto.csv`, B10)

The CPU is hybrid: one thread is 2-3x slower on an efficiency (E) core than on a performance (P) core, and the
earlier unpinned timings (6.4 ms for the CNN-GRU, 0.8 ms for XGBoost) varied by up to 5x between runs, so
latency is now always measured pinned (claim check A10 re-measures it independently).

| Version | Macro-F1 | Size | Latency per packet, P-core / E-core | Throughput (P-core) |
|---|---|---|---|---|
| Decision tree (depth 20) | **0.872** | 32 KB | **0.04 / 0.09 ms** | 8.7 M rows/s |
| LightGBM | 0.871 | 676 KB | 0.03 / 0.08 ms | 231 k rows/s |
| XGBoost | 0.868 | 492 KB | 0.14 / 0.38 ms | 139 k rows/s |
| MLP | 0.858 | 24 KB | 0.05 / 0.17 ms | 4.0 M rows/s |
| CNN-GRU FP32 | 0.858 | 315 KB | 0.88 / 2.32 ms | 10.5 k rows/s |
| **CNN-GRU FP16 weights** | **0.858** | **159 KB** | 0.87 / 2.30 ms | 10.4 k rows/s |
| CNN-GRU INT8 (GRU + Linear) | 0.782 | 88 KB | not re-measured pinned | |

FP16 halves the CNN-GRU's size with no loss; INT8 on the GRU costs 7.6 points. On these per-packet features a
small decision tree is both the most accurate and one of the fastest models: with ~11k distinct feature vectors it
effectively stores the lookup table of the detection ceiling.

**Attack-type classification (14 classes + Normal)** on Edge-IIoTset strict features is weak:
XGBoost 0.429 Macro-F1, CNN-GRU 0.337 ± 0.033 (best loss). Loss study over 3 seeds: sqrt class
weights 0.337 > focal 0.253 > cross-entropy 0.238. Floods and scans (DDoS_UDP, Port_Scanning) are
defined by packet *rate*, which a single packet cannot show, and the dataset has no timing for
attack packets (`udp.time_delta` is 0 for every attack row).

---

## 5. Second dataset: CICIoT2023 (flow-level, with rate and timing)

Prepared with the same honest pipeline (`run_ciciot.py --policy strict`):

* Kaggle `dhoogla/ciciotdataset2023` (46.8M rows, kept outside OneDrive); capped sample of 1.41M
  rows (≤ 40k per attack label, 400k Benign), **87,418 duplicates removed** (87,417 with the flow features) before splitting.
* `source_file` removed (it names the capture, i.e. the label).
* **Second hidden shortcut found and removed:** `packet_count` is the feature-extraction window
  size: always 10 for Benign/Recon and 100 for DDoS/DoS/Mirai; `total_sum = packet_count ×
  mean_packet_size`. Both dropped; flag counts turned into fractions of the window.
* Shortcut scan after the fix: best single feature 0.85 (binary), depth-3 tree 0.85; no giveaway.
* No attack row shares its exact features with a mostly-Benign pattern (ceiling not limiting).

| Task | Model | Macro-F1 | Notes |
|---|---|---|---|
| Benign vs Attack | XGBoost | **0.917** | detects 93.4% of attacks, 8.4% false alarms; ROC-AUC 0.979 |
| Benign vs Attack | CNN-GRU | **0.890** | detects 90.4%, 9.6% false alarms (validation-tuned threshold); ROC-AUC 0.966 |
| 8 categories | XGBoost | **0.752** | |
| 8 categories | CNN-GRU, sqrt weights | **0.675** | cross-entropy: 0.620 |

* Removing the window artifacts barely changed the scores (binary 0.9166 → 0.9165), so they hold.
* At ≤ 1% false alarms (threshold on validation): XGBoost detects 86.6%, CNN-GRU 82.3%.
* SHAP (CNN-GRU): `header_length`, `ack_count_frac`, **`rate`**, `https`, `arp`: timing/rate
  information now matters, as expected.
* Edge-IIoTset vs CICIoT2023 (CNN-GRU): binary 0.86 → 0.89, categories 0.34 → 0.68.
  Figure: `results/figures/fig4_datasets.png`

---

## 6. Contribution

1. **Found and removed hidden shortcuts in two public IoT datasets** (the `"0"`/`"0.0"` artifact in
   Edge-IIoTset; the window-size artifact in CICIoT2023) that make models look perfect.
2. **Measured the detection ceiling** of packet-level Edge-IIoTset and showed our model reaches it.
3. **Tested explanation fidelity by retraining** with random controls, not just SHAP plots: SHAP and permutation
   importance pass, a global LIME ranking does not, and zeroing at inference overstates importance (section 10).
4. **Honest, reproducible evaluation**: 3 seeds, fair ablation against simpler models, validation-
   only thresholds, tested edge deployment, GPU pipeline that runs on a laptop.

---

## 7. Limitations (state them before faculty do)

* On per-packet features, the CNN-GRU is not better than an MLP or XGBoost.
* About a third of Edge-IIoTset attack packets are indistinguishable from normal ones.
* The GRU sees no real time dimension (each row is processed alone).
* Attack-type detection needs flow/timing data; rare classes (Web, BruteForce) remain weak.
* Single train/test split per dataset (random, stratified); no cross-dataset test yet.

## 8. Next steps (to fully meet the problem statement)

| Gap | Plan |
|---|---|
| Missed attacks on packet data | Use flow-level data (CICIoT2023) as the main setting; choose thresholds by acceptable false-alarm rate |
| Hybrid gives no gain | Give the GRU real sequences: consecutive flow windows per device/connection, so it can learn how traffic changes over time |
| Weak rare classes | Sqrt class weights (already +0.06), targeted oversampling of Web/BruteForce |
| Generalisation | Cross-dataset test (train on one dataset, test on another with shared features) |
| Deployment | FP16 model on a Raspberry-Pi-class device; live demo via the dashboard predict API |

---

## 9. How to reproduce

```bash
python audit_shortcuts.py --raw                                   # artifact evidence
python run_clean_baselines.py --policy strict_no_mqtt --stage binary
python run_tune_cnn_gru.py --trials 20 --prefix F                  # tuning + 3 seeds
python run_final_studies.py                                        # ablation, SHAP, fidelity, edge
python run_operating_points.py && python audit_ceiling.py
python run_ciciot.py --policy strict                               # CICIoT2023
python make_figures.py                                             # results/figures/*.png
python watch_dashboard.py                                          # live progress (other window)
```
Long runs: `python run_queue.py "<script> <args>" ...` keeps Windows awake; keep the lid open.

---

## 10. Results of the reference-paper experiments (Task 1)

> **Correction (2026-10-13).** An earlier version of this section listed numbers for B1-B11 that
> were not produced by experiments: most experiment scripts only wrote fixed placeholder values
> (e.g. `events_detected: 0.95`) and the figures were empty files. Those numbers and files were
> removed. Every experiment now has a real script in `experiments/`, and this section is filled
> only from the result files it produces (`results/paper/*.json`).

Each experiment's script is in `experiments/`, its numbers in `results/paper/<name>.json` (with the
git commit and data fingerprint it ran on), its figure in `paper/figures/`. Edge-IIoTset numbers are on the
`strict_no_mqtt` binary test split unless stated.

### Shortcuts in other people's pipelines (RQ1)

| # | Experiment | Result |
|---|---|---|
| B1 | Ferrag et al. pipeline re-run (`ferrag_replication.json`) | **Reproduced**: 100.00% binary (reported 99.99%), 94.31% 15-class (reported 94.67%). A single one-hot column (`mqtt.topic=0.0`) alone reaches balanced accuracy 1.00. With the "0"/"0.0" fix: XGBoost 0.961 (per-packet IDs `tcp.seq`/`tcp.ack` still in). With our strict features, 99.3% of rows are exact duplicates: de-duplicating leaves 16,085 rows (XGBoost 0.952); keeping duplicates gives 0.868, the same as our main pipeline. |
| B3 | Munilla-style "all raw features" (`munilla_style.json`) | All 61 columns: XGBoost Macro-F1 1.000; **8 of the top-10 TreeSHAP features are shortcuts** (`dns.qry.name.len` spelling ×14 the next feature, 3 MQTT fields, an IP, `tcp.ack_raw`, 2 ports). Cleaned features: 0.867, top features are TCP behaviour; top-10 Jaccard 0.05. |
| B4 | UNSW-NB15 official split (`unsw_audit.json`) | No single-feature shortcut: best stump `state` 0.77 (`sttl` 0.74). XGBoost uses TTL most (`sttl` first; TTL fields 38% of SHAP) but removing TTL changes Macro-F1 only 0.8644 → 0.8623 (→ 0.8622 also without `stcpb/dtcpb`). 10.4% of test rows have an exact copy in the training file. |

### Explanations (RQ3)

| # | Experiment | Result |
|---|---|---|
| B5 | Retraining fidelity, 3 explainers vs 30 random sets (`fidelity_methods.json`) | Macro-F1 drop: permutation top-5 **0.314**, SHAP top-5 **0.253**, XGBoost-gain top-5 **0.113**; 20 random sets 0.0001 ± 0.0001 (max 0.0005); 10 random numeric sets 0.0007 ± 0.0004 (max 0.0013). SHAP is faithful (≫ every random set) but permutation importance is more so. The SHAP rerun reproduces A9 exactly (0.6049). |
| B2 | Zeroing at inference vs retraining (`fidelity_zero_vs_retrain.json`) | SHAP top-5 zeroed to the mean: drop 0.328; to the min (MinMax zero, the method of Udurume et al.): **0.620**; retrained: 0.253. Zeroing makes random sets look important (0.018 ± 0.025, max 0.066 vs ~0 retrained) and squeezes the explainers together (0.55–0.62 at min). Rank agreement with retraining over 33 sets: Spearman 0.34 (mean) / 0.37 (min). |
| B6 | SHAP stability (`shap_stability.json`) | Across 3 seeds: top-10 Jaccard 0.77 ± 0.09, full-ranking Spearman 0.995; bootstrap Jaccard 0.93; explainer randomness 1.00. CNN-GRU SHAP vs XGBoost TreeSHAP: Spearman 0.69, top-10 Jaccard 0.54. |
| B7 | LIME vs SHAP (`lime_vs_shap.json`) | Per packet LIME and SHAP share 1.1 of their top-5 features; global top-10 Jaccard 0.11. **LIME's global top-5 (rare one-hot categories) is not faithful**: removing them changes Macro-F1 by 0.0001, like random features. LIME 0.28 s, SHAP 0.58 s per packet (GPU). |

### Operation and robustness (RQ4)

| # | Experiment | Result |
|---|---|---|
| B9 | Event-level detection (`event_level.json`) | Capture order is preserved (one block per traffic type; MITM and DDoS_UDP have no timestamps). All 16 attack sessions detected; first flagged test packet a median 8.9 s (max 43 s) after the start. Alert rule "≥3 flagged packets per 60 s": 88% of attack windows alerted, **17 false alerts per hour** on Normal traffic. |
| B10 | Accuracy vs speed vs size, 1 thread pinned to one core (`pareto.csv`) | **Decision tree (depth 20): Macro-F1 0.872, 0.04 ms (0.09 ms on an efficiency core), 32 KB** — the best and one of the fastest. LightGBM 0.871 / 0.03 ms / 676 KB; XGBoost 0.868 / 0.14 ms / 492 KB; MLP 0.858 / 0.05 ms / 24 KB; CNN-GRU 0.858 / 0.88 ms (2.32 ms E-core) / 315 KB (FP16: 159 KB, same F1), 21x the tree; logistic regression 0.807. With ~11k distinct feature vectors a deep tree is effectively the lookup table of the ceiling analysis. |
| B11 | FGSM/PGD (`adversarial.json`) | All 51 inputs perturbed (not physically realisable), PGD ε=0.1 SD: CNN-GRU 0.349, MLP 0.305. Only continuous fields: CNN-GRU 0.757, MLP 0.804 (CNN-GRU 0.104 at ε=0.5). Neither network is consistently more robust. XGBoost collapses on tiny shifts of any kind (all inputs −0.001 SD → 0.21): its split thresholds sit exactly on the discrete feature values, so a deployment must reproduce preprocessing exactly. |
| B8 | Per-class mean ± SD over 3 seeds (`perclass_mean_sd.csv`) | CICIoT2023, 8 categories: XGBoost 0.752 ± 0.000 (deterministic without subsampling), CNN-GRU (sqrt weights) 0.669 ± 0.005; Mirai ~1.00 F1, weakest Web (0.43 / 0.29) and BruteForce (0.51 / 0.37). Edge-IIoTset, 15 types (CNN-GRU, sqrt weights) 0.337 ± 0.033: only DDoS-ICMP/TCP, vulnerability scanning and Normal are recognisable per packet; most application-layer types are near 0 F1. |

### Claim check (Part A)

`results/paper/claims_check.md` re-checks every claim (A1–A13) from code and data: **13 of 13 PASS** after the
corrections below. The first run found 9 PASS and 4 FAIL: A2 was a bug in the check; A7, A11 and A12 were small
errors in the claims, and a later run showed that A10's latency was not reproducible. All are corrected in the docs
and each correction is noted in the check's output:

* A7: Uploading 71% (not 70%) and DDoS_HTTP 67% (not 68%) of rows hidden; 1 of 43,287 flood packets hidden
  (not 0); the 94% refers to the eight application-layer attack types (the five named alone give 81%).
* A11: focal loss 0.253 (mean 0.25347), not 0.254.
* A12: `packet_count` is 10/100 in ≥99.4% of windows (not "every row"); the strict build removed 87,418
  duplicates (87,417 was the flow-feature build).
* A10: the edge latency (6.4 ms CNN-GRU, 0.8 ms XGBoost) came from unpinned timing at below-normal priority on a
  hybrid CPU and varied up to 5x between runs; latency is now measured pinned to a performance core and an
  efficiency core (table in section 4), and the claim check re-measures it independently.

---

## 11. Final model: one CNN-GRU for both datasets (after the presentation)

Single packets have a ceiling (section 4). The final model classifies **windows of 10 consecutive packets**, reads them
in order with the CNN-GRU, and covers **Edge-IIoTset and CICIoT2023 in one network with 22 classes**, trained with
**focal loss** (pure deep learning — XGBoost is only a reference). Full write-up: [FINAL_MODEL_CNN_GRU.md](FINAL_MODEL_CNN_GRU.md).

| Test Macro-F1 (mean of 3 seeds) | Before (presentation) | **Final CNN-GRU** | XGBoost (reference) |
|---|---|---|---|
| Edge-IIoTset attack vs normal | 0.858 | **0.997** | 0.999 |
| Edge-IIoTset attack type | 0.337 | **0.993** | 0.995 |
| CICIoT2023 attack vs normal | 0.890 | **0.897** | 0.915 |
| CICIoT2023 attack category | 0.669 | **0.716** | 0.757 |

1.55 MB (FP16), sub-millisecond per 10-packet window on one CPU core. Stricter time-ordered test: Edge-IIoTset
0.982 / 0.971, CICIoT2023 0.899 / 0.719. The **DDoS_UDP and MITM captures are now recovered** (only their `frame.time`
field was corrupt, not the whole row) and both reach **F1 1.000**. Result files: `results/paper/unified_cnn_gru*.json`.
