# Technical Viva Q&A

Consolidated defense questions and verified, evidence-backed answers covering the paper-ready **Stage A** single-packet/flow audit (`paper/main.tex`) and the exploratory **Stage B** sequence extension (`UnifiedCNNGRU`).

---

### 1. "Your first results were 100%. Why should we trust anything now?"
Because we treated 100% as a red flag and found its exact cause: Edge-IIoTset writes empty string protocol fields as `"0"` in Normal traffic and `"0.0"` in attack traffic (`dns.qry.name.len`: 1,613,798 vs 603,331, zero overlap). After canonicalizing `"0"`/`"0.0"`, removing 7 per-packet IDs, and dropping `mqtt.*`, single-feature balanced accuracy drops from `1.00` to `0.70`, and our honest single-packet score is `0.8584`.  
**Evidence:** `results/audit/empty_token_audit.csv`, `results/figures/fig1_fake_vs_honest.png`.

### 2. "How do you know the model isn't still cheating somewhere?"
Four checks: (1) automated single-feature stump & depth-3 tree scans after every preprocessing run; (2) removing MQTT changes binary F1 by only `0.0004` (`0.8579 → 0.8575`); (3) results hold across 3 random seeds (`0.8584 / 0.8583 / 0.8582`) and a chronological time-ordered split for `UnifiedCNNGRU` (`0.980 / 0.970`); (4) retraining SHAP fidelity proves reliance on behavioral TCP/rate features. We say "every shortcut our audit detected is removed," never "leakage-free."

### 3. "On single packets, 35% of attacks are missed. Isn't that weak for an IDS?"
We measured why (`audit_ceiling.py`). The 1.55M training rows collapse to only **11,122 distinct feature patterns**, and **31.91%** of test attack packets are mathematically identical to mostly-Normal packets (background traffic in file-level-labelled captures). Even an oracle lookup table detects only **67.46%** (`0.53%` FPR); our models detect **65.3%–67.3%**, sitting directly at the data ceiling. Moving to flow data (CICIoT2023) or 10-packet windows (`UnifiedCNNGRU`) cuts misses to ~7% and ~0.2%, respectively.  
**Evidence:** `results/audit/detection_ceiling.json`, `results/figures/fig5_detection_ceiling.png`.

### 4. "Can't you just lower the classification threshold to catch more attacks?"
We tested validation-calibrated FPR thresholds (`run_operating_points.py`). On single-packet Edge-IIoTset, raising false alarms to `6.6%` only lifts detection from `65.3%` to `73.3%` because identical packets cannot be separated. On CICIoT2023, the curve is smooth: at `≤ 1%` false alarms, CNN-GRU still catches `82.3%` (XGBoost `86.6%`).

### 5. "Your single-packet CNN-GRU ties with a simple MLP (0.858). Why use CNN-GRU?"
On single-packet tabular rows (**Stage A**), we report honestly that `MLP` (24 KB), `1D-CNN`, `GRU`, and `CNN-GRU` all tie at `0.858` because there is no time axis. In our exploratory **Stage B** extension (`UnifiedCNNGRU`), feeding **10 consecutive packets** yields **0.998** binary and **0.995** attack-type Macro-F1 (**0.980 / 0.970** on 1-seed chronological split). However, a windowed-MLP ablation on the same 10-packet windows has not been run yet, so we explicitly do **not** claim GRU superiority over an MLP on windows until that control is completed.

### 6. "XGBoost is slightly higher on tabular features (0.868 vs 0.858; 0.756 vs 0.732 on CICIoT2023). Why keep the neural model?"
We include XGBoost as a strong baseline so the comparison is fair. On single-packet features, a depth-20 Decision Tree (`0.872`, 31.6 KB) or XGBoost (`0.868`, 492 KB) wins on CPU speed. On the exploratory **Stage B** 20-class task, **`UnifiedCNNGRU` (1.5 MB FP16-stored weights, 0.71 ms/window cast to FP32 on CPU)** is ~14× smaller and ~3.7× faster than compact XGBoost (`22 MB`, `2.6 ms`), slightly beats XGBoost on Edge-IIoTset attack types (`0.995 vs 0.992`), and exhibits stronger retraining SHAP fidelity (`−0.180` vs `−0.007` across 3 vs 5 random controls).

### 7. "Is SHAP trustworthy? Plots can look convincing and still be wrong."
That is why we verified fidelity by **retraining from scratch** (`B5`, `shap_fidelity.json`, `unified_cnn_gru_fidelity.json`). Removing the top-5 SHAP features drops single-packet CNN-GRU Macro-F1 **0.8584 → 0.6049** (`−0.2535`), whereas 20 random 5-feature removals average **0.0001 ± 0.0001**. On `UnifiedCNNGRU`, removing Edge SHAP's top-5 drops fine F1 by **−0.180** (>50× the worst random draw). We also showed inference-time zeroing (`B2`) exaggerates drops (`0.620`) and global LIME (`B7`) fails retraining fidelity (`−0.0001`).

### 8. "Earlier you said MQTT features drove detection. What changed?"
Early SHAP plots stripped `_0` and `_0.0` suffixes, collapsing `mqtt.topic_0` and `mqtt.topic_0.0` into `"mqtt.topic"` and hiding the empty-field serialization bug. After fixing `"0"`/`"0.0"` and removing `mqtt.*`, top attributions are genuine TCP behavior (`tcp.flags`, `rst`, `ack`, `tcp.len`, `fin`).

### 9. "Why is single-packet attack-type classification so weak on Edge-IIoTset (0.337)?"
Floods and scans (`DDoS_UDP`, `Port_Scanning`) are defined by packet **rate**, which a single packet cannot represent (`udp.time_delta` is `0` for every attack row). Switching to flow features (CICIoT2023) lifts CNN-GRU to `0.675` (`0.669` 3-seed mean) with `rate` ranked high by SHAP, and switching Edge-IIoTset to 10-packet windows (`UnifiedCNNGRU`) lifts attack-type Macro-F1 to **0.995**.

### 10. "Why did you add CICIoT2023? Is that cherry-picking?"
No—Edge-IIoTset remained primary, and CICIoT2023 tested whether the 0.858 ceiling was caused by the model or missing rate/timing features. We ran the exact same audit on CICIoT2023, found and removed a second hidden leak (`packet_count = 10` for Benign/Recon vs `100` for DDoS/DoS/Mirai), removed 87,418 duplicates before splitting, and confirmed results held (`0.9166 → 0.9165`).

### 11. "Did Focal Loss help with class imbalance?"
No—our earlier `E03` claim came from undertrained 5-epoch models. Redoing the comparison at 15 epochs across 3 seeds (`L_strict_*`) proved **square-root inverse-frequency weights (`0.337 ± 0.033`)** beat both Focal Loss (`0.253 ± 0.008`) and Cross-Entropy (`0.238 ± 0.020`) on every seed, while raw inverse-frequency weights collapsed (`0.0156`).

### 12. "Why did you exclude `DDoS_UDP` and `MITM` from the 10-packet `UnifiedCNNGRU`?"
During window construction (`experiments/unified/build_edge_windows.py`), we uncovered a third Edge-IIoTset data defect: rows for `DDoS_UDP` and `MITM` in `DNN-EdgeIIoT-dataset.csv` are column-shifted so `frame.time` contains an IP address and protocol fields are misplaced. We excluded those two captures rather than feeding corrupted timestamps into `iat`.

### 13. "Why did CPU latency numbers change from ~6.5 ms to 0.88 ms / 0.71 ms?"
Unpinned single-thread benchmarks (`edge_benchmark.json`: `6.45 ms` CNN-GRU, `0.84 ms` XGBoost) varied up to 5× across P-cores and E-cores on the hybrid Intel i7-14650HX CPU (`claims_check.md` A10). Pinning one thread explicitly (`pareto.csv`, `unified_cnn_gru_deploy.py`) gives deterministic P-core (`0.87 ms` single-pkt FP16; `0.71 ms` 10-pkt unified FP16) and E-core (`2.30 ms` / `1.56 ms`) timings.

### 14. "Can this actually run on an IoT device?"
Storage and compute footprints fit gateway budgets (**159.5 KB** FP16 single-packet; **1.5 MB** FP16 unified; `<1 ms` on a pinned laptop P-core), and INT8 on GRU+Linear is avoided because it costs `7.6` Macro-F1 points. However, **we have not yet benchmarked on physical Raspberry-Pi / ARM hardware or live NIC packet streams**—we state that honestly as future work.

### 15. "What haven't you tested yet on exploratory Stage B (`UnifiedCNNGRU`)?"
(1) A plain MLP control baseline on flattened 10-packet Edge-IIoTset windows; (2) 3-seed replication on the chronological `split_time` partition and expanded random fidelity draws (`10–20` instead of `3`); (3) decoupling XGBoost teacher early stopping from the global validation split; (4) windows mixing benign and attack packets (lab captures are single-class per file); (5) physical Raspberry-Pi deployment; and (6) recovering column-shifted `DDoS_UDP` and `MITM` CSV rows.

---

## Phrases to Avoid in Viva
- *"Our model is 100% accurate / leakage-free / deployed on IoT hardware."*
- *"Single-packet CNN-GRU outperforms MLP / XGBoost."*
- *"SHAP proves MQTT drives detection."*
- *"Focal loss solved our multiclass imbalance."*
