# The model, layer by layer — what a filter, a kernel and a unit actually are

*Written for the team and the viva. Everything here is the real architecture in
[`src/models.py`](../src/models.py) (`UnifiedCNNGRU`) with the hyperparameters the final model was
trained with ([`results/experiments/U_cnn_gru_seq_s42/config.json`](../results/experiments/U_cnn_gru_seq_s42/config.json)).
If someone asks "what is a filter / kernel / unit in your model", answer from this file, not from a textbook — the
point is to show understanding at **our** code level and at the generic level.*

## 0. The one-line mental model

One CNN-GRU network, two input branches, one shared classifier over **22 classes**
(Benign + 14 Edge-IIoTset attacks + 7 CICIoT2023 categories). The Edge branch reads a **sequence of 10
consecutive packets**; the CICIoT2023 branch reads **one flow-summary record**. Both branches turn their input into a
**256-number summary vector**, and the same classifier turns that into 22 scores.

**≈791,000 parameters · 3.1 MB (FP32) · 1.55 MB (FP16).**

---

## 1. The vocabulary, defined on our own tensors

| Term | Textbook definition | In *our* Edge branch |
|---|---|---|
| **Filter** (a.k.a. feature map / channel) | A learned pattern detector that slides over the input and outputs a high value where its pattern appears | We have **128 filters**. Each slides over the 10-packet window and fires on one kind of short packet pattern (e.g. "three packets of SYN flags with near-zero gaps"). 128 filters = 128 different learnable patterns, found during training, not hand-written. |
| **Kernel** | The *size* of the window a filter looks at in one step, plus the weights inside it | `kernel_size=3`: each filter looks at **3 consecutive packets at a time**, then slides one packet along. The 3 numbers it multiplies and sums are its *weights* — those are what training learns. |
| **Padding** | Zeros added at the ends so the output is the same length as the input | `padding=kernel_size//2 = 1`: keeps the window length at 10 after the convolution, so packet 1 and packet 10 are not dropped. |
| **Stride** | How far the filter jumps between steps | Default **1** (jump one packet) — we keep all 10 time steps for the GRU to read. |
| **Channels** | How many numbers describe each time step | Input: **41 channels per packet** (40 behavioural fields + time-since-previous-packet). After the conv: **128 channels per packet** (one per filter). |
| **Unit** (GRU) | The length of the recurrent memory vector | `gru_units=256`: the GRU carries a **256-number memory** that it updates as it reads packets 1→10. "256 units" = that memory has 256 slots. |
| **Dense / fully-connected units** | Output size of a linear layer | `dense_units=128`: the classifier squeezes the 256-number summary down to 128, then to 22. |

---

## 2. The Edge-IIoTset branch, with the tensor shape at every step

Input: a batch of windows, shape `(N, 10, 41)` — N windows, 10 packets each, 41 numbers per packet.

```
(N, 10, 41)                 # 10 packets in order, 41 features each
   │  transpose → (N, 41, 10)   Conv1d wants (batch, channels, length)
   ▼
Conv1d(41 → 128, kernel_size=3, padding=1)   # 128 filters, each reads 3 packets at a time
   │  → (N, 128, 10)         # 128 pattern-detectors, still 10 time steps
   │  BatchNorm1d(128)       # rescale each filter's output so training is stable
   │  ReLU                   # keep positive signal, zero the rest (non-linearity)
   │  Dropout(0.2)           # randomly zero 20% of values while training → less overfitting
   ▼  transpose → (N, 10, 128)
GRU(128 → 256 units)         # reads packet 1→10, updating a 256-number memory each step
   │  take the state AFTER packet 10 → (N, 256)   # a summary of the whole window
   ▼
(N, 256)  ── merge with window summary ──┐
                                         │
window summary (N, 53)  →  Linear(53→256) → ReLU → (N, 256)
   │
concat → (N, 512) → Linear(512 → 256) → ReLU → (N, 256)   # final Edge summary
```

**Why this is a real CNN-GRU (and the presentation version was not):** the convolution reads *neighbouring packets*
and the GRU follows the window *through time*. At the presentation the GRU ran over positions *inside one packet's
feature vector*, so there was no time axis to model and CNN-GRU = MLP = 1D-CNN (all 0.858). Moving to 10-packet windows
is what gave the GRU something to do.

---

## 3. The CICIoT2023 branch

These records are flow summaries with **no packet order**, so there is no time axis. The branch keeps the original
design: convolution over the **36 feature positions**, treated as a 1-channel signal.

```
(N, 36)  →  unsqueeze → (N, 1, 36)
   ▼
Conv1d(1 → 128, kernel_size=5, padding=2)   # wider kernel (5) because features, not packets
   │  BatchNorm1d(128) → ReLU → MaxPool1d(2) → Dropout(0.2)
   │  → (N, 128, 18)        # MaxPool halves the length: keeps the strongest response in each pair
   ▼  transpose → (N, 18, 128)
GRU(128 → 256 units)  →  state after the last position → (N, 256)   # CICIoT2023 summary
```

`cic_kernel_size=5` (vs 3 on Edge): a flow record's feature *positions* are not time steps, so a wider kernel that
mixes 5 neighbouring features works better here. This is the kind of "why this number" an examiner will ask for.

---

## 4. The shared classifier (the head)

Both branches output a `(N, 256)` summary. **The same head** turns it into 22 class scores:

```
(N, 256) → Linear(256 → 128) → ReLU → Dropout(0.2) → Linear(128 → 22) → logits
```

`argmax` over the 22 logits gives the predicted class; "attack vs normal" = *not* Benign. Sharing the head is what
makes this **one** model for both datasets instead of two.

---

## 5. Where the ≈791,000 parameters live (so you can explain the size)

| Block | Rough parameter count | Why |
|---|---|---|
| Edge Conv1d(41→128, k=3) | 41·128·3 + 128 ≈ 15.9k | filters × kernel width × input channels |
| Edge GRU(128→256) | 3·(256·128 + 256·256 + 256) ≈ 295k | GRU has 3 gates, each a full weight matrix |
| Edge agg Linear(53→256) + merge Linear(512→256) | ≈ 13.8k + 131k | window-summary path |
| CIC Conv1d(1→128, k=5) | 1·128·5 + 128 ≈ 0.8k | 1 input channel |
| CIC GRU(128→256) | ≈ 295k | same gate structure |
| Head Linear(256→128) + Linear(128→22) | ≈ 32.9k + 2.8k | classifier |

The two GRUs dominate (~590k of ~790k). That is the honest answer to "why 1.55 MB and not smaller": most of the budget
is the recurrent memory that lets the model follow a window through time.

---

## 6. The three knobs we tuned, and what each one trades

| Knob | Code | Bigger = | We chose | Because |
|---|---|---|---|---|
| `conv_filters` | number of patterns the CNN can detect | more patterns, more params/compute | 128 | validation score plateaued past 128 |
| `gru_units` | size of the recurrent memory | longer-range memory, more params | 256 | best validation, still 1.55 MB |
| `dense_units` | width of the classifier | more mixing before the 22 outputs | 128 | enough for 22 classes |

Chosen on the **validation set only** across 5 variants (`unified_cnn_gru_search*.json`); the test set is used once.
That is why we can report the test numbers as honest.

---

## 7. Likely viva questions, answered from this file

- **"What is a filter / kernel in your model?"** → §1, with our numbers: 128 filters, kernel size 3 = 3 packets per step.
- **"What does a GRU unit mean, and why 256?"** → §1 and §6: a 256-slot memory updated per packet; 256 was the best
  validation trade-off and keeps the model at 1.55 MB.
- **"Why is it a CNN-GRU and not just a CNN?"** → §2: the GRU models the order of the 10 packets; without the window
  the hybrid added nothing (the presentation result).
- **"Why a different kernel on the two branches?"** → §3: Edge has a time axis (k=3 over packets); CICIoT2023 has
  feature positions (k=5 over features).
- **"Where do the parameters go?"** → §5: ~75% in the two GRUs.
