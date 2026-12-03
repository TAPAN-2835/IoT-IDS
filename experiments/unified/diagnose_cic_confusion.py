"""Diagnostic: CICIoT2023 confusion matrix + per-class precision/recall for the final CNN-GRU
(seed 42 checkpoint). Inference only, no retraining. Separates 'scarce' from 'confusable'."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.unified.train_cnn_gru_unified import load, predict, VARIANTS
from src.models import UnifiedCNNGRU
from experiments.common import device

CKPT = ROOT / "results/experiments/U_cnn_gru_seq_s42/best_model.pt"
VAR = VARIANTS["seq_agg_w"]

data, classes, agg_names, cic_names = load("random")
dev = device()
tr = data["train"]
model = UnifiedCNNGRU(d_packet=tr["seq"].shape[2], d_cic=tr["cic"].shape[1], num_classes=len(classes),
                      d_agg=tr["agg"].shape[1], conv_filters=VAR["conv_filters"], gru_units=VAR["gru_units"],
                      dense_units=VAR["dense_units"], dropout=0.2).to(dev)
model.load_state_dict(torch.load(CKPT, map_location=dev))
model.eval()

te = data["test"]
pred = predict(model, te, use_agg=True)
n_edge = len(te["seq"])
cic_pred = pred[n_edge:]            # predictions for the CIC test rows
cic_true = te["y_cic"]

# CIC label space = Benign + the 7 categories
CIC = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
cic_ids = [classes.index(c) for c in CIC]

cm = confusion_matrix(cic_true, cic_pred, labels=cic_ids)
row_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

print("\n=== CICIoT2023 confusion matrix (row = TRUE class, % of that class's test rows) ===")
head = "true\\pred".ljust(12) + "".join(c[:9].rjust(10) for c in CIC)
print(head)
for i, c in enumerate(CIC):
    print(c.ljust(12) + "".join(f"{row_norm[i, j]*100:9.1f}%" for j in range(len(CIC))))

prec, rec, f1, sup = precision_recall_fscore_support(cic_true, cic_pred, labels=cic_ids, zero_division=0)
print("\n=== Per-class precision / recall / F1 (test) ===")
print("class".ljust(12) + "prec".rjust(8) + "recall".rjust(9) + "f1".rjust(8) + "support".rjust(10))
for i, c in enumerate(CIC):
    print(c.ljust(12) + f"{prec[i]:8.3f}{rec[i]:9.3f}{f1[i]:8.3f}{sup[i]:10d}")

print("\n=== For each weak class: where its errors go (top leaks) ===")
for i, c in enumerate(CIC):
    if f1[i] >= 0.85:
        continue
    leaks = sorted(((row_norm[i, j], CIC[j]) for j in range(len(CIC)) if j != i), reverse=True)[:3]
    recall_pct = row_norm[i, i] * 100
    leak_str = ", ".join(f"{name} {p*100:.0f}%" for p, name in leaks if p > 0.02)
    print(f"  {c:11s} caught {recall_pct:4.0f}% of itself; leaks → {leak_str}")

# save a CSV for the repo / mentor
import csv
out = ROOT / "results/paper/cic_confusion_cnn_gru_s42.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["true\\pred"] + CIC)
    for i, c in enumerate(CIC):
        w.writerow([c] + [int(cm[i, j]) for j in range(len(CIC))])
print(f"\nsaved counts → {out}")
