"""Post-hoc per-class decision tuning on the existing seed-42 checkpoint (NO retraining).
We add a per-class bias to the 7 CICIoT2023 attack logits, chosen by coordinate ascent on the
VALIDATION set to maximise CICIoT2023 fine Macro-F1, then apply it unchanged to the test set.
Benign and Edge-IIoTset logits are left untouched, so Edge decisions should barely move.
Reports the trade-off: fine Macro-F1 gain vs attack-vs-normal false-alarm rate."""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.unified.train_cnn_gru_unified import load, VARIANTS
from src.models import UnifiedCNNGRU
from experiments.common import device

VAR = VARIANTS["seq_agg_w"]
data, classes, *_ = load("random")
dev = device()
tr = data["train"]
model = UnifiedCNNGRU(d_packet=tr["seq"].shape[2], d_cic=tr["cic"].shape[1], num_classes=len(classes),
                      d_agg=tr["agg"].shape[1], conv_filters=VAR["conv_filters"], gru_units=VAR["gru_units"],
                      dense_units=VAR["dense_units"], dropout=0.2).to(dev)
model.load_state_dict(torch.load(ROOT / "results/experiments/U_cnn_gru_seq_s42/best_model.pt", map_location=dev))
model.eval()

CIC = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
benign = classes.index("Benign")
attack_ids = [classes.index(c) for c in CIC if c != "Benign"]


@torch.no_grad()
def logits(cic, chunk=16384):
    out = [model(None, None, cic[i:i + chunk]).cpu().numpy() for i in range(0, len(cic), chunk)]
    return np.concatenate(out)


@torch.no_grad()
def edge_logits(seq, agg, chunk=16384):
    out = [model(seq[i:i + chunk], agg[i:i + chunk], None).cpu().numpy() for i in range(0, len(seq), chunk)]
    return np.concatenate(out)


Lv, yv = logits(data["val"]["cic"]), data["val"]["y_cic"]
Lt, yt = logits(data["test"]["cic"]), data["test"]["y_cic"]
cic_label_ids = [classes.index(c) for c in CIC]


def cic_macro(L, y, bias):
    pred = (L + bias).argmax(1)
    return f1_score(y, pred, labels=cic_label_ids, average="macro", zero_division=0)


def binary_rates(L, y, bias):
    pred = (L + bias).argmax(1)
    bt, bp = (y != benign).astype(int), (pred != benign).astype(int)
    tp = ((bt == 1) & (bp == 1)).sum(); fn = ((bt == 1) & (bp == 0)).sum()
    fp = ((bt == 0) & (bp == 1)).sum(); tn = ((bt == 0) & (bp == 0)).sum()
    det = tp / (tp + fn) if tp + fn else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    return det, far


bias = np.zeros(len(classes), np.float32)
grid = np.round(np.arange(-3.0, 3.01, 0.25), 2)
print(f"baseline val CIC fine Macro-F1 = {cic_macro(Lv, yv, bias):.4f}")
for it in range(3):
    improved = False
    for cid in attack_ids:
        best_b, best_s = bias[cid], cic_macro(Lv, yv, bias)
        for b in grid:
            trial = bias.copy(); trial[cid] = b
            s = cic_macro(Lv, yv, trial)
            if s > best_s + 1e-5:
                best_s, best_b = s, b
        if best_b != bias[cid]:
            bias[cid] = best_b; improved = True
    print(f"  pass {it+1}: val CIC Macro-F1 = {cic_macro(Lv, yv, bias):.4f}")
    if not improved:
        break

print("\nchosen per-class bias (CIC attacks):",
      {classes[c]: float(bias[c]) for c in attack_ids if bias[c] != 0})

print("\n=== TEST, CICIoT2023 ===")
print(f"  fine Macro-F1:  {cic_macro(Lt, yt, np.zeros_like(bias)):.4f}  ->  {cic_macro(Lt, yt, bias):.4f}")
det0, far0 = binary_rates(Lt, yt, np.zeros_like(bias)); det1, far1 = binary_rates(Lt, yt, bias)
print(f"  detection rate: {det0:.4f}  ->  {det1:.4f}")
print(f"  false-alarm:    {far0:.4f}  ->  {far1:.4f}")
print("  per-class F1 (base -> tuned):")
p0, p1 = Lt.argmax(1), (Lt + bias).argmax(1)
for c in CIC:
    cid = classes.index(c)
    f0 = f1_score((yt == cid), (p0 == cid), zero_division=0)
    f1v = f1_score((yt == cid), (p1 == cid), zero_division=0)
    print(f"    {c:11s} {f0:.3f} -> {f1v:.3f}")

# confirm Edge is barely affected (shared Benign untouched; CIC-attack bias could in principle steal Edge rows)
Le = edge_logits(data["test"]["seq"], data["test"]["agg"])
ye = data["test"]["y_edge"]
edge_ids = sorted(set(ye.tolist()))
e0 = f1_score(ye, Le.argmax(1), labels=edge_ids, average="macro", zero_division=0)
e1 = f1_score(ye, (Le + bias).argmax(1), labels=edge_ids, average="macro", zero_division=0)
print(f"\n=== TEST, Edge-IIoTset fine Macro-F1 (should be ~unchanged): {e0:.4f} -> {e1:.4f} ===")
