"""Test the mentor's 'assign more weight' idea by RETRAINING (seed 42), same recipe as the final
model (variant seq_agg_w, distillation alpha 0.8), varying only the classification loss:
  sqrt      - current model's square-root class weights (reproduction / control)
  balanced  - full inverse-frequency weights (sklearn 'balanced'): much heavier on rare classes
  focal     - focal loss (gamma=2) on top of the sqrt weights
Reports CICIoT2023 fine Macro-F1, the four weak classes, detection/false-alarm, and Edge fine
Macro-F1 (must not collapse). One run each, seed 42, so this is directional evidence."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.unified.train_cnn_gru_unified import load, predict, labels_and_source, VARIANTS, TRAIN
from experiments.unified.train_unified import class_weights, evaluate, selection_score
from experiments.unified.distill_cnn_gru import oof_path
from src.models import UnifiedCNNGRU
from experiments.common import device

SEED = 42
GAMMA = 2.0
DISTILL = 0.8
V = VARIANTS["seq_agg_w"]
data, classes, *_ = load("random")
dev = device()
soft_all = torch.as_tensor(np.load(oof_path("random")), device=dev)
CIC = ["BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
benign = classes.index("Benign")


def make_weights(y, K, kind):
    if kind == "balanced":
        counts = np.bincount(y, minlength=K).astype(float)
        w = len(y) / (K * np.maximum(counts, 1))
        return w
    return class_weights(y, K, "sqrt")


def run(kind):
    torch.manual_seed(SEED); np.random.seed(SEED)
    tr, va = data["train"], data["val"]
    K = len(classes)
    model = UnifiedCNNGRU(d_packet=tr["seq"].shape[2], d_cic=tr["cic"].shape[1], num_classes=K,
                          d_agg=tr["agg"].shape[1], conv_filters=V["conv_filters"], gru_units=V["gru_units"],
                          dense_units=V["dense_units"], dropout=TRAIN["dropout"]).to(dev)
    y_tr, _ = labels_and_source(tr)
    w = torch.as_tensor(make_weights(y_tr, K, kind), dtype=torch.float32, device=dev)
    use_focal = kind == "focal"
    opt = torch.optim.Adam(model.parameters(), lr=TRAIN["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TRAIN["epochs"], eta_min=1e-5)
    ye = torch.as_tensor(tr["y_edge"], device=dev); yc = torch.as_tensor(tr["y_cic"], device=dev)
    nE, nC = len(ye), len(yc)
    nb = -(-(nE + nC) // TRAIN["batch"])
    gen = torch.Generator(device=dev).manual_seed(SEED)
    y_va, src_va = labels_and_source(va)
    best = {"score": -1.0, "state": None}
    bad = 0
    for epoch in range(TRAIN["epochs"]):
        model.train()
        pe = torch.randperm(nE, device=dev, generator=gen).tensor_split(nb)
        pc = torch.randperm(nC, device=dev, generator=gen).tensor_split(nb)
        for ie, ic in zip(pe, pc):
            opt.zero_grad()
            logits = model(tr["seq"][ie], tr["agg"][ie], tr["cic"][ic])
            target = torch.cat([ye[ie], yc[ic]])
            if use_focal:
                logp = torch.log_softmax(logits, 1)
                logpt = logp.gather(1, target[:, None]).squeeze(1)
                pt = logpt.exp()
                cls = (-w[target] * (1 - pt).pow(GAMMA) * logpt).mean()
            else:
                cls = nn.functional.cross_entropy(logits, target, weight=w)
            soft = torch.cat([soft_all[ie], soft_all[nE + ic]])
            kd = nn.functional.kl_div(torch.log_softmax(logits, 1), soft, reduction="batchmean")
            loss = (1 - DISTILL) * cls + DISTILL * kd
            loss.backward(); opt.step()
        sched.step()
        res = evaluate(predict(model, va, True), y_va, src_va, classes)
        score = selection_score(res)
        if score > best["score"] + 1e-4:
            best = {"score": score, "epoch": epoch + 1,
                    "state": {k: t.detach().clone() for k, t in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= TRAIN["patience"]:
                break
    model.load_state_dict(best["state"])
    y_te, src_te = labels_and_source(data["test"])
    pred = predict(model, data["test"], True)
    res = evaluate(pred, y_te, src_te, classes)
    # weak-class F1 on CIC
    n_edge = len(data["test"]["seq"]); cic_pred = pred[n_edge:]; cic_true = data["test"]["y_cic"]
    weak = {c: round(f1_score(cic_true == classes.index(c), cic_pred == classes.index(c), zero_division=0), 3) for c in CIC}
    return {
        "best_epoch": best["epoch"],
        "cic_fine_macro_f1": round(res["CICIoT2023"]["fine"]["macro_f1"], 4),
        "cic_detection": round(res["CICIoT2023"]["binary"]["detection_rate"], 4),
        "cic_false_alarm": round(res["CICIoT2023"]["binary"]["false_alarm_rate"], 4),
        "edge_fine_macro_f1": round(res["Edge-IIoTset"]["fine"]["macro_f1"], 4),
        "weak_class_f1": weak,
    }


out = {}
for kind in ("sqrt", "balanced", "focal"):
    t = time.time()
    out[kind] = run(kind)
    out[kind]["minutes"] = round((time.time() - t) / 60, 1)
    print(kind, json.dumps(out[kind]), flush=True)
    torch.cuda.empty_cache()

(ROOT / "results/paper/weight_experiment_s42.json").write_text(json.dumps(out, indent=2))
print("\nsaved -> results/paper/weight_experiment_s42.json")
