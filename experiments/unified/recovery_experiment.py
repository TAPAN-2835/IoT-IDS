"""Retrain the final CNN-GRU on the RECOVERED data (DDoS_UDP + MITM now included, 22 classes),
seed 42, same architecture (seq_agg_w), sqrt class weights, NO distillation (the old XGBoost teacher
is stale at 20 classes). Does not overwrite any published result or checkpoint. Reports the two
recovered classes' F1 and confirms the other classes hold."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.unified.train_cnn_gru_unified import load, train, predict, labels_and_source
from experiments.unified.train_unified import evaluate

data, classes, *_ = load("random")
print("classes", len(classes), classes, flush=True)
model, info = train(data, classes, "seq_agg_w", seed=42, log_prefix="[recover] ")

y_te, src_te = labels_and_source(data["test"])
pred = predict(model, data["test"], use_agg=True)
res = evaluate(pred, y_te, src_te, classes)

n_edge = len(data["test"]["seq"])
edge_pred, edge_true = pred[:n_edge], data["test"]["y_edge"]
edge_ids = sorted(set(edge_true.tolist()))
perclass = {}
for cid in edge_ids:
    name = classes[cid]
    f1 = f1_score(edge_true == cid, edge_pred == cid, zero_division=0)
    sup = int((edge_true == cid).sum())
    perclass[name] = {"f1": round(float(f1), 3), "test_support": sup}

out = {
    "note": "recovered data (DDoS_UDP+MITM included), seed 42, sqrt weights, no distillation",
    "n_classes": len(classes),
    "best_epoch": info["best_epoch"],
    "Edge-IIoTset": {
        "binary_macro_f1": round(res["Edge-IIoTset"]["binary"]["macro_f1"], 4),
        "detection_rate": round(res["Edge-IIoTset"]["binary"]["detection_rate"], 4),
        "false_alarm_rate": round(res["Edge-IIoTset"]["binary"]["false_alarm_rate"], 4),
        "fine_macro_f1": round(res["Edge-IIoTset"]["fine"]["macro_f1"], 4),
        "per_class_f1": perclass,
    },
    "CICIoT2023": {
        "binary_macro_f1": round(res["CICIoT2023"]["binary"]["macro_f1"], 4),
        "fine_macro_f1": round(res["CICIoT2023"]["fine"]["macro_f1"], 4),
    },
}
print(json.dumps(out, indent=2))
(REPO / "results/paper/recovery_experiment_s42.json").write_text(json.dumps(out, indent=2))
print("\nsaved -> results/paper/recovery_experiment_s42.json")
