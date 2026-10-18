"""
One model for both datasets: Edge-IIoTset (10-packet windows) + CICIoT2023 (flow windows).

Feature vector = [Edge-IIoTset block (53) | CICIoT2023 block (36)]; a record fills its own
block and leaves the other missing (NaN for XGBoost; 0 plus a source flag for the networks).
Labels = one label space of 20 classes: Benign (Edge Normal + CIC Benign), the 12
Edge-IIoTset attack types and the 7 CICIoT2023 attack categories. Binary and category
scores per dataset are derived from it.

Splits: CICIoT2023 keeps its existing train/validation/test rows (so its scores compare
directly with CS01-CS05); Edge-IIoTset windows use their stratified random split
(--edge-split time: the chronological split inside each capture instead).

Models (GPU):
  XGBoost   small validation grid (depth, class weighting); selection on validation
            only, by the mean of the two datasets' fine-label Macro-F1
  CNN-GRU   the project's architecture (tuned settings), sqrt class weights, seeds 42/7/2024
  separate  XGBoost on each dataset alone, same settings (does combining help?)
Explanation: exact TreeSHAP of the unified XGBoost on test samples of each dataset.

Writes results/paper/unified_model[_time].json and saves the unified XGBoost model to
results/experiments/U_xgb_unified[_time]/model.ubj.

Usage:
    python experiments/unified/train_unified.py                  # random split (main)
    python experiments/unified/train_unified.py --edge-split time
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow: release freed buffers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import src.config as cfg
from experiments.common import (SEEDS, Timer, device, load_labels, load_record, load_split_tensor, save_result,
                                to_numpy)
from src.ciciot import CICIOT_STRICT_DIR
from src.models import CNN_GRU

EDGE_PATH = cfg.DATA_DIR / "processed_unified" / "edge_windows_w10.parquet"
CIC_DIR = CICIOT_STRICT_DIR / "category"
EDGE_CATEGORY = {"Backdoor": "Malware", "Ransomware": "Malware", "DDoS_HTTP": "DDoS", "DDoS_ICMP": "DDoS",
                 "DDoS_TCP": "DDoS", "Fingerprinting": "Recon", "Port_Scanning": "Recon",
                 "Vulnerability_scanner": "Recon", "Password": "BruteForce", "SQL_injection": "Web", "XSS": "Web",
                 "Uploading": "Web", "Benign": "Benign"}
GRID = [{"max_depth": d, "weighting": w} for d in (8, 10) for w in ("none", "sqrt")]
CHUNK = 200_000


# ── data ───────────────────────────────────────────────────────────────────────

def load_unified(edge_split: str):
    dev = device()
    edge_meta = json.loads(EDGE_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    edge_feats = edge_meta["features"]
    table = pq.read_table(EDGE_PATH, columns=["attack_type", f"split_{edge_split}"])
    e_type = np.array(["Benign" if t == "Normal" else t for t in table.column(0).to_pylist()])
    e_split = np.array(table.column(1).to_pylist())
    E = torch.empty((len(e_type), len(edge_feats)), dtype=torch.float32, device=dev)
    for j, c in enumerate(edge_feats):  # column by column straight to the GPU
        E[:, j] = torch.from_numpy(np.array(pq.read_table(EDGE_PATH, columns=[c]).column(0).to_numpy(),
                                            dtype=np.float32)).to(dev)
    cic_meta = json.loads((CIC_DIR / "metadata.json").read_text(encoding="utf-8"))
    cic_feats = cic_meta["feature_names"]
    names = [cic_meta["label_mapping"][str(i)] for i in range(cic_meta["n_classes"])]
    classes = ["Benign"] + sorted(set(e_type) - {"Benign"}) + sorted(set(names) - {"Benign"})
    cidx = {c: i for i, c in enumerate(classes)}
    nE, nC = len(edge_feats), len(cic_feats)
    data = {}
    for split in ("train", "val", "test"):
        m = e_split == split
        Xe = E[torch.as_tensor(np.flatnonzero(m), device=dev)]
        Xc = load_split_tensor(split, dev, data_dir=CIC_DIR)
        yc = np.array([cidx[names[i]] for i in load_labels(split, data_dir=CIC_DIR)])
        nan_e = torch.full((len(Xe), nC), float("nan"), device=dev)
        nan_c = torch.full((len(Xc), nE), float("nan"), device=dev)
        X = torch.cat([torch.cat([Xe, nan_e], 1), torch.cat([nan_c, Xc], 1)])
        y = np.concatenate([[cidx[t] for t in e_type[m]], yc]).astype(np.int64)
        src = np.concatenate([np.zeros(len(Xe), np.int8), np.ones(len(Xc), np.int8)])  # 0 Edge, 1 CIC
        data[split] = (X, y, src)
        del Xe, Xc, nan_e, nan_c
    del E
    torch.cuda.empty_cache()
    return data, classes, [f"edge:{f}" for f in edge_feats] + [f"cic:{f}" for f in cic_feats]


def class_weights(y, n_classes, kind):
    if kind == "none":
        return np.ones(n_classes)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return np.sqrt(len(y) / (n_classes * np.maximum(counts, 1)))


# ── metrics ────────────────────────────────────────────────────────────────────

def evaluate(pred, y, src, classes):
    """Per-dataset binary / fine / category scores and overall scores from 20-class predictions."""
    benign = classes.index("Benign")
    cat = lambda i: EDGE_CATEGORY.get(classes[i], classes[i])
    out = {}
    for name, s in (("Edge-IIoTset", 0), ("CICIoT2023", 1)):
        m = src == s
        if not m.any():  # a single-dataset model
            continue
        yt, yp = y[m], pred[m]
        bt, bp = (yt != benign).astype(int), (yp != benign).astype(int)
        tn, fp, fn, tp = confusion_matrix(bt, bp, labels=[0, 1]).ravel()
        labels = sorted(set(yt))
        ct, cp = np.array([cat(i) for i in yt]), np.array([cat(i) for i in yp])
        out[name] = {
            "test_rows": int(m.sum()),
            "binary": {"macro_f1": float(f1_score(bt, bp, average="macro")), "accuracy": float(accuracy_score(bt, bp)),
                       "detection_rate": float(tp / (tp + fn)), "false_alarm_rate": float(fp / (fp + tn))},
            "fine": {"n_classes": len(labels), "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro")),
                     "accuracy": float(accuracy_score(yt, yp)),
                     "per_class_f1": dict(zip([classes[i] for i in labels],
                                              f1_score(yt, yp, labels=labels, average=None).round(4).tolist()))},
            "category": {"macro_f1": float(f1_score(ct, cp, labels=sorted(set(ct)), average="macro")),
                         "accuracy": float(accuracy_score(ct, cp))},
        }
    bt, bp = (y != benign).astype(int), (pred != benign).astype(int)
    out["overall"] = {"fine_accuracy": float(accuracy_score(y, pred)),
                      "fine_macro_f1": float(f1_score(y, pred, average="macro")),
                      "binary_accuracy": float(accuracy_score(bt, bp)),
                      "binary_macro_f1": float(f1_score(bt, bp, average="macro"))}
    return out


def selection_score(res):
    return (res["Edge-IIoTset"]["fine"]["macro_f1"] + res["CICIoT2023"]["fine"]["macro_f1"]) / 2


# ── XGBoost ────────────────────────────────────────────────────────────────────

class Chunks(xgb.DataIter):
    def __init__(self, X, y, w=None):
        self.X, self.y, self.w, self.pos = X, y, w, 0
        super().__init__()

    def next(self, input_data):
        if self.pos >= len(self.X):
            return 0
        sl = slice(self.pos, self.pos + CHUNK)
        input_data(data=to_numpy(self.X[sl]), label=self.y[sl], weight=None if self.w is None else self.w[sl])
        self.pos += CHUNK
        return 1

    def reset(self):
        self.pos = 0


def xgb_proba(booster, X):
    return np.concatenate([booster.predict(xgb.DMatrix(to_numpy(X[i:i + CHUNK])),
                                           iteration_range=(0, booster.best_iteration + 1))
                           for i in range(0, len(X), CHUNK)])


def train_xgb(data, n_classes, cfg_, feature_mask=None, seed=42):
    (Xtr, ytr, _), (Xva, yva, _) = data["train"], data["val"]
    if feature_mask is not None:
        Xtr, Xva = Xtr[:, feature_mask], Xva[:, feature_mask]
    w = class_weights(ytr, n_classes, cfg_["weighting"])[ytr]
    params = {"objective": "multi:softprob", "num_class": n_classes, "tree_method": "hist", "device": "cuda",
              "max_depth": cfg_["max_depth"], "learning_rate": 0.1, "eval_metric": "mlogloss", "seed": seed,
              "max_bin": 256}
    dtrain = xgb.QuantileDMatrix(Chunks(Xtr, ytr, w))
    dval = xgb.QuantileDMatrix(Chunks(Xva, yva), ref=dtrain)
    booster = xgb.train(params, dtrain, num_boost_round=2000, evals=[(dval, "val")], early_stopping_rounds=50,
                        verbose_eval=False)
    del dtrain, dval
    return booster


# ── CNN-GRU ────────────────────────────────────────────────────────────────────

def nn_inputs(data, edge_cols):
    """NaN -> 0 after standardising the Edge block on its training rows; plus a source flag."""
    Xtr, _, src_tr = data["train"]
    e = torch.as_tensor(src_tr == 0, device=Xtr.device)
    mu = Xtr[e][:, edge_cols].mean(0)
    sd = Xtr[e][:, edge_cols].std(0).clamp(min=1e-6)
    out = {}
    for split, (X, y, src) in data.items():
        Z = X.clone()
        Z[:, edge_cols] = (Z[:, edge_cols] - mu) / sd
        Z = torch.nan_to_num(Z, nan=0.0)
        flag = torch.as_tensor(src == 0, device=X.device, dtype=torch.float32)[:, None]
        out[split] = (torch.cat([Z, flag], 1), y, src)
    return out


def train_cnn_gru(nd, n_classes, seed, epochs=30, patience=5):
    best = json.load(open(cfg.EXPERIMENTS_DIR / "F_strict_no_mqtt_binary_tuning" / "best_params.json"))
    kw = {k: best[k] for k in ("conv_filters", "kernel_size", "gru_units", "dense_units", "dropout")}
    torch.manual_seed(seed)
    dev = device()
    (Xtr, ytr, _), (Xva, yva, _) = nd["train"], nd["val"]
    model = CNN_GRU(Xtr.shape[1], n_classes, **kw).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=best["learning_rate"])
    w = torch.as_tensor(class_weights(ytr, n_classes, "sqrt"), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    ytr_t, yva_t = torch.as_tensor(ytr, device=dev), torch.as_tensor(yva, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    best_loss, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xtr), device=dev, generator=gen).split(best["batch_size"]):
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(Xva[i:i + 16384]), yva_t[i:i + 16384]).item() * len(yva_t[i:i + 16384])
                     for i in range(0, len(Xva), 16384)) / len(Xva)
        if vl < best_loss - 1e-4:
            best_loss, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, epoch + 1


@torch.no_grad()
def nn_predict(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 16384]).argmax(1) for i in range(0, len(X), 16384)]).cpu().numpy()


# ── explanation ────────────────────────────────────────────────────────────────

def treeshap_top(booster, data, names, classes, n=3000, k=10):
    """Mean |TreeSHAP| toward the Benign-vs-attack decision (Benign class output), per dataset."""
    X, _, src = data["test"]
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    benign = classes.index("Benign")
    out = {}
    for name, s in (("Edge-IIoTset", 0), ("CICIoT2023", 1)):
        rows = rng.choice(np.flatnonzero(src == s), size=min(n, int((src == s).sum())), replace=False)
        contrib = booster.predict(xgb.DMatrix(to_numpy(X[torch.as_tensor(rows, device=X.device)])),
                                  pred_contribs=True, iteration_range=(0, booster.best_iteration + 1))
        imp = np.abs(contrib[:, benign, :-1]).mean(0)  # (features,) for the Benign logit
        order = np.argsort(-imp)[:k]
        out[name] = [{"feature": names[i], "mean_abs_shap": float(imp[i])} for i in order]
    return out


# ── main ───────────────────────────────────────────────────────────────────────

def previous_best():
    rec = lambda e: load_record(e)["macro_f1"]
    perclass = json.load(open(cfg.RESULTS_DIR / "paper" / "perclass_mean_sd.json", encoding="utf-8"))["models"]
    return {
        "Edge-IIoTset (single packets)": {
            "binary_macro_f1": {"XGBoost": rec("N01_xgb_binary_strict_nomqtt"),
                                "CNN-GRU": rec("F_strict_no_mqtt_binary_best_s42")},
            "attack_type_15_macro_f1": {"XGBoost": rec("S03_xgb_multiclass_strict"),
                                        "CNN-GRU": float(np.mean([rec(f"L_strict_sqrt_weighted_s{s}") for s in SEEDS]))}},
        "CICIoT2023": {
            "binary_macro_f1": {"XGBoost": rec("CS01_xgb_binary_strict"), "CNN-GRU": rec("CS02_cnn_gru_binary_strict")},
            "category_8_macro_f1": {"XGBoost": perclass["CICIoT2023 | XGBoost"]["macro_f1_mean"],
                                    "CNN-GRU": perclass["CICIoT2023 | CNN-GRU (sqrt weights)"]["macro_f1_mean"]}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge-split", choices=["random", "time"], default="random")
    ap.add_argument("--skip-cnn", action="store_true")
    args = ap.parse_args()
    suffix = "" if args.edge_split == "random" else "_time"
    with Timer("Load both datasets onto the GPU"):
        data, classes, names = load_unified(args.edge_split)
    K = len(classes)
    print("classes:", classes, "| train rows", len(data["train"][1]), "| features", len(names))

    # 1. unified XGBoost: validation grid
    grid = []
    for g in GRID:
        with Timer(f"XGBoost {g}") as t:
            booster = train_xgb(data, K, g)
            val = evaluate(xgb_proba(booster, data["val"][0]).argmax(1), data["val"][1], data["val"][2], classes)
        grid.append({**g, "best_iteration": booster.best_iteration, "seconds": t.seconds,
                     "val_selection_score": selection_score(val)})
        print(f"   val: Edge fine {val['Edge-IIoTset']['fine']['macro_f1']:.4f} | CIC fine "
              f"{val['CICIoT2023']['fine']['macro_f1']:.4f}", flush=True)
        if g is GRID[0] or grid[-1]["val_selection_score"] > max(x["val_selection_score"] for x in grid[:-1]):
            best_cfg, best_booster = g, booster
        else:
            del booster
    with Timer("Unified XGBoost on test"):
        test_pred = xgb_proba(best_booster, data["test"][0]).argmax(1)
        unified_xgb = evaluate(test_pred, data["test"][1], data["test"][2], classes)
    out_dir = cfg.EXPERIMENTS_DIR / f"U_xgb_unified{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_booster.save_model(out_dir / "model.ubj")
    shap_top = treeshap_top(best_booster, data, names, classes)

    # 2. the same XGBoost on each dataset alone (does one model for both cost or gain anything?)
    separate = {}
    for name, s, cols in (("Edge-IIoTset", 0, slice(0, 53)), ("CICIoT2023", 1, slice(53, None))):
        sub = {sp: (X[torch.as_tensor(src == s, device=X.device)][:, cols], y[src == s], src[src == s])
               for sp, (X, y, src) in data.items()}
        with Timer(f"XGBoost on {name} alone"):
            b = train_xgb(sub, K, best_cfg)
            separate[name] = evaluate(xgb_proba(b, sub["test"][0]).argmax(1), sub["test"][1], sub["test"][2],
                                      classes)[name]
        del sub, b
        torch.cuda.empty_cache()

    # 3. the project's CNN-GRU on the same unified data, three seeds
    cnn = {}
    if not args.skip_cnn:
        edge_cols = list(range(53))
        nd = nn_inputs(data, edge_cols)
        for seed in SEEDS:
            with Timer(f"CNN-GRU seed {seed}"):
                model, epochs_run = train_cnn_gru(nd, K, seed)
                cnn[seed] = {"epochs": epochs_run,
                             **evaluate(nn_predict(model, nd["test"][0]), nd["test"][1], nd["test"][2], classes)}
            print(f"   CNN-GRU s{seed}: Edge bin {cnn[seed]['Edge-IIoTset']['binary']['macro_f1']:.4f} fine "
                  f"{cnn[seed]['Edge-IIoTset']['fine']['macro_f1']:.4f} | CIC bin "
                  f"{cnn[seed]['CICIoT2023']['binary']['macro_f1']:.4f} fine {cnn[seed]['CICIoT2023']['fine']['macro_f1']:.4f}",
                  flush=True)
            if seed == SEEDS[0]:
                cnn_dir = cfg.EXPERIMENTS_DIR / f"U_cnn_gru_unified{suffix}"
                cnn_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), cnn_dir / "best_model.pt")
            del model
            torch.cuda.empty_cache()

    def summary(r):
        return {d: {"binary_macro_f1": r[d]["binary"]["macro_f1"], "binary_accuracy": r[d]["binary"]["accuracy"],
                    "detection_rate": r[d]["binary"]["detection_rate"], "false_alarm_rate": r[d]["binary"]["false_alarm_rate"],
                    "fine_macro_f1": r[d]["fine"]["macro_f1"], "category_macro_f1": r[d]["category"]["macro_f1"]}
                for d in ("Edge-IIoTset", "CICIoT2023")}

    cnn_mean = None
    if cnn:
        keys = [("Edge-IIoTset", "binary", "macro_f1"), ("Edge-IIoTset", "fine", "macro_f1"),
                ("CICIoT2023", "binary", "macro_f1"), ("CICIoT2023", "fine", "macro_f1"),
                ("overall", "fine_accuracy", None), ("overall", "binary_accuracy", None)]
        cnn_mean = {"/".join(k for k in key if k): {"mean": float(np.mean([r[key[0]][key[1]] if key[2] is None
                                                                            else r[key[0]][key[1]][key[2]] for r in cnn.values()])),
                                                    "sd": float(np.std([r[key[0]][key[1]] if key[2] is None
                                                                        else r[key[0]][key[1]][key[2]] for r in cnn.values()], ddof=1))}
                    for key in keys}

    print(json.dumps({"unified_xgb": summary(unified_xgb), "overall": unified_xgb["overall"]}, indent=1))
    save_result(f"unified_model{suffix}", {
        "setting": {"edge_split": args.edge_split, "edge_windows": "10 consecutive packets",
                    "cic_split": "existing CICIoT2023 strict split (same test rows as CS01-CS05)",
                    "classes": classes, "n_features": len(names), "xgb_grid": GRID,
                    "selection": "validation mean of the two datasets' fine-label Macro-F1"},
        "xgb_grid": grid, "xgb_selected": best_cfg,
        "unified_xgboost": unified_xgb, "unified_xgboost_summary": summary(unified_xgb),
        "separate_xgboost": separate,
        "unified_cnn_gru": {str(k): v for k, v in cnn.items()}, "unified_cnn_gru_mean": cnn_mean,
        "treeshap_top10": shap_top, "previous_best": previous_best(),
        "model_size_kb": (out_dir / "model.ubj").stat().st_size / 1024,
    }, __file__)


if __name__ == "__main__":
    main()
