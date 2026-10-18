"""
Deployable version of the unified model: size, CPU latency, explanation and its fidelity.

The best unified XGBoost (train_unified.py) is accurate but large (~2,000 boosting rounds x
20 classes). Here:
  1. compact XGBoost configurations (fewer, shallower trees), chosen on validation only;
  2. size and single-thread CPU latency per window (pinned to a performance core and to an
     efficiency core) for the full model, the compact one and the unified CNN-GRU;
  3. explanation of the compact model with exact TreeSHAP, per dataset and restricted to
     that dataset's own features (the other block is always missing for its records; the
     model uses that only to recognise where a record comes from, reported as "routing");
  4. fidelity: retrain the compact configuration without each dataset's top-5 SHAP features
     and, as controls, without 5 random features of that dataset (5 draws).

Writes results/paper/unified_compact.json.

Usage:
    python experiments/unified/compact_and_explain.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow: release freed buffers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import io
import json
import time

import numpy as np
import torch
import xgboost as xgb

import src.config as cfg
from experiments.common import (Timer, disable_power_throttling, pin_to, save_result, timing_cores, to_numpy)
from experiments.unified.train_unified import (CHUNK, Chunks, class_weights, evaluate, load_unified, nn_inputs,
                                               selection_score)
from src.models import CNN_GRU

COMPACT_GRID = [{"max_depth": d, "learning_rate": 0.2, "rounds": 300} for d in (6, 8)]
N_RANDOM = 5


def train(data, K, c, keep=None, seed=42):
    (Xtr, ytr, _), (Xva, yva, _) = data["train"], data["val"]
    if keep is not None:
        k = torch.as_tensor(keep, device=Xtr.device)
        Xtr, Xva = Xtr[:, k], Xva[:, k]
    params = {"objective": "multi:softprob", "num_class": K, "tree_method": "hist", "device": "cuda",
              "max_depth": c["max_depth"], "learning_rate": c["learning_rate"], "eval_metric": "mlogloss",
              "seed": seed}
    dtr = xgb.QuantileDMatrix(Chunks(Xtr, ytr, class_weights(ytr, K, "sqrt")[ytr]))
    dva = xgb.QuantileDMatrix(Chunks(Xva, yva), ref=dtr)
    return xgb.train(params, dtr, num_boost_round=c["rounds"], evals=[(dva, "val")], early_stopping_rounds=30,
                     verbose_eval=False)


def predict(booster, X, keep=None):
    if keep is not None:
        X = X[:, torch.as_tensor(keep, device=X.device)]
    return np.concatenate([booster.predict(xgb.DMatrix(to_numpy(X[i:i + CHUNK])),
                                           iteration_range=(0, booster.best_iteration + 1)).argmax(1)
                           for i in range(0, len(X), CHUNK)])


def booster_kb(booster):
    return len(booster.save_raw("ubj")) / 1024


def latency(fn, rows, n=500):
    for i in range(30):
        fn(rows[i:i + 1])
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(rows[i % len(rows):i % len(rows) + 1])
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def own_block_shap(booster, data, names, classes, n=3000):
    X, _, src = data["test"]
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    benign = classes.index("Benign")
    out = {}
    for ds, s, prefix in (("Edge-IIoTset", 0, "edge:"), ("CICIoT2023", 1, "cic:")):
        rows = rng.choice(np.flatnonzero(src == s), size=min(n, int((src == s).sum())), replace=False)
        contrib = booster.predict(xgb.DMatrix(to_numpy(X[torch.as_tensor(rows, device=X.device)])),
                                  pred_contribs=True, iteration_range=(0, booster.best_iteration + 1))
        imp = np.abs(contrib[:, :, :-1]).mean(axis=(0, 1))  # all classes, all explained rows
        own = np.array([nm.startswith(prefix) for nm in names])
        order = [i for i in np.argsort(-imp) if own[i]]
        out[ds] = {"top10": [{"feature": names[i], "mean_abs_shap": float(imp[i])} for i in order[:10]],
                   "routing_share": float(imp[~own].sum() / imp.sum()),
                   "top5_index": [int(i) for i in order[:5]], "own_index": [int(i) for i in np.flatnonzero(own)]}
    return out


def main():
    data, classes, names = load_unified("random")
    K = len(classes)

    # 1. compact configurations (validation only)
    grid = []
    for c in COMPACT_GRID:
        with Timer(f"compact XGBoost {c}") as t:
            b = train(data, K, c)
            val = evaluate(predict(b, data["val"][0]), data["val"][1], data["val"][2], classes)
        grid.append({**c, "best_iteration": b.best_iteration, "size_kb": booster_kb(b), "seconds": t.seconds,
                     "val_selection_score": selection_score(val)})
        print(grid[-1], flush=True)
        if c is COMPACT_GRID[0] or grid[-1]["val_selection_score"] > max(g["val_selection_score"] for g in grid[:-1]):
            best_c, compact = c, b
    test_compact = evaluate(predict(compact, data["test"][0]), data["test"][1], data["test"][2], classes)
    out_dir = cfg.EXPERIMENTS_DIR / "U_xgb_unified_compact"
    out_dir.mkdir(parents=True, exist_ok=True)
    compact.save_model(out_dir / "model.ubj")

    # 2. size and CPU latency per window (one thread, pinned)
    full = xgb.Booster()
    full.load_model(cfg.EXPERIMENTS_DIR / "U_xgb_unified" / "model.ubj")
    X_test = data["test"][0]
    rows = to_numpy(X_test[torch.as_tensor(np.random.default_rng(0).choice(len(X_test), 600, replace=False),
                                           device=X_test.device)])
    nd = nn_inputs(data, list(range(53)))
    nn_rows = to_numpy(nd["test"][0][:600])
    best = json.load(open(cfg.EXPERIMENTS_DIR / "F_strict_no_mqtt_binary_tuning" / "best_params.json"))
    kw = {k: best[k] for k in ("conv_filters", "kernel_size", "gru_units", "dense_units", "dropout")}
    cnn = CNN_GRU(nn_rows.shape[1], K, **kw)
    cnn.load_state_dict(torch.load(cfg.EXPERIMENTS_DIR / "U_cnn_gru_unified" / "best_model.pt", map_location="cpu"))
    cnn.eval()
    buf = io.BytesIO()
    torch.save({k: v.half() for k, v in cnn.state_dict().items()}, buf)
    sizes = {"XGBoost full": booster_kb(full), "XGBoost compact": booster_kb(compact), "CNN-GRU FP16": buf.tell() / 1024}
    for b in (full, compact):
        b.set_param({"device": "cpu", "nthread": 1})
    torch.set_num_threads(1)
    disable_power_throttling()
    lat = {}
    with torch.no_grad():
        for core, core_index in timing_cores().items():
            pin_to(core_index)
            lat[core] = {"XGBoost full": latency(lambda x: full.inplace_predict(x), rows),
                         "XGBoost compact": latency(lambda x: compact.inplace_predict(x), rows),
                         "CNN-GRU FP16": latency(lambda x: cnn(torch.from_numpy(x)), nn_rows)}
    pin_to(None)
    compact.set_param({"device": "cuda"})
    print("sizes KB", sizes, "\nlatency ms", lat, flush=True)

    # 3. explanation of the compact model and 4. its fidelity (retraining)
    expl = own_block_shap(compact, data, names, classes)
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    fidelity = {}
    all_idx = np.arange(len(names))
    for ds in ("Edge-IIoTset", "CICIoT2023"):
        base = test_compact[ds]["fine"]["macro_f1"]
        own = expl[ds]["own_index"]
        sets = [("shap_top5", expl[ds]["top5_index"])]
        pool = [i for i in own if i not in expl[ds]["top5_index"]]
        sets += [(f"random{r}", sorted(rng.choice(pool, 5, replace=False).tolist())) for r in range(N_RANDOM)]
        fidelity[ds] = {"baseline_fine_macro_f1": base, "sets": {}}
        for label, removed in sets:
            keep = [i for i in all_idx if i not in set(removed)]
            with Timer(f"fidelity {ds} {label}"):
                b = train(data, K, best_c, keep=keep)
                res = evaluate(predict(b, data["test"][0], keep), data["test"][1], data["test"][2], classes)[ds]
            fidelity[ds]["sets"][label] = {"removed": [names[i] for i in removed],
                                           "fine_macro_f1": res["fine"]["macro_f1"],
                                           "binary_macro_f1": res["binary"]["macro_f1"],
                                           "drop_fine": base - res["fine"]["macro_f1"]}
            print(f"   {ds} {label}: fine drop {base - res['fine']['macro_f1']:+.4f}", flush=True)
            del b
            torch.cuda.empty_cache()
        drops = [v["drop_fine"] for k, v in fidelity[ds]["sets"].items() if k.startswith("random")]
        fidelity[ds]["random_drop_mean"], fidelity[ds]["random_drop_max"] = float(np.mean(drops)), float(np.max(drops))

    save_result("unified_compact", {
        "compact_grid": grid, "compact_selected": best_c, "compact_test": test_compact,
        "size_kb": sizes, "latency_ms_per_window": lat,
        "explanation": {ds: {k: v for k, v in e.items() if k not in ("own_index", "top5_index")} for ds, e in expl.items()},
        "fidelity": fidelity,
    }, __file__)


if __name__ == "__main__":
    main()
