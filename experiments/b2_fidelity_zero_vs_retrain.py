"""
B2. Zeroing at inference vs retraining as a fidelity test (tests Udurume et al. 2026).

Udurume et al. test SHAP by setting the top features to zero at prediction time,
without retraining and without a random control. Zeroed inputs are out of
distribution, so the drop can say more about the model's behaviour off the data
manifold than about what it relies on.

On the final CNN-GRU (fixed validation threshold) every feature set of B5 (SHAP,
permutation and XGBoost-gain top-5, 20 random and 10 random-numeric sets) is
replaced at inference by
  zero-mean  0 in the model's input space = the training mean (StandardScaler),
  zero-min   the training minimum (what 0 means after MinMax scaling, as in Udurume),
and the test Macro-F1/accuracy drop is compared with B5's retraining drop for the
same set (Spearman over the 33 sets: do both tests rank feature sets alike?).

Run after B5. Writes results/paper/fidelity_zero_vs_retrain.json.

Usage:
    python experiments/b2_fidelity_zero_vs_retrain.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score

from experiments.common import (FINAL_ID, PAPER_RESULTS, check_same_data, device, load_final_data,
                                load_torch_model, macro_f1, predict_proba, save_result)


def summary(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}


def main():
    b5_path = PAPER_RESULTS / "fidelity_methods.json"
    if not b5_path.exists():
        raise SystemExit("results/paper/fidelity_methods.json not found: run experiments/b5_fidelity_methods.py first.")
    b5 = json.load(open(b5_path, encoding="utf-8"))

    data, meta = load_final_data(("train", "test"))
    final = check_same_data(FINAL_ID, meta)
    names = list(meta["feature_names"])
    col = {n: i for i, n in enumerate(names)}
    X_test, y_test, thr = data["X_test"], data["y_test"], final["threshold"]
    train_min = data["X_train"].min(dim=0).values  # per feature, on the GPU
    del data
    torch.cuda.empty_cache()
    model = load_torch_model(FINAL_ID, len(names), device())

    p = predict_proba(model, X_test)
    base_f1, base_acc = macro_f1(y_test, (p > thr).astype(int)), accuracy_score(y_test, (p > thr).astype(int))
    if abs(base_f1 - final["macro_f1"]) > 1e-6:
        raise RuntimeError(f"Baseline {base_f1} differs from the recorded {final['macro_f1']}.")

    sets = {k: v for k, v in b5["explainers"].items()}
    sets.update({d["experiment_id"].replace("B5_drop_", ""): d for d in b5["random"]["draws"]})
    sets.update({d["experiment_id"].replace("B5_drop_", ""): d for d in b5["random_numeric"]["draws"]})

    rows = {}
    for key, entry in sets.items():
        idx = [col[f] for f in entry["removed"]]
        row = {"removed": entry["removed"], "retrain_drop": entry["drop"]}
        for mode, values in (("zero_mean", torch.zeros(len(idx), device=X_test.device)), ("zero_min", train_min[idx])):
            X = X_test.clone()
            X[:, idx] = values
            pred = (predict_proba(model, X) > thr).astype(int)
            row[f"{mode}_macro_f1"] = macro_f1(y_test, pred)
            row[f"{mode}_drop"] = base_f1 - row[f"{mode}_macro_f1"]
            row[f"{mode}_accuracy_drop"] = base_acc - accuracy_score(y_test, pred)
            del X
        rows[key] = row
        print(f"{key:14s} zero-mean {row['zero_mean_drop']:+.4f} zero-min {row['zero_min_drop']:+.4f} "
              f"retrain {row['retrain_drop']:+.4f}")

    keys = list(rows)
    random_keys = [k for k in keys if k.startswith("random")]
    numeric_keys = [k for k in keys if k.startswith("randnum")]
    agreement = {}
    for mode in ("zero_mean", "zero_min"):
        rho, pval = spearmanr([rows[k][f"{mode}_drop"] for k in keys], [rows[k]["retrain_drop"] for k in keys])
        agreement[mode] = {"spearman_vs_retrain": float(rho), "p": float(pval), "n_sets": len(keys)}

    shap = rows["shap"]
    save_result("fidelity_zero_vs_retrain", {
        "setting": {"model": FINAL_ID, "threshold": thr, "baseline_macro_f1": base_f1, "baseline_accuracy": base_acc,
                    "sets": "the feature sets of B5 (results/paper/fidelity_methods.json)"},
        "sets": rows,
        "random": {m: summary([rows[k][m] for k in random_keys])
                   for m in ("zero_mean_drop", "zero_min_drop", "retrain_drop")},
        "random_numeric": {m: summary([rows[k][m] for k in numeric_keys])
                           for m in ("zero_mean_drop", "zero_min_drop", "retrain_drop")},
        "rank_agreement_with_retraining": agreement,
        # Headline keys for the paper (SHAP top-5, Macro-F1 drops)
        "zero_mean_drop": shap["zero_mean_drop"], "zero_min_drop": shap["zero_min_drop"],
        "retrain_drop": shap["retrain_drop"],
        "random_feature_mean": float(np.mean([rows[k]["zero_mean_drop"] for k in random_keys])),
        "random_feature_sd": float(np.std([rows[k]["zero_mean_drop"] for k in random_keys], ddof=1)),
    }, __file__, data_fingerprint=meta["fingerprint"])


if __name__ == "__main__":
    main()
