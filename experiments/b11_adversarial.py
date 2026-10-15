"""
B11. Adversarial robustness (matches Munilla and Sharma).

FGSM and PGD (10 steps, step eps/4, L-infinity) on the final CNN-GRU and the MLP of
the ablation, in the standardised feature space (eps = 1 means one training standard
deviation), on a stratified 20,000-row test sample, each model at its own validation
threshold. Two threat models:
  all         every one of the 51 inputs may change. Perturbing one-hot categories
              and 0/1 flags is not physically realisable; this is an upper bound
              on the damage, not a realistic attack.
  continuous  only numeric fields with more than two distinct training values
              (lengths, counts); one-hot columns and flags stay untouched.
Transfer: XGBoost (not differentiable) scored on the CNN-GRU's PGD examples.

Writes results/paper/adversarial.json (figure: paper/make_paper_figures.py).

Usage:
    python experiments/b11_adversarial.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb

import src.config as cfg
from experiments.common import (FINAL_ID, MLP_ID, XGB_ID, check_same_data, device, load_final_data,
                                load_torch_model, macro_f1, predict_proba, save_result, xgb_predict)

EPSILONS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
N_SAMPLE, PGD_STEPS, BATCH = 20_000, 10, 4096


def input_gradient(model, x, y):
    x = x.clone().requires_grad_(True)
    # cuDNN's GRU backward refuses eval mode; the native kernel computes the same gradient.
    with torch.backends.cudnn.flags(enabled=False):
        loss = F.binary_cross_entropy_with_logits(model(x).squeeze(1), y)
        grad, = torch.autograd.grad(loss, x)
    return grad


def attack(model, X, y, eps, mask, steps):
    """Untargeted L-inf attack; steps=1 is FGSM, more is PGD (no random start)."""
    if eps == 0:
        return X.clone()
    dev = next(model.parameters()).device
    m = torch.from_numpy(mask.astype(np.float32)).to(dev)
    out = []
    for i in range(0, len(X), BATCH):
        x0 = X[i:i + BATCH].to(dev)
        yb = torch.from_numpy(y[i:i + BATCH].astype(np.float32)).to(dev)
        alpha = eps if steps == 1 else eps / 4
        x = x0.clone()
        for _ in range(steps):
            x = x + alpha * input_gradient(model, x, yb).sign() * m
            x = x0 + torch.clamp(x - x0, -eps, eps)
        out.append(x.detach())
    return torch.cat(out)


def scores(y, p, thr):
    pred = (p > thr).astype(int)
    return {"macro_f1": macro_f1(y, pred), "attack_detection_rate": float(pred[y == 1].mean()),
            "false_alarm_rate": float(pred[y == 0].mean())}


def main():
    data, meta = load_final_data(("train", "test"))
    names = list(meta["feature_names"])
    records = {exp_id: check_same_data(exp_id, meta) for exp_id in (FINAL_ID, MLP_ID, XGB_ID)}
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    y_all = data["y_test"]
    idx = np.concatenate([rng.choice(np.flatnonzero(y_all == c), int(round(N_SAMPLE * np.mean(y_all == c))),
                                     replace=False) for c in (0, 1)])
    X, y = data["X_test"][torch.from_numpy(idx)], y_all[idx]
    distinct = np.array([len(torch.unique(data["X_train"][:200_000, j])) for j in range(len(names))])
    del data
    torch.cuda.empty_cache()
    masks = {"all": np.ones(len(names), dtype=bool),
             "continuous": np.array([n.startswith("num__") for n in names]) & (distinct > 2)}

    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")

    results = {}
    for exp_id, label in ((FINAL_ID, "CNN-GRU"), (MLP_ID, "MLP")):
        model = load_torch_model(exp_id, len(names), device())
        thr = records[exp_id]["threshold"]
        results[label] = {"experiment_id": exp_id, "threshold": thr}
        for mask_name, mask in masks.items():
            for method, steps in (("fgsm", 1), ("pgd", PGD_STEPS)):
                curve = []
                for eps in EPSILONS:
                    X_adv = attack(model, X, y, eps, mask, steps)
                    row = {"eps": eps, **scores(y, predict_proba(model, X_adv), thr)}
                    if label == "CNN-GRU" and method == "pgd" and mask_name == "all":
                        row["xgboost_transfer"] = scores(y, xgb_predict(booster, X_adv), 0.5)
                    curve.append(row)
                    print(f"{label:8s} {mask_name:10s} {method} eps={eps:<5} macro-F1 {row['macro_f1']:.3f} "
                          f"detect {row['attack_detection_rate']:.3f}", flush=True)
                results[label][f"{method}_{mask_name}"] = curve
        del model
        torch.cuda.empty_cache()

    # Control for the transfer row: are XGBoost's errors caused by the CNN-GRU's gradients, or would
    # any tiny shift do? Its split thresholds can sit exactly on the (discrete) feature values.
    rng_c = np.random.default_rng(cfg.GLOBAL_SEED)
    X_np = X.cpu().numpy()
    shift_control = []
    for eps in (0.001, 0.01, 0.1):
        for kind, delta in (("all up", eps), ("all down", -eps),
                            ("random sign", eps * rng_c.choice([-1.0, 1.0], size=X_np.shape).astype(np.float32))):
            shift_control.append({"eps": eps, "shift": kind,
                                  **scores(y, xgb_predict(booster, X_np + delta), 0.5)})
    results["XGBoost"] = {"experiment_id": XGB_ID, "clean": scores(y, xgb_predict(booster, X_np), 0.5),
                          "shift_control": shift_control}

    save_result("adversarial", {
        "setting": {"sample_rows": len(y), "attack_share": float(y.mean()), "space": "standardised features",
                    "epsilons": EPSILONS, "pgd_steps": PGD_STEPS, "pgd_step_size": "eps/4",
                    "continuous_features": [n for n, m in zip(names, masks["continuous"]) if m],
                    "note": "the 'all' threat model perturbs one-hot and flag inputs, which is not physically "
                            "realisable; read it as an upper bound"},
        "models": results,
        # Headline keys for the paper (FGSM, all inputs)
        "epsilons": EPSILONS,
        "cnn_gru_f1": [r["macro_f1"] for r in results["CNN-GRU"]["fgsm_all"]],
        "mlp_f1": [r["macro_f1"] for r in results["MLP"]["fgsm_all"]],
    }, __file__, data_fingerprint=meta["fingerprint"])


if __name__ == "__main__":
    main()
