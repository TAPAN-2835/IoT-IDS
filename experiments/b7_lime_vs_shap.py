"""
B7. LIME vs SHAP on the final CNN-GRU (matches Wang, Sharma and Munilla, who use both).

200 test packets (100 attack, 100 normal) are explained with
  SHAP  GradientExplainer, the same 200 training rows as background as B6,
  LIME  LimeTabularExplainer (10,000 training rows, default quartile discretisation,
        5,000 perturbation samples, weights for all 51 features),
both with the model on the GPU so the time per explanation is comparable. Reported: per-packet top-5
overlap, global top-10 agreement (Jaccard, Spearman over all features), time per
explanation, and the retraining fidelity of LIME's global top-5 (same protocol as
B5, so it is directly comparable with the SHAP and random rows there).

Writes results/paper/lime_vs_shap.json.

Usage:
    python experiments/b7_lime_vs_shap.py            # run after B5 (uses its SHAP/random rows)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import shap
import torch
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

import src.config as cfg
from experiments.common import (FINAL_ID, PAPER_RESULTS, Timer, check_same_data, device, final_training_settings,
                                jaccard, load_final_data, load_record, load_torch_model, predict_proba,
                                save_result, to_numpy)

N_PER_CLASS, N_BACKGROUND, N_LIME_TRAIN, N_LIME_SAMPLES = 100, 200, 10_000, 5000


def main():
    data, meta = load_final_data(("train", "test"))
    final = check_same_data(FINAL_ID, meta)
    names = list(meta["feature_names"])
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    bg_idx = rng.choice(len(data["X_train"]), size=N_BACKGROUND, replace=False)  # same draw as B6 / A9
    y_test = data["y_test"]
    ex_idx = np.concatenate([rng.choice(np.flatnonzero(y_test == c), N_PER_CLASS, replace=False) for c in (1, 0)])
    lime_idx = rng.choice(len(data["X_train"]), size=N_LIME_TRAIN, replace=False)
    as_index = lambda a: torch.from_numpy(a)
    X_bg, X_ex = data["X_train"][as_index(bg_idx)], data["X_test"][as_index(ex_idx)]
    X_lime = to_numpy(data["X_train"][as_index(lime_idx)])  # LIME's reference sample (10k rows) lives in RAM
    del data
    torch.cuda.empty_cache()

    dev = device()
    model = load_torch_model(FINAL_ID, len(names), dev)

    with Timer("SHAP on 200 packets") as t_shap:
        torch.manual_seed(cfg.GLOBAL_SEED)
        np.random.seed(cfg.GLOBAL_SEED)
        with torch.backends.cudnn.flags(enabled=False):  # GRU backward in eval mode
            sv = np.asarray(shap.GradientExplainer(model, X_bg).shap_values(X_ex))
        sv = sv[..., 0] if sv.ndim == 3 else sv
    X_ex = to_numpy(X_ex)

    def predict_fn(x):
        p = predict_proba(model, x.astype(np.float32), dev)
        return np.column_stack([1 - p, p])

    explainer = LimeTabularExplainer(X_lime, feature_names=names, class_names=["Normal", "Attack"],
                                     mode="classification", discretize_continuous=True,
                                     random_state=cfg.GLOBAL_SEED)
    lime_w = np.zeros_like(sv)
    times = []
    with Timer("LIME on 200 packets") as t_lime:
        for i, x in enumerate(X_ex):
            t0 = time.perf_counter()
            exp = explainer.explain_instance(x, predict_fn, labels=(1,), num_features=len(names),
                                             num_samples=N_LIME_SAMPLES)
            times.append(time.perf_counter() - t0)
            for j, w in exp.as_map()[1]:
                lime_w[i, j] = w
            if (i + 1) % 50 == 0:
                print(f"  LIME {i + 1}/{len(X_ex)}", flush=True)

    def top_k(v, k):
        return set(np.argsort(-np.abs(v))[:k])

    overlap5 = np.array([len(top_k(sv[i], 5) & top_k(lime_w[i], 5)) for i in range(len(X_ex))])
    jacc5 = np.array([jaccard(top_k(sv[i], 5), top_k(lime_w[i], 5)) for i in range(len(X_ex))])
    g_shap, g_lime = np.abs(sv).mean(axis=0), np.abs(lime_w).mean(axis=0)
    shap_top10 = [names[i] for i in np.argsort(-g_shap)[:10]]
    lime_top10 = [names[i] for i in np.argsort(-g_lime)[:10]]
    rho, p_rho = spearmanr(g_shap, g_lime)
    lime_top5 = lime_top10[:5]
    print("SHAP top-10:", shap_top10)
    print("LIME top-10:", lime_top10)

    # Retraining fidelity of LIME's global top-5 (same protocol and seed as B5).
    from src.training import train_dl_model
    exp_id = "B7_drop_lime"
    reuse = (cfg.EXPERIMENTS_DIR / exp_id / "experiment_record.json").exists() and \
        sorted(load_record(exp_id).get("dropped_features", [])) == sorted(lime_top5)
    if reuse:
        lime_f1 = load_record(exp_id)["macro_f1"]
    else:
        model_kwargs, common = final_training_settings()
        lime_f1 = train_dl_model(exp_id, "CNN-GRU", "Attack_label", "binary", seed=42,
                                 model_kwargs=model_kwargs, drop_features=lime_top5, **common)["macro_f1"]
    b5_path = PAPER_RESULTS / "fidelity_methods.json"
    b5 = json.load(open(b5_path, encoding="utf-8")) if b5_path.exists() else None

    save_result("lime_vs_shap", {
        "setting": {"packets": {"attack": N_PER_CLASS, "normal": N_PER_CLASS}, "device": "model on " + str(dev),
                    "shap": f"GradientExplainer, background {N_BACKGROUND} training rows",
                    "lime": f"LimeTabularExplainer, {N_LIME_TRAIN} training rows, quartile discretiser, "
                            f"{N_LIME_SAMPLES} samples"},
        "per_packet_top5_overlap": {"mean": float(overlap5.mean()), "sd": float(overlap5.std(ddof=1)),
                                    "histogram": np.bincount(overlap5, minlength=6).tolist(),
                                    "jaccard_mean": float(jacc5.mean())},
        "global": {"shap_top10": shap_top10, "lime_top10": lime_top10,
                   "jaccard_top10": jaccard(shap_top10, lime_top10),
                   "jaccard_top5": jaccard(shap_top10[:5], lime_top5),
                   "spearman_all_features": float(rho), "spearman_p": float(p_rho)},
        "seconds_per_explanation": {"shap": t_shap.seconds / len(X_ex), "lime": float(np.mean(times)),
                                    "lime_p95": float(np.percentile(times, 95))},
        "fidelity_retrain": {
            "baseline_macro_f1": final["macro_f1"], "lime_top5": lime_top5, "experiment_id": exp_id,
            "lime_macro_f1": lime_f1, "lime_drop": final["macro_f1"] - lime_f1,
            "shap_drop_b5": b5["explainers"]["shap"]["drop"] if b5 else None,
            "random_drop_mean_b5": b5["random"]["drop_mean"] if b5 else None,
            "random_drop_sd_b5": b5["random"]["drop_sd"] if b5 else None},
        # Headline keys for the paper
        "top_5_overlap_mean": float(overlap5.mean()),
        "global_top_10_agreement": jaccard(shap_top10, lime_top10),
        "time_lime": float(np.mean(times)), "time_shap": t_shap.seconds / len(X_ex),
        "lime_fidelity_drop": final["macro_f1"] - lime_f1,
    }, __file__, data_fingerprint=meta["fingerprint"])


if __name__ == "__main__":
    main()
