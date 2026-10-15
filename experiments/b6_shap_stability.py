"""
B6. Stability of the SHAP ranking (matches the stability checks of Udurume and Munilla).

  seeds      SHAP top-10 of the three final CNN-GRU seeds (42, 7, 2024), same
             background (200 training rows) and explained packets (1,000 test rows)
             as run_final_studies.py; pairwise Jaccard and Spearman.
  bootstrap  5 bootstrap resamples of the 1,000 explained packets of the seed-42
             model; pairwise Jaccard of the top-10 lists.
  explainer  the seed-42 SHAP run repeated with 3 explainer seeds (GradientExplainer
             samples background rows and interpolation points at random).
  XGBoost    exact TreeSHAP of the XGBoost baseline on the same packets: Spearman rank
             correlation with the CNN-GRU ranking over all 51 features, top-10 Jaccard.

The seed-42 run also re-checks that the top-5 used by the fidelity tests (A9, B5) is
reproduced.

Writes results/paper/shap_stability.json.

Usage:
    python experiments/b6_shap_stability.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import shap
import torch
import xgboost as xgb
from scipy.stats import spearmanr

import src.config as cfg
from experiments.common import (FINAL_ID, FINAL_SEED_IDS, XGB_ID, Timer, check_same_data, device, jaccard,
                                load_final_data, load_torch_model, pairwise_jaccard, save_result, shap_top5,
                                to_numpy)

N_BACKGROUND, N_EXPLAIN, N_BOOT, TOP = 200, 1000, 5, 10


def shap_matrix(model, X_bg, X_ex, seed):
    """Per-packet SHAP matrix (N, D) of a binary model, as src.explainability computes it.

    Runs on the GPU; cuDNN's GRU backward refuses eval mode, so the native kernel is used.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    with torch.backends.cudnn.flags(enabled=False):
        sv = np.asarray(shap.GradientExplainer(model, X_bg).shap_values(X_ex))
    return sv[..., 0] if sv.ndim == 3 else sv


def top(scores, names, k=TOP):
    return [names[i] for i in np.argsort(-scores)[:k]]


def summary(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)), "values": [float(v) for v in values]}


def main():
    data, meta = load_final_data(("train", "test"))
    names = list(meta["feature_names"])
    for exp_id in FINAL_SEED_IDS + [XGB_ID]:
        check_same_data(exp_id, meta)
    # Same sampling as src.explainability.run_shap_analysis (rng seeded with GLOBAL_SEED).
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    bg_idx = torch.from_numpy(rng.choice(len(data["X_train"]), size=N_BACKGROUND, replace=False))
    ex_idx = torch.from_numpy(rng.choice(len(data["X_test"]), size=N_EXPLAIN, replace=False))
    X_bg, X_ex = data["X_train"][bg_idx], data["X_test"][ex_idx]
    del data
    torch.cuda.empty_cache()

    per_seed, matrices = {}, {}
    for exp_id in FINAL_SEED_IDS:
        with Timer(f"SHAP {exp_id}"):
            sv = shap_matrix(load_torch_model(exp_id, len(names), device()), X_bg, X_ex, cfg.GLOBAL_SEED)
        matrices[exp_id] = sv
        per_seed[exp_id] = np.abs(sv).mean(axis=0)
    seed_tops = [top(per_seed[e], names) for e in FINAL_SEED_IDS]
    seed_rho = [spearmanr(per_seed[a], per_seed[b])[0] for i, a in enumerate(FINAL_SEED_IDS)
                for b in FINAL_SEED_IDS[i + 1:]]

    base = np.abs(matrices[FINAL_ID])
    boot_rng = np.random.default_rng(cfg.GLOBAL_SEED)
    boot_tops = [top(base[boot_rng.integers(0, len(base), len(base))].mean(axis=0), names) for _ in range(N_BOOT)]
    full_top = top(base.mean(axis=0), names)

    model42 = load_torch_model(FINAL_ID, len(names), device())
    expl_tops = [full_top]
    for s in (1, 2):
        with Timer(f"SHAP {FINAL_ID} explainer seed {s}"):
            expl_tops.append(top(np.abs(shap_matrix(model42, X_bg, X_ex, s)).mean(axis=0), names))

    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")
    booster.set_param({"device": "cpu", "nthread": 4})
    contribs = booster.predict(xgb.DMatrix(to_numpy(X_ex)), pred_contribs=True)[:, :-1]  # last column = bias
    tree_scores = np.abs(contribs).mean(axis=0)
    tree_top = top(tree_scores, names)
    rho_tree, p_tree = spearmanr(per_seed[FINAL_ID], tree_scores)

    reference = shap_top5()
    print("seed tops:", *seed_tops, sep="\n  ")
    print("XGBoost TreeSHAP top-10:", tree_top)
    save_result("shap_stability", {
        "setting": {"explainer": "shap.GradientExplainer (GPU)", "background_rows": N_BACKGROUND,
                    "explained_test_rows": N_EXPLAIN, "top_k": TOP, "bootstrap_resamples": N_BOOT},
        # The fidelity tests remove the top-5 as a set, so the set (not the order) must match.
        "reproduces_fidelity_top5": set(full_top[:5]) == set(reference),
        "reproduces_fidelity_top5_order": full_top[:5] == reference,
        "fidelity_top5": reference,
        "seeds": {"models": FINAL_SEED_IDS, "top10": dict(zip(FINAL_SEED_IDS, seed_tops)),
                  "jaccard_top10": summary(pairwise_jaccard(seed_tops)),
                  "jaccard_top5": summary(pairwise_jaccard([t[:5] for t in seed_tops])),
                  "spearman_all_features": summary(seed_rho)},
        "bootstrap": {"top10": boot_tops, "jaccard_top10": summary(pairwise_jaccard(boot_tops)),
                      "jaccard_vs_full": summary([jaccard(b, full_top) for b in boot_tops])},
        "explainer_seed": {"top10": expl_tops, "jaccard_top10": summary(pairwise_jaccard(expl_tops))},
        "xgboost_treeshap": {"model": XGB_ID, "top10": tree_top,
                             "spearman_vs_cnn_gru": float(rho_tree), "spearman_p": float(p_tree),
                             "jaccard_top10_vs_cnn_gru": jaccard(tree_top, full_top),
                             "jaccard_top5_vs_cnn_gru": jaccard(tree_top[:5], full_top[:5])},
        # Headline numbers (pairwise top-10 Jaccard over seeds) for the paper.
        "jaccard_mean": float(np.mean(pairwise_jaccard(seed_tops))),
        "jaccard_sd": float(np.std(pairwise_jaccard(seed_tops), ddof=1)),
        "spearman": float(rho_tree),
    }, __file__, data_fingerprint=meta["fingerprint"])


if __name__ == "__main__":
    main()
