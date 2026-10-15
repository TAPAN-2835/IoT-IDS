"""
B5. Fidelity of three explainers against 20 random controls (strengthens A9).

Removing any 5 informative features hurts, so a single random control (A9) is not
enough to call an explanation faithful. The final CNN-GRU configuration is retrained
(seed 42, same settings as run_final_studies.py) without the top-5 features of:
  (a) SHAP (GradientExplainer, the ranking used in A9),
  (b) permutation importance of the final model on a validation sample,
  (c) XGBoost gain of the baseline trained on the same data,
plus 20 random 5-feature sets drawn from the features outside SHAP's top 5 and,
as a harder control (most of those are rare one-hot columns), 10 random sets drawn
only from the numeric protocol fields outside SHAP's top 5.

Writes results/paper/fidelity_methods.json (figure: paper/make_paper_figures.py).
Runs that already exist with the same removed features are reused, so the script
can be restarted after an interruption.

Usage:
    python experiments/b5_fidelity_methods.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import xgboost as xgb

import src.config as cfg
from experiments.common import (FINAL_ID, XGB_ID, Timer, check_same_data, device, final_training_settings,
                                load_final_data, load_record, load_torch_model, macro_f1, predict_proba,
                                random_feature_draws, save_result, shap_top5)
from run_clean_baselines import be_nice
from src.run_status import RunStatus

N_PERM_ROWS = 50_000
N_PERM_REPEATS = 5


def permutation_top5(model, X_val, y_val, threshold, names, rng):
    """Mean macro-F1 drop on a validation sample when one column is shuffled (on the GPU)."""
    idx = rng.choice(len(y_val), size=min(N_PERM_ROWS, len(y_val)), replace=False)
    X, y = X_val[torch.from_numpy(idx).to(X_val.device)].clone(), y_val[idx]
    base = macro_f1(y, (predict_proba(model, X) > threshold).astype(int))
    drops = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        original = X[:, j].clone()
        for _ in range(N_PERM_REPEATS):
            X[:, j] = original[torch.from_numpy(rng.permutation(len(y))).to(X.device)]
            drops[j] += base - macro_f1(y, (predict_proba(model, X) > threshold).astype(int))
        X[:, j] = original
    drops /= N_PERM_REPEATS
    order = np.argsort(-drops)
    return [names[i] for i in order[:5]], {names[i]: float(drops[i]) for i in order[:10]}, base


def xgb_gain_top5(names):
    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")
    gain = booster.get_score(importance_type="gain")  # keys f0..f50 (trained on a numpy array)
    ranked = sorted(gain.items(), key=lambda kv: -kv[1])
    top = [(names[int(k[1:])], v) for k, v in ranked[:10]]
    return [n for n, _ in top[:5]], dict(top)


def retrain_without(exp_id, drop, model_kwargs, common):
    """Train (or reuse) the final configuration without `drop`; returns test macro-F1."""
    from src.training import train_dl_model
    record_path = cfg.EXPERIMENTS_DIR / exp_id / "experiment_record.json"
    if record_path.exists():
        record = load_record(exp_id)
        if sorted(record.get("dropped_features", [])) == sorted(drop):
            return record["macro_f1"], True
    record = train_dl_model(exp_id, "CNN-GRU", "Attack_label", "binary", seed=42,
                            model_kwargs=model_kwargs, drop_features=drop, **common)
    torch.cuda.empty_cache()
    return record["macro_f1"], False


def main():
    be_nice()
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    data, meta = load_final_data(("val",))
    final = check_same_data(FINAL_ID, meta)
    check_same_data(XGB_ID, meta)
    names = list(meta["feature_names"])
    baseline, threshold = final["macro_f1"], final["threshold"]

    with Timer("Explainer rankings"):
        model = load_torch_model(FINAL_ID, len(names), device())
        top5 = {"shap": shap_top5()}
        top5["permutation"], perm_scores, perm_base = permutation_top5(
            model, data["X_val"], data["y_val"], threshold, names, rng)
        top5["xgb_gain"], gain_scores = xgb_gain_top5(names)
        del model, data
        torch.cuda.empty_cache()
    for k, v in top5.items():
        print(f"  {k:12s} {v}")

    draws = random_feature_draws(names, exclude=top5["shap"])
    numeric = [n for n in names if n.startswith("num__")]
    num_draws = random_feature_draws(numeric, exclude=top5["shap"], n_draws=10, seed=cfg.GLOBAL_SEED + 1)
    model_kwargs, common = final_training_settings()
    runs = [(f"B5_drop_{k}", k, v) for k, v in top5.items()] + \
           [(f"B5_drop_random{i:02d}", f"random{i:02d}", d) for i, d in enumerate(draws)] + \
           [(f"B5_drop_randnum{i:02d}", f"randnum{i:02d}", d) for i, d in enumerate(num_draws)]
    status = RunStatus("B5 fidelity: explainers vs random controls (retraining)", [r[0] for r in runs])

    results = {}
    for exp_id, key, drop in runs:
        status.start(exp_id, "retrain without " + ", ".join(d.split("__")[-1] for d in drop))
        f1, reused = retrain_without(exp_id, drop, model_kwargs, common)
        results[key] = {"experiment_id": exp_id, "removed": drop, "macro_f1": f1, "drop": baseline - f1,
                        "reused_existing_run": reused}
        status.done(exp_id, f"macro-F1 {f1:.4f} | drop {baseline - f1:+.4f}")
    status.finish()

    def control(prefix, n):
        runs_ = [results[f"{prefix}{i:02d}"] for i in range(n)]
        drops = np.array([r["drop"] for r in runs_])
        return drops, {"draws": runs_, "drop_mean": float(drops.mean()), "drop_sd": float(drops.std(ddof=1)),
                       "drop_min": float(drops.min()), "drop_max": float(drops.max()),
                       "macro_f1_mean": float(baseline - drops.mean())}

    random_drops, random_summary = control("random", len(draws))
    num_drops, num_summary = control("randnum", len(num_draws))
    explainers = {}
    for k in top5:
        d = results[k]["drop"]
        explainers[k] = {**results[k],
                         "random_draws_with_larger_or_equal_drop": int((random_drops >= d).sum()),
                         "numeric_draws_with_larger_or_equal_drop": int((num_drops >= d).sum())}
    save_result("fidelity_methods", {
        "setting": {"model": FINAL_ID, "seed": 42, "epochs": cfg.EPOCHS, "threshold": "validation-tuned per run",
                    "random_pool": "all features outside the SHAP top 5", "n_random": len(draws),
                    "numeric_pool": "num__ features outside the SHAP top 5", "n_numeric": len(num_draws)},
        "baseline_macro_f1": baseline,
        "explainers": explainers,
        "explainer_scores": {"permutation_val_macro_f1_drop": perm_scores, "permutation_base_val_macro_f1": perm_base,
                             "permutation_rows": N_PERM_ROWS, "permutation_repeats": N_PERM_REPEATS,
                             "xgb_gain": gain_scores},
        "random": random_summary,
        "random_numeric": num_summary,
    }, __file__, data_fingerprint=meta["fingerprint"])


if __name__ == "__main__":
    main()
