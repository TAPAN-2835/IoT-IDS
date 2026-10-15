"""
B10. Accuracy vs speed vs size on the same data and one CPU thread (honest edge comparison).

Models on the strict_no_mqtt binary data:
  logistic regression, decision tree (depth chosen on validation), LightGBM (early
  stopping on validation) -- these three fitted on a stratified 300k-row sample of the
  training split -- XGBoost (the N01 baseline), MLP (ablation, seed 42),
  CNN-GRU FP32 and FP16-weights (final model; FP16 is stored in half precision and
  run in FP32 on the CPU, as in run_edge_benchmark.py).
Every model gets a decision threshold tuned on the validation split (Macro-F1 at 0.5
is reported too). Latency: one packet at a time on one CPU thread (median, p99 over
2,000 packets after warm-up), pinned to one performance core and, separately, one
efficiency core of the hybrid CPU; throughput: batches of 1,024. Size: serialised model.
ONNX Runtime is not included (the onnx exporter packages are not installed).

Run on an otherwise idle machine: latency is sensitive to background load.
Writes results/paper/pareto.csv and pareto.json (figure: paper/make_paper_figures.py).

Usage:
    python experiments/b10_pareto.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io
import os
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import src.config as cfg
from experiments.common import (FINAL_ID, MLP_ID, PAPER_RESULTS, XGB_ID, Timer, best_threshold, check_same_data,
                                device, disable_power_throttling, load_final_data, load_torch_model, macro_f1,
                                pin_to, predict_proba, save_result, timing_cores, to_numpy, xgb_predict)

N_LATENCY, N_WARMUP, BATCH, ROUNDS, N_FIT = 2000, 50, 1024, 20, 300_000


def latency_ms(predict_one, X):
    for i in range(N_WARMUP):
        predict_one(X[i:i + 1])
    times = []
    for i in range(N_LATENCY):
        t0 = time.perf_counter()
        predict_one(X[i:i + 1])
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times)), 1000 * float(np.percentile(times, 99))


def throughput(predict_batch, X):
    t0 = time.perf_counter()
    for r in range(ROUNDS):
        predict_batch(X[r * BATCH:(r + 1) * BATCH])
    return BATCH * ROUNDS / (time.perf_counter() - t0)


def pickled_kb(obj):
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)) / 1024


def torch_kb(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.tell() / 1024


def chunked(predict, X, chunk=200_000):
    """Score a GPU tensor with a CPU model, one host-sized chunk at a time."""
    return np.concatenate([predict(to_numpy(X[i:i + chunk])) for i in range(0, len(X), chunk)])


def main():
    data, meta = load_final_data()
    for exp_id in (FINAL_ID, MLP_ID, XGB_ID):
        check_same_data(exp_id, meta)
    # Tree/linear models are fitted on a stratified 300k-row sample of the training split
    # (host RAM is reserved; the split has only ~11k distinct feature patterns anyway).
    sub = train_test_split(np.arange(len(data["y_train"])), train_size=N_FIT, random_state=cfg.GLOBAL_SEED,
                           stratify=data["y_train"])[0]
    X_tr, y_tr = to_numpy(data["X_train"][torch.from_numpy(sub)]), data["y_train"][sub]
    X_va, y_va, X_te, y_te = data["X_val"], data["y_val"], data["X_test"], data["y_test"]
    del data["X_train"]
    torch.cuda.empty_cache()
    X_lat = to_numpy(X_te[:N_LATENCY + N_WARMUP])
    X_tput = to_numpy(X_te[:BATCH * ROUNDS])
    models = {}  # name -> (score full split, predict one batch on the CPU, size_kb, note)

    with Timer("Logistic regression"):
        lr = LogisticRegression(max_iter=300).fit(X_tr, y_tr)
    lr_p = lambda X: lr.predict_proba(X)[:, 1]
    models["Logistic regression"] = (lambda X: chunked(lr_p, X), lr_p, pickled_kb(lr), "lbfgs, C=1")

    with Timer("Decision tree (depth on validation)"):
        best = None
        for depth in (4, 6, 8, 10, 12, 16, 20):
            tree = DecisionTreeClassifier(max_depth=depth, random_state=cfg.GLOBAL_SEED).fit(X_tr, y_tr)
            p = chunked(lambda X: tree.predict_proba(X)[:, 1], X_va)
            score = macro_f1(y_va, (p > best_threshold(y_va, p)).astype(int))
            if best is None or score > best[0] + 1e-4:
                best = (score, depth, tree)
        tree = best[2]
    tree_p = lambda X: tree.predict_proba(X)[:, 1]
    models["Decision tree"] = (lambda X: chunked(tree_p, X), tree_p, pickled_kb(tree),
                               f"max_depth={best[1]} (validation)")

    with Timer("LightGBM"):
        params = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 63, "num_threads": 4,
                  "seed": cfg.GLOBAL_SEED, "verbose": -1}
        va_sub = np.random.default_rng(cfg.GLOBAL_SEED).choice(len(y_va), 100_000, replace=False)
        gbm = lgb.train(params, lgb.Dataset(X_tr, y_tr), num_boost_round=500,
                        valid_sets=[lgb.Dataset(to_numpy(X_va[torch.from_numpy(va_sub)]), y_va[va_sub])],
                        callbacks=[lgb.early_stopping(20, verbose=False)])
    gbm_p = lambda X: gbm.predict(X, num_threads=1)
    models["LightGBM"] = (lambda X: chunked(gbm_p, X), gbm_p, len(gbm.model_to_string().encode()) / 1024,
                          f"{gbm.best_iteration} trees, 63 leaves")
    del X_tr, y_tr

    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")
    cpu_booster = booster.copy()
    cpu_booster.set_param({"device": "cpu", "nthread": 1})
    models["XGBoost"] = (lambda X: xgb_predict(booster, X), lambda X: cpu_booster.inplace_predict(X),
                         os.path.getsize(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj") / 1024, XGB_ID)

    cpu, gpu = torch.device("cpu"), device()
    for name, exp_id, half in (("MLP", MLP_ID, False), ("CNN-GRU FP32", FINAL_ID, False),
                               ("CNN-GRU FP16 weights", FINAL_ID, True)):
        state = load_torch_model(exp_id, X_te.shape[1], cpu).state_dict()
        if half:  # stored in half precision, run in FP32 (as run_edge_benchmark.py)
            state = {k: v.half() for k, v in state.items()}
        run_state = {k: v.float() for k, v in state.items()}
        m_gpu, m_cpu = load_torch_model(exp_id, X_te.shape[1], gpu), load_torch_model(exp_id, X_te.shape[1], cpu)
        m_gpu.load_state_dict(run_state)
        m_cpu.load_state_dict(run_state)
        models[name] = ((lambda m: lambda X: predict_proba(m, X))(m_gpu),
                        (lambda m: lambda X: predict_proba(m, X, cpu))(m_cpu),
                        torch_kb(state), exp_id + (" (weights stored in FP16)" if half else ""))

    # Timing: one thread, pinned to one performance core and one efficiency core (hybrid CPU), with Windows
    # power throttling disabled; unpinned timings on this laptop varied by up to 5x between runs.
    torch.set_num_threads(1)
    disable_power_throttling()
    cores = timing_cores()
    rows = []
    for name, (score, predict_cpu, size_kb, note) in models.items():
        with Timer(f"Benchmark {name}"):
            pin_to(None)
            thr = best_threshold(y_va, score(X_va))
            p_te = score(X_te)
            row = {"model": name, "macro_f1": macro_f1(y_te, (p_te > thr).astype(int)),
                   "macro_f1_at_0.5": macro_f1(y_te, (p_te > 0.5).astype(int)), "threshold": thr}
            for core, core_index in cores.items():  # not "cpu": the predictors below use that name
                pin_to(core_index)
                p50, p99 = latency_ms(predict_cpu, X_lat)
                suffix = "" if core in ("P-core", "any") else "_ecore"
                row.update({f"latency_ms_p50{suffix}": p50, f"latency_ms_p99{suffix}": p99,
                            f"throughput_rows_per_s{suffix}": throughput(predict_cpu, X_tput)})
            pin_to(None)
            rows.append({**row, "size_kb": size_kb, "note": note})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    df = pd.DataFrame(rows)
    df["pareto_optimal"] = [not any((o.macro_f1 >= r.macro_f1 and o.latency_ms_p50 <= r.latency_ms_p50 and
                                     o.size_kb <= r.size_kb) and (o.macro_f1, o.latency_ms_p50, o.size_kb) !=
                                    (r.macro_f1, r.latency_ms_p50, r.size_kb) for o in df.itertuples())
                            for r in df.itertuples()]
    df.to_csv(PAPER_RESULTS / "pareto.csv", index=False)
    save_result("pareto", {"setting": {"cpu_threads": 1, "latency_packets": N_LATENCY, "batch": BATCH,
                                       "threshold": "tuned on validation per model",
                                       "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
                                       "timing_cores": cores, "power_throttling": "disabled for this process",
                                       "columns": "latency/throughput = performance core; *_ecore = efficiency core"},
                           "rows": df.to_dict(orient="records")}, __file__, data_fingerprint=meta["fingerprint"])
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
