"""
B4. Shortcut audit of UNSW-NB15 on the official train/test partition
(tests the feature rankings of Sharma 2025, Wang 2025, Udurume 2026).

Those papers use UNSW-NB15 and rank TTL / TCP-sequence fields (sttl, ct_state_ttl,
stcpb) highly. Two questions: does any single feature act as a shortcut on the
official split, and how much does XGBoost depend on the TTL / sequence fields?

How (fit on the official training file, score on the official testing file):
  - data: the two partition CSVs via kagglehub (experiments/unsw/data.py), kept in
    the kagglehub cache; roles assigned by row count (the mirror swaps the names);
  - features: all columns except id, attack_cat, label. Categories of proto/service/
    state come from the training file: one-hot for the stumps and the depth-3 tree,
    ordinal codes for XGBoost (unseen test categories -> all-zero / missing);
  - depth-1 stump per raw feature and a depth-3 tree on all features (balanced accuracy);
  - XGBoost (GPU hist, fixed hyperparameters, seeds 42/7/2024, threshold 0.5) with
    (1) all features, (2) without sttl/dttl/ct_state_ttl, (3) also without stcpb/dtcpb;
  - top-10 of the all-features model by gain and by exact TreeSHAP on 20k test rows;
  - exact feature-vector overlap between the training and testing files.
Host RAM is kept small (another job needs it): compact dtypes, float32 matrices,
raw frames freed before XGBoost; the peak working set is recorded in the output.

Writes results/paper/unsw_audit.json and results/paper/unsw_stump_scan.csv.

Usage:
    python experiments/b4_unsw_audit.py
"""
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import psutil
import sklearn
import xgboost as xgb

from experiments.common import PAPER_RESULTS, SEEDS, Timer, save_result
from experiments.unsw import audit
from experiments.unsw.data import (CATEGORICAL, KAGGLE_REF, NOT_FEATURES, TARGET, Encoder, download,
                                   feature_columns, load_partition)

TTL = ["sttl", "dttl", "ct_state_ttl"]
TCP_SEQ = ["stcpb", "dtcpb"]
VARIANTS = {"all": [], "no_ttl": TTL, "no_ttl_no_seq": TTL + TCP_SEQ}
N_SHAP_ROWS = 20_000
PROC = psutil.Process()


def rss_mb() -> float:
    return PROC.memory_info().rss / 2 ** 20


def peak_memory_mb() -> dict:
    mem = PROC.memory_info()
    return {"peak_working_set_mb": getattr(mem, "peak_wset", 0) / 2 ** 20,
            "peak_private_commit_mb": getattr(mem, "peak_pagefile", 0) / 2 ** 20}


def main():
    t0 = time.perf_counter()
    try:  # keep the laptop usable
        PROC.nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception as e:
        print(f"Could not lower process priority: {e}")

    with Timer("Download / load UNSW-NB15 partition"):
        train, test, files = load_partition(download())
        features = feature_columns(train)
        enc = Encoder(train)
        X_tr, _ = enc.ordinal(train)
        X_te, unseen = enc.ordinal(test)
        y_tr, y_te = train[TARGET].to_numpy(np.int8), test[TARGET].to_numpy(np.int8)
    print(f"  train {X_tr.shape}, test {X_te.shape}; train file = {files['train']['file']}, "
          f"test file = {files['test']['file']}; RSS {rss_mb():.0f} MB", flush=True)

    with Timer("Stump scan + depth-3 tree"):
        scan = audit.stump_scan(enc, train, test, X_tr, X_te, y_tr, y_te)
        scan_path = PAPER_RESULTS / "unsw_stump_scan.csv"
        scan.to_csv(scan_path, index=False)
        tree = audit.depth3_tree(enc, train, test, X_tr, X_te, y_tr, y_te)
    print(scan.head(10)[["rank", "feature", "stump_balanced_accuracy", "rule"]].to_string(index=False))
    print(f"  depth-3 tree balanced accuracy {tree['balanced_accuracy']:.4f}; RSS {rss_mb():.0f} MB", flush=True)

    with Timer("Train/test feature-vector overlap"):
        overlap = audit.overlap(train, test, features, TARGET)
    print(f"  {overlap['share_test_rows_with_vector_in_train']:.4f} of test rows also in train; "
          f"{overlap['of_those_with_a_different_label_in_train']} of them with a different label there", flush=True)
    del train, test  # raw frames are no longer needed
    gc.collect()

    rng = np.random.default_rng(42)
    X_shap = X_te[np.sort(rng.choice(len(y_te), size=N_SHAP_ROWS, replace=False))]
    variants, shap, gains = {}, {}, {}
    for key, removed in VARIANTS.items():
        with Timer(f"XGBoost [{key}] seeds {list(SEEDS)} on {audit.XGB_PARAMS['device']}"):
            summary, booster, names = audit.run_xgb(X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, enc=enc,
                                                    removed=removed, seeds=SEEDS)
        with Timer(f"TreeSHAP [{key}] seed 42 on {N_SHAP_ROWS} test rows"):
            mean_abs, add_err = audit.treeshap(booster, names, enc, X_shap)
        total = float(mean_abs.sum())
        shap[key] = {"top10": mean_abs.head(10).to_dict(), "additivity_max_abs_err": add_err,
                     "share_ttl": float(mean_abs.reindex(TTL).fillna(0).sum() / total),
                     "share_tcp_seq": float(mean_abs.reindex(TCP_SEQ).fillna(0).sum() / total)}
        gains[key] = audit.gain_top(booster)
        variants[key] = summary
        print(f"  macro-F1 {summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_sd']:.4f}; "
              f"SHAP top-5 {list(mean_abs.index[:5])}; RSS {rss_mb():.0f} MB", flush=True)
        del booster
        gc.collect()

    best = scan.iloc[0]
    scan_cw = scan.sort_values("stump_balanced_accuracy_cw", ascending=False, kind="stable")
    best_cw = scan_cw.iloc[0]
    all_shap = shap["all"]
    memory = peak_memory_mb()
    print(f"  peak working set {memory['peak_working_set_mb']:.0f} MB", flush=True)
    save_result("unsw_audit", {
        # keys read by tests and the paper
        "best_stump_feature": best["feature"],
        "best_stump_bal_acc": float(best["stump_balanced_accuracy"]),
        "xgb_all_f1": variants["all"]["macro_f1_mean"],
        "xgb_no_ttl_f1": variants["no_ttl"]["macro_f1_mean"],
        "xgb_no_ttl_no_seq_f1": variants["no_ttl_no_seq"]["macro_f1_mean"],
        "top_features": list(all_shap["top10"]),
        # supporting measurements
        "xgb_all_f1_sd": variants["all"]["macro_f1_sd"],
        "xgb_no_ttl_f1_sd": variants["no_ttl"]["macro_f1_sd"],
        "xgb_no_ttl_no_seq_f1_sd": variants["no_ttl_no_seq"]["macro_f1_sd"],
        "xgb_all_acc": variants["all"]["accuracy_mean"],
        "xgb_no_ttl_acc": variants["no_ttl"]["accuracy_mean"],
        "xgb_no_ttl_no_seq_acc": variants["no_ttl_no_seq"]["accuracy_mean"],
        "xgb_variants": variants,
        "top_features_shap": all_shap["top10"],
        "top_features_gain": list(gains["all"]["gain"]),
        "top_features_gain_scores": gains["all"]["gain"],
        "top_features_total_gain": gains["all"]["total_gain"],
        "shap_by_variant": shap,
        "gain_by_variant": gains,
        "stump_top10": scan.head(10)[["feature", "stump_balanced_accuracy", "rule"]].to_dict("records"),
        "best_stump_cw_feature": best_cw["feature"],
        "best_stump_cw_bal_acc": float(best_cw["stump_balanced_accuracy_cw"]),
        "stump_cw_top10": scan_cw.head(10)[["feature", "stump_balanced_accuracy_cw", "rule_cw"]].to_dict("records"),
        "stump_ttl_seq": scan.set_index("feature").loc[TTL + TCP_SEQ, [
            "rank", "stump_balanced_accuracy", "rule", "stump_balanced_accuracy_cw", "rule_cw"]].to_dict("index"),
        "stump_scan_csv": str(scan_path.relative_to(PAPER_RESULTS.parents[1])),
        "depth3_tree_bal_acc": tree["balanced_accuracy"],
        "depth3_tree_columns": tree["columns_used"],
        "depth3_tree_rules": tree["rules"],
        "train_test_overlap": overlap,
        "dataset": {
            "source": "kagglehub", "ref": KAGGLE_REF, "files": files,
            "note": ("Roles assigned by row and label counts: in this mirror the file named "
                     "'training-set' holds the 82,332-row official testing partition and "
                     "'testing-set' the 175,341-row official training partition."),
            "unseen_test_categories_rows": unseen,
        },
        "setting": {
            "split": "official partition: fit on the 175,341-row training file, score on the 82,332-row testing file",
            "target": TARGET, "excluded_columns": NOT_FEATURES, "n_raw_features": len(features),
            "categorical_encoding": {
                "stumps_and_depth3_tree": ("one-hot of " + ", ".join(CATEGORICAL) + " with training-file "
                                           "categories; unseen test categories -> all-zero indicators"),
                "xgboost": ("ordinal: index in the sorted training-file categories; unseen test "
                            "categories -> NaN (missing)"),
                "n_categories_train": {c: len(enc.categories[c]) for c in CATEGORICAL},
            },
            "stump": "DecisionTreeClassifier(max_depth=1, random_state=42), unweighted, one feature "
                     "(a categorical feature uses its one-hot columns); balanced accuracy on the test file. "
                     "*_cw keys: the same stump with class_weight='balanced' (sensitivity check)",
            "depth3_tree": ("DecisionTreeClassifier(max_depth=3, random_state=42) on the numeric columns "
                            f"plus all one-hot columns ({len(enc.tree_columns)} columns)"),
            "xgb_params": {**audit.XGB_PARAMS, "num_boost_round": audit.N_ROUNDS},
            "seeds": list(SEEDS), "threshold": audit.THRESHOLD,
            "sd": "sample SD (ddof=1) over the seeds",
            "variants": VARIANTS,
            "shap": f"exact TreeSHAP (xgboost pred_contribs) of the seed-42 model on {N_SHAP_ROWS} random "
                    "test rows (numpy seed 42); mean |SHAP| per raw feature",
            "gain": "seed-42 model; 'gain' = XGBoost average gain per split, 'total_gain' = summed gain",
        },
        "memory": memory,
        "runtime_seconds": time.perf_counter() - t0,
    }, __file__, xgboost=xgb.__version__, sklearn=sklearn.__version__)


if __name__ == "__main__":
    main()
