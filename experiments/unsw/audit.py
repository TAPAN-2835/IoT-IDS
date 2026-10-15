"""
experiments/unsw/audit.py

Measurements for B4, all fit on the official training file and scored on the
official testing file:
  stump_scan      depth-1 tree per raw feature (categoricals via their one-hot columns)
  depth3_tree     depth-3 tree on numeric + one-hot columns
  run_xgb         XGBoost (GPU hist) for one feature set and several seeds
  treeshap        exact TreeSHAP (pred_contribs) per raw feature
  gain_top        XGBoost gain / total-gain rankings
  overlap         exact feature-vector overlap between the two files
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

from experiments.common import macro_f1
from experiments.unsw.data import CATEGORICAL

TREE_SEED = 42  # cfg.GLOBAL_SEED, as in audit_shortcuts.py
XGB_PARAMS = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
              "device": "cuda", "nthread": 4, "max_depth": 8, "eta": 0.1,
              "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 256}
N_ROUNDS = 300
THRESHOLD = 0.5  # fixed: the official split has no validation file to tune on


def _label(c) -> str:
    return "attack" if int(c) == 1 else "normal"


def _stump_rule(stump, names) -> str:
    t = stump.tree_
    if t.node_count == 1:
        return f"no split -> {_label(stump.classes_[np.argmax(t.value[0])])}"
    col = names[t.feature[0]]
    left = _label(stump.classes_[np.argmax(t.value[t.children_left[0]])])
    right = _label(stump.classes_[np.argmax(t.value[t.children_right[0]])])
    if "=" in col:  # indicator column: right branch is "this category"
        return f"{col} -> {right}; else {left}"
    return f"{col} <= {t.threshold[0]:.6g} -> {left}; else {right}"


def stump_scan(enc, train, test, X_tr, X_te, y_tr, y_te) -> pd.DataFrame:
    """Depth-1 tree on each raw feature alone.

    The ranking uses the unweighted stump (same settings as audit_shortcuts.py). The
    training file is 68% attack, so an unweighted stump can predict "attack" on both
    sides of its split; the class-weighted stump (*_cw columns) is a sensitivity check.
    """
    rows = []
    for j, feat in enumerate(enc.raw_features):
        if feat in CATEGORICAL:
            A_tr, A_te = enc.onehot(train, feat), enc.onehot(test, feat)
            names = [f"{feat}={v}" for v in enc.categories[feat]]
        else:
            A_tr, A_te, names = X_tr[:, [j]], X_te[:, [j]], [feat]
        stump = DecisionTreeClassifier(max_depth=1, random_state=TREE_SEED).fit(A_tr, y_tr)
        stump_cw = DecisionTreeClassifier(max_depth=1, random_state=TREE_SEED,
                                          class_weight="balanced").fit(A_tr, y_tr)
        pred = stump.predict(A_te)
        rows.append({"feature": feat,
                     "kind": "categorical (one-hot)" if feat in CATEGORICAL else "numeric",
                     "n_unique_train": int(train[feat].nunique()),
                     "stump_balanced_accuracy": balanced_accuracy_score(y_te, pred),
                     "stump_accuracy": accuracy_score(y_te, pred),
                     "train_balanced_accuracy": balanced_accuracy_score(y_tr, stump.predict(A_tr)),
                     "rule": _stump_rule(stump, names),
                     "stump_balanced_accuracy_cw": balanced_accuracy_score(y_te, stump_cw.predict(A_te)),
                     "rule_cw": _stump_rule(stump_cw, names)})
    scan = pd.DataFrame(rows).sort_values("stump_balanced_accuracy", ascending=False, kind="stable")
    scan.insert(0, "rank", np.arange(1, len(scan) + 1))
    return scan.reset_index(drop=True)


def depth3_tree(enc, train, test, X_tr, X_te, y_tr, y_te) -> dict:
    A_tr = enc.tree_matrix(train, X_tr)
    tree = DecisionTreeClassifier(max_depth=3, random_state=TREE_SEED).fit(A_tr, y_tr)
    del A_tr
    pred = tree.predict(enc.tree_matrix(test, X_te).tocsr())
    used = sorted({enc.tree_columns[f] for f in tree.tree_.feature if f >= 0})
    return {"balanced_accuracy": balanced_accuracy_score(y_te, pred), "columns_used": used,
            "rules": export_text(tree, feature_names=enc.tree_columns, decimals=3)}


def _scores(y, p) -> dict:
    pred = (p > THRESHOLD).astype(int)
    return {"macro_f1": macro_f1(y, pred), "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "roc_auc": roc_auc_score(y, p)}


def _mean_sd(per_seed: dict) -> dict:
    out = {}
    for metric in next(iter(per_seed.values())):
        v = np.array([s[metric] for s in per_seed.values()])
        out[f"{metric}_mean"], out[f"{metric}_sd"] = float(v.mean()), float(v.std(ddof=1))
    return out


def run_xgb(enc, X_tr, y_tr, X_te, y_te, removed, seeds, keep_seed=42):
    """Train one XGBoost per seed without the raw features in `removed`.

    Returns (summary dict, booster of `keep_seed`, kept feature names). The training
    matrix is binned once and shared by the seeds (seed only changes subsampling).
    """
    keep = [j for j, c in enumerate(enc.raw_features) if c not in set(removed)]
    names = [enc.raw_features[j] for j in keep]
    dtrain = xgb.QuantileDMatrix(X_tr[:, keep], label=y_tr, feature_names=names,
                                 max_bin=XGB_PARAMS["max_bin"], nthread=XGB_PARAMS["nthread"])
    dtest = xgb.DMatrix(X_te[:, keep], feature_names=names, nthread=XGB_PARAMS["nthread"])
    per_seed, kept = {}, None
    for seed in seeds:
        booster = xgb.train({**XGB_PARAMS, "seed": seed}, dtrain, num_boost_round=N_ROUNDS)
        per_seed[seed] = _scores(y_te, booster.predict(dtest))
        if seed == keep_seed:
            kept = booster
        print(f"    seed {seed}: macro-F1 {per_seed[seed]['macro_f1']:.4f} | "
              f"acc {per_seed[seed]['accuracy']:.4f} | AUC {per_seed[seed]['roc_auc']:.4f}", flush=True)
    del dtrain, dtest
    summary = {"removed": list(removed), "n_features": len(keep), "per_seed": per_seed, **_mean_sd(per_seed)}
    return summary, kept, names


def gain_top(booster, k=10) -> dict:
    """Top-k features by XGBoost 'gain' (average gain per split) and by 'total_gain'."""
    out = {}
    for kind in ("gain", "total_gain"):
        score = booster.get_score(importance_type=kind)
        out[kind] = dict(sorted(score.items(), key=lambda kv: -kv[1])[:k])
    return out


def treeshap(booster, names, enc, X_sample) -> tuple:
    """(mean |SHAP| per raw feature sorted descending, max additivity error vs the margin)."""
    cols = [enc.raw_features.index(n) for n in names]
    dm = xgb.DMatrix(X_sample[:, cols], feature_names=names, nthread=XGB_PARAMS["nthread"])
    contribs = booster.predict(dm, pred_contribs=True)  # (n, len(names) + 1), last column = bias
    margin = booster.predict(dm, output_margin=True)
    additivity_err = float(np.max(np.abs(contribs.sum(axis=1) - margin)))
    mean_abs = pd.Series(np.abs(contribs[:, :-1]).mean(axis=0), index=names).sort_values(ascending=False)
    return mean_abs, additivity_err


def overlap(train: pd.DataFrame, test: pd.DataFrame, features: list, target: str) -> dict:
    """Test rows whose exact raw feature vector also occurs in the training file.

    Rows are matched by 64-bit hashes of the raw values (pandas hash_pandas_object; both
    files share dtypes), then every match is checked value by value against a training
    row with the same hash, so a hash collision cannot count as a match.
    """
    h_tr = pd.util.hash_pandas_object(train[features], index=False).to_numpy()
    h_te = pd.util.hash_pandas_object(test[features], index=False).to_numpy()
    g = (pd.DataFrame({"h": h_tr, "y": train[target].to_numpy(), "i": np.arange(len(train))})
         .groupby("h").agg(n_train=("y", "size"), n_train_attack=("y", "sum"), first=("i", "first")))
    m = g.reindex(h_te)
    in_train = m["n_train"].notna().to_numpy()
    te_idx = np.flatnonzero(in_train)
    tr_idx = m["first"].to_numpy()[te_idx].astype(np.int64)
    mismatch = np.zeros(len(te_idx), dtype=bool)
    for c in features:
        a, b = test[c].to_numpy()[te_idx], train[c].to_numpy()[tr_idx]
        mismatch |= (a.astype(str) != b.astype(str)) if c in CATEGORICAL else (a != b)
    if mismatch.any():
        raise RuntimeError(f"{int(mismatch.sum())} hash matches are not exact matches (hash collision).")

    n_train = m["n_train"].fillna(0).to_numpy()
    n_att = m["n_train_attack"].fillna(0).to_numpy()
    y = test[target].to_numpy()
    other = np.where(y == 1, n_train - n_att, n_att)  # train copies carrying the other label
    some_other, only_other = in_train & (other > 0), in_train & (other == n_train)
    n_in = int(in_train.sum())
    cats = test["attack_cat"].astype(str).to_numpy()

    def share(mask, of):
        return float(mask[of].mean()) if of.any() else None

    return {
        "method": "64-bit row hashes of the 42 raw features, every match verified value by value",
        "features_compared": len(features),
        "test_rows": len(test),
        "test_rows_with_vector_in_train": n_in,
        "share_test_rows_with_vector_in_train": n_in / len(test),
        "share_by_label": {"normal": share(in_train, y == 0), "attack": share(in_train, y == 1)},
        "share_by_attack_cat": {c: share(in_train, cats == c) for c in sorted(set(cats))},
        "of_those_with_a_different_label_in_train": int(some_other.sum()),
        "of_those_with_only_different_labels_in_train": int(only_other.sum()),
        "share_of_overlapping_with_a_different_label": float(some_other.sum() / n_in) if n_in else None,
        "distinct_test_vectors": int(len(np.unique(h_te))),
        "within_train_duplicate_rows": int(len(h_tr) - len(g)),
        "within_test_duplicate_rows": int(len(h_te) - len(np.unique(h_te))),
        "train_vectors_with_both_labels": int(((g["n_train_attack"] > 0) & (g["n_train_attack"] < g["n_train"])).sum()),
    }
