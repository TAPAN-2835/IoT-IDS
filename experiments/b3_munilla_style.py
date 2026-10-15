"""
B3. The "all raw features" setup (tests Munilla & Khammas 2026).

Munilla & Khammas explain Edge-IIoT models trained on all 63 columns; their top SHAP
features include MQTT header fields, which our audit identifies as a shortcut (every
MQTT packet in Edge-IIoTset is Normal).

  all     every column except the two labels (61 features: addresses, ports, time,
          payloads, MQTT, ...), text columns label-encoded, random stratified 80/20
          split (seed 42), no balancing, no de-duplication.
  strict  our strict_no_mqtt feature policy, text canonicalised ("0" = "0.0"),
          same encoding and split.
XGBoost (GPU, 300 trees, depth 8) on the binary label; exact TreeSHAP (XGBoost
pred_contribs) on 20,000 test rows; top-10 features by mean |SHAP|, their Jaccard
overlap, and the shortcut group of each top feature of the leaky model.

Label encoding: integer codes in sorted order of the values (as sklearn's LabelEncoder)
for columns with up to 20,000 distinct values; for the few identifier/payload columns
with more, codes follow a fixed 64-bit hash order instead, so their millions of strings
never sit in RAM (any fixed one-to-one coding gives a tree the same information).

Low RAM: the CSV is streamed in 1 MB blocks, features and value hashes live on the GPU.
Writes results/paper/munilla_style.json.

Usage:
    python experiments/b3_munilla_style.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gc

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import src.config as cfg
from experiments.common import (Timer, device, empty_token_columns, jaccard, raw_csv_path, save_result,
                                shortcut_group, stream_raw, to_numpy, xgb_predict, xgb_train)
from src.data_loader import canonical_token

LABELS = ["Attack_label", "Attack_type"]
HIGH_CARD = ["http.file_data", "http.request.uri.query", "http.request.full_uri", "tcp.options", "tcp.payload"]
N_SHAP, SORTED_CODE_LIMIT = 20_000, 20_000


def text_columns(columns):
    """Columns that do not parse as numbers everywhere (one streamed pass)."""
    numeric = {c: True for c in columns}
    for b in stream_raw(columns, {c: pa.string() for c in columns}):
        for c in columns:
            if numeric[c]:
                try:
                    b.column(c).cast(pa.float64())
                except pa.ArrowInvalid:
                    numeric[c] = False
    return [c for c in columns if not numeric[c]]


def value_hashes(values: np.ndarray) -> np.ndarray:
    return pd.util.hash_array(values).view(np.int64)


def build(columns, text, canonicalise):
    """X (GPU, float32) and the binary label, from one streamed pass."""
    dev = device()
    num = [c for c in columns if c not in text]
    types = {**{c: pa.float32() for c in num}, **{c: pa.string() for c in text}}
    parts, hashes, y = [], {c: [] for c in text}, []
    distinct = {c: set() for c in text}
    for b in stream_raw(columns + ["Attack_label"], types):
        y.append(b.column("Attack_label").to_numpy().astype(np.int8))
        block = np.empty((b.num_rows, len(columns)), dtype=np.float32)
        for c in num:
            block[:, columns.index(c)] = b.column(c).to_numpy(zero_copy_only=False)
        parts.append(torch.from_numpy(block).to(dev))
        for c in text:
            vals = np.array(["" if v is None else v for v in b.column(c).to_pylist()], dtype=object)
            if canonicalise:
                vals = np.array([str(canonical_token(v)) for v in vals], dtype=object)
            hashes[c].append(torch.from_numpy(value_hashes(vals)).to(dev))
            if distinct[c] is not None:
                distinct[c].update(vals.tolist())
                if len(distinct[c]) > SORTED_CODE_LIMIT:
                    distinct[c] = None  # too many values: hash-order codes
    X = torch.cat(parts)
    del parts
    coding = {}
    for c in text:
        h = torch.cat(hashes[c])
        hashes[c] = None
        if distinct[c] is not None:  # LabelEncoder order: rank of the value among the sorted values
            values = sorted(distinct[c])
            hv = torch.from_numpy(value_hashes(np.array(values, dtype=object))).to(dev)
            order = torch.argsort(hv)
            pos = torch.searchsorted(hv[order], h)
            codes = order[pos]
            coding[c] = "sorted values"
        else:
            codes = torch.unique(h, return_inverse=True)[1]
            coding[c] = "hash order (> 20,000 values)"
        X[:, columns.index(c)] = codes.float()
        del h, codes
    torch.cuda.empty_cache()
    return X, np.concatenate(y).astype(int), coding


def run(name, columns, text, canonicalise):
    with Timer(f"[{name}] build {len(columns)} features"):
        X, y, coding = build(columns, text, canonicalise)
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    params = {"tree_method": "hist", "device": "cuda" if torch.cuda.is_available() else "cpu",
              "max_depth": 8, "learning_rate": 0.1, "seed": 42, "nthread": 4, "objective": "binary:logistic"}
    with Timer(f"[{name}] XGBoost + TreeSHAP"):
        booster = xgb_train(params, X[torch.from_numpy(idx_tr).to(X.device)], y[idx_tr], 300)
        X_te = X[torch.from_numpy(idx_te).to(X.device)]
        pred = (xgb_predict(booster, X_te) > 0.5).astype(int)
        sample = np.random.default_rng(42).choice(len(idx_te), N_SHAP, replace=False)
        contribs = booster.predict(xgb.DMatrix(to_numpy(X_te[torch.from_numpy(sample).to(X.device)])),
                                   pred_contribs=True)[:, :-1]
    mean_abs = np.abs(contribs).mean(axis=0)
    order = np.argsort(-mean_abs)[:10]
    res = {"n_features": len(columns), "train_rows": len(idx_tr), "test_rows": len(idx_te),
           "accuracy": float(accuracy_score(y[idx_te], pred)),
           "macro_f1": float(f1_score(y[idx_te], pred, average="macro")),
           "top10": [{"feature": columns[i], "mean_abs_shap": float(mean_abs[i])} for i in order],
           "text_coding": coding}
    print(f"[{name}] macro-F1 {res['macro_f1']:.4f} | top-10 {[columns[i] for i in order]}", flush=True)
    del X, X_te, booster
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    header = pd.read_csv(raw_csv_path(), nrows=0).columns.tolist()
    all_cols = [c for c in header if c not in LABELS]
    with Timer("Detect text columns"):
        text_all = text_columns(all_cols)
    policy = pd.read_csv(cfg.AUDIT_DIR / "strict_no_mqtt_feature_policy.csv")["feature"].tolist()
    strict_cols = [c for c in all_cols if c in policy and c not in HIGH_CARD]

    leaky = run("all", all_cols, text_all, canonicalise=False)
    strict = run("strict", strict_cols, [c for c in text_all if c in strict_cols], canonicalise=True)

    empty_cols = empty_token_columns()
    for entry in leaky["top10"]:
        entry["shortcut_group"] = shortcut_group(entry["feature"], empty_cols)
    for entry in strict["top10"]:
        entry["shortcut_group"] = shortcut_group(entry["feature"])
    top_all = [e["feature"] for e in leaky["top10"]]
    top_strict = [e["feature"] for e in strict["top10"]]
    save_result("munilla_style", {
        "setting": {"encoding": "label encoding of text columns", "split": "random 80/20, seed 42",
                    "model": "XGBoost hist, 300 trees, depth 8, lr 0.1", "shap": f"exact TreeSHAP on {N_SHAP} test rows",
                    "text_columns_all": text_all},
        "all_features": leaky, "strict": strict,
        # Headline keys for the paper
        "macro_f1_all": leaky["macro_f1"], "macro_f1_strict": strict["macro_f1"],
        "top_10_all": top_all, "top_10_strict": top_strict,
        "jaccard": jaccard(top_all, top_strict),
        "shortcut_count": sum(e["shortcut_group"] is not None for e in leaky["top10"]),
    }, __file__)


if __name__ == "__main__":
    main()
