"""
B1. Replicate the Edge-IIoTset authors' pipeline (tests Ferrag et al. 2022).

The dataset paper reports 99.99% binary accuracy (DNN). We re-run its preprocessing
and show what the score depends on.

Pipeline (as described for the dataset): drop 15 columns (FERRAG_DROP), drop rows
with NaN/INF, drop duplicate rows, one-hot encode the 7 remaining text columns
(pandas-style dummies), StandardScaler (fitted on the training part), random split
stratified by attack type, 80/20 (the paper does not state its ratio; ours is 80/20,
seed 42). Models: XGBoost (GPU, 300 trees, depth 8) and a small DNN (2 hidden layers
64-32, 10 epochs; the paper's exact DNN is not fully specified), binary and 15-class.

Settings:
  replicated       the pipeline above, text values as written in the CSV
  canonicalised    the same, but "0"/"0.0" spellings of empty fields merged first
  strict           our strict_no_mqtt feature policy (no per-packet IDs, no MQTT),
                   canonicalised, same dedup and split
  strict_no_dedup  strict without dropping duplicates (bridges to our main pipeline,
                   which keeps duplicates so the test set reflects traffic frequency)

For each: row counts after every step, accuracy and Macro-F1 of both models on both
tasks, the best single-feature stump (balanced accuracy, binary), a depth-3 tree, and
the top-10 XGBoost features by gain with their shortcut group.

Low RAM: the CSV is streamed in 1 MB blocks; features go straight to the GPU, the host
keeps only per-row hashes, labels and category codes (~75 MB). Duplicates are found
by 64-bit row hashes. Writes results/paper/ferrag_replication.json.

Usage:
    python experiments/b1_ferrag_replication.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gc

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import src.config as cfg
from experiments.common import (Timer, balanced_accuracy, device, empty_token_columns, gpu_stump_scan, raw_csv_path,
                                save_result, shortcut_group, stream_raw, to_numpy, xgb_predict, xgb_train)
from src.data_loader import canonical_token
from src.models import MLP

FERRAG_DROP = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
               "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
               "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg"]
# The text columns left after FERRAG_DROP (the ones the dataset's own example code one-hot encodes).
TEXT_COLS = ["http.request.method", "http.referer", "http.request.version", "dns.qry.name.len",
             "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]
LABELS = ["Attack_label", "Attack_type"]
# Ferrag et al. 2022, centralised DNN results (accuracy only; no Macro-F1 is reported).
REPORTED = {"model": "DNN", "binary_accuracy": 0.9999, "multiclass_15_accuracy": 0.9467}
STUMP_TRAIN, STUMP_TEST, TREE_ROWS = 300_000, 100_000, 100_000


def load(columns, canonicalise):
    """One streamed pass: numeric features on the GPU, everything else as small host arrays."""
    text = [c for c in columns if c in TEXT_COLS]
    num = [c for c in columns if c not in text]
    types = {**{c: pa.float64() for c in num}, **{c: pa.string() for c in text + ["Attack_type"]}}
    cats = {c: {} for c in text}
    types_seen = {}
    num_parts, row_hash, feat_hash, valid, y_bin, y_type = [], [], [], [], [], []
    text_codes = {c: [] for c in text}
    dev = device()
    for b in stream_raw(columns + LABELS, types):
        frame = {}
        for c in num:
            frame[c] = b.column(c).to_numpy(zero_copy_only=False)
        ok = np.all(np.isfinite(np.column_stack([frame[c] for c in num])), axis=1)
        for c in text:
            col = b.column(c)
            enc = pc.dictionary_encode(col)
            values = enc.dictionary.to_pylist()
            if canonicalise:
                values = [canonical_token(v) for v in values]
            lookup = np.array([cats[c].setdefault(v, len(cats[c])) for v in values], dtype=np.int16)
            idx = enc.indices.to_numpy(zero_copy_only=False)
            is_null = col.is_null().to_numpy(zero_copy_only=False)
            ok &= ~is_null
            codes = lookup[np.nan_to_num(idx).astype(np.int64)] if len(lookup) else np.zeros(len(idx), np.int16)
            text_codes[c].append(codes)
            frame[c] = np.array(values, dtype=object)[np.nan_to_num(idx).astype(np.int64)] if len(values) else \
                np.full(len(idx), "", dtype=object)
        enc_t = pc.dictionary_encode(b.column("Attack_type"))
        t_lookup = np.array([types_seen.setdefault(v, len(types_seen)) for v in enc_t.dictionary.to_pylist()],
                            dtype=np.int8)
        y_type.append(t_lookup[enc_t.indices.to_numpy()])
        y_bin.append(b.column("Attack_label").to_numpy().astype(np.int8))
        features = pd.DataFrame(frame, copy=False)
        feat_hash.append(pd.util.hash_pandas_object(features, index=False).to_numpy())
        features["Attack_label"], features["Attack_type"] = y_bin[-1], y_type[-1]
        row_hash.append(pd.util.hash_pandas_object(features, index=False).to_numpy())
        valid.append(ok)
        num_parts.append(torch.from_numpy(np.column_stack([frame[c] for c in num]).astype(np.float32)).to(dev))
    numeric = torch.cat(num_parts)
    del num_parts
    host = {"row_hash": np.concatenate(row_hash), "feat_hash": np.concatenate(feat_hash),
            "valid": np.concatenate(valid), "y_bin": np.concatenate(y_bin), "y_type": np.concatenate(y_type),
            "codes": {c: np.concatenate(v) for c, v in text_codes.items()}}
    type_names = list(types_seen)
    return numeric, host, num, text, cats, type_names


def prepare(columns, canonicalise, dedup):
    numeric, h, num, text, cats, type_names = load(columns, canonicalise)
    counts = {"raw_rows": len(h["valid"])}
    keep = np.flatnonzero(h["valid"])
    counts["after_dropna"] = len(keep)
    if dedup:
        _, first = np.unique(h["row_hash"][keep], return_index=True)
        keep = keep[np.sort(first)]
        counts["after_dedup"] = len(keep)
    fh = h["feat_hash"][keep]
    labels_per_pattern = pd.Series(h["y_bin"][keep]).groupby(fh).nunique()
    counts["rows_whose_features_appear_with_both_labels"] = int(
        np.isin(fh, labels_per_pattern.index[labels_per_pattern > 1]).sum())

    # Feature matrix on the GPU: numeric columns, then one dummy column per text value (sorted values).
    keep_t = torch.from_numpy(keep).to(numeric.device)
    blocks, names = [numeric[keep_t]], list(num)
    del numeric
    for c in text:
        values = sorted(cats[c], key=str)
        used = np.unique(h["codes"][c][keep])
        values = [v for v in values if cats[c][v] in set(used.tolist())]
        order = {cats[c][v]: i for i, v in enumerate(values)}
        remap = np.full(len(cats[c]), -1, dtype=np.int64)
        for code, i in order.items():
            remap[code] = i
        codes = torch.from_numpy(remap[h["codes"][c][keep]]).to(keep_t.device)
        blocks.append(torch.nn.functional.one_hot(codes, len(values)).float())
        names += [f"{c}={v}" for v in values]
    X = torch.cat(blocks, dim=1)
    del blocks
    torch.cuda.empty_cache()
    counts["n_features"] = X.shape[1]
    y_type = np.array(type_names)[h["y_type"][keep]]
    return X, h["y_bin"][keep].astype(int), y_type, names, counts


def train_dnn(X_tr, y_tr, X_te, n_classes, seed=42, epochs=10, batch=4096):
    torch.manual_seed(seed)
    dev = X_tr.device
    model = MLP(X_tr.shape[1], 1 if n_classes == 2 else n_classes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss() if n_classes == 2 else torch.nn.CrossEntropyLoss()
    yt = torch.from_numpy(y_tr.astype(np.float32 if n_classes == 2 else np.int64)).to(dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X_tr), device=dev, generator=gen).split(batch):
            opt.zero_grad()
            out = model(X_tr[idx])
            loss = loss_fn(out.squeeze(1), yt[idx]) if n_classes == 2 else loss_fn(out, yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te), 65536):
            out = model(X_te[i:i + 65536])
            preds.append((torch.sigmoid(out).squeeze(1) > 0.5).long().cpu().numpy() if n_classes == 2
                         else out.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def train_xgb(X_tr, y_tr, X_te, n_classes, seed=42):
    params = {"tree_method": "hist", "device": "cuda" if torch.cuda.is_available() else "cpu",
              "max_depth": 8, "learning_rate": 0.1, "seed": seed, "nthread": 4}
    params.update({"objective": "binary:logistic"} if n_classes == 2 else
                  {"objective": "multi:softprob", "num_class": n_classes})
    booster = xgb_train(params, X_tr, y_tr, 300)
    p = xgb_predict(booster, X_te)
    return ((p > 0.5).astype(int) if n_classes == 2 else p.argmax(1)), booster


def scores(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro"))}


def feature_group(name, canonicalised, empty_cols):
    """Shortcut group of an encoded column ("col=value" for dummies)."""
    raw, _, value = name.partition("=")
    group = shortcut_group(raw)
    if group is None and not canonicalised and raw in empty_cols and value in ("0", "0.0"):
        group = 'empty-field spelling ("0" vs "0.0")'
    return group


def run_setting(name, columns, canonicalise, dedup, empty_cols):
    with Timer(f"[{name}] prepare"):
        X, y_bin, y_type, names, counts = prepare(columns, canonicalise, dedup)
    idx_tr, idx_te = train_test_split(np.arange(len(y_bin)), test_size=0.2, random_state=42, stratify=y_type)
    X_tr, X_te = X[torch.from_numpy(idx_tr).to(X.device)], X[torch.from_numpy(idx_te).to(X.device)]
    del X
    torch.cuda.empty_cache()
    mean, sd = X_tr.mean(dim=0), X_tr.std(dim=0)
    sd[sd == 0] = 1.0
    X_tr.sub_(mean).div_(sd)
    X_te.sub_(mean).div_(sd)
    classes = np.unique(y_type)
    t_tr, t_te = np.searchsorted(classes, y_type[idx_tr]), np.searchsorted(classes, y_type[idx_te])
    yb_tr, yb_te = y_bin[idx_tr], y_bin[idx_te]
    res = {"counts": {**counts, "train_rows": len(idx_tr), "test_rows": len(idx_te)},
           "binary": {}, "multiclass_15": {}}
    with Timer(f"[{name}] models"):
        pred, booster = train_xgb(X_tr, yb_tr, X_te, 2)
        res["binary"]["xgboost"] = scores(yb_te, pred)
        res["binary"]["dnn"] = scores(yb_te, train_dnn(X_tr, yb_tr, X_te, 2))
        gain = booster.get_score(importance_type="gain")
        ranked = sorted(gain.items(), key=lambda kv: -kv[1])[:10]
        res["top10_xgb_gain"] = [{"feature": names[int(k[1:])], "gain": float(v),
                                  "shortcut_group": feature_group(names[int(k[1:])], canonicalise, empty_cols)}
                                 for k, v in ranked]
        del booster
        pred, _ = train_xgb(X_tr, t_tr, X_te, len(classes))
        res["multiclass_15"]["xgboost"] = scores(t_te, pred)
        res["multiclass_15"]["dnn"] = scores(t_te, train_dnn(X_tr, t_tr, X_te, len(classes)))
        torch.cuda.empty_cache()
    with Timer(f"[{name}] single-feature scan"):
        rng = np.random.default_rng(42)
        tr = rng.choice(len(yb_tr), min(STUMP_TRAIN, len(yb_tr)), replace=False)
        te = rng.choice(len(yb_te), min(STUMP_TEST, len(yb_te)), replace=False)
        stump = gpu_stump_scan(X_tr[torch.from_numpy(tr).to(X_tr.device)], yb_tr[tr],
                               X_te[torch.from_numpy(te).to(X_te.device)], yb_te[te])
        order = np.argsort(-stump)
        tree_rows = tr[:TREE_ROWS]
        tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(
            to_numpy(X_tr[torch.from_numpy(tree_rows).to(X_tr.device)]), yb_tr[tree_rows])
        res["depth3_tree_bal_acc"] = balanced_accuracy(
            yb_te[te], tree.predict(to_numpy(X_te[torch.from_numpy(te).to(X_te.device)])))
    res["best_stump_feature"], res["best_stump_bal_acc"] = names[order[0]], float(stump[order[0]])
    res["stump_top5"] = [{"feature": names[i], "balanced_accuracy": float(stump[i])} for i in order[:5]]
    # headline keys (the paper's model is a DNN)
    res["accuracy"], res["macro_f1"] = res["binary"]["dnn"]["accuracy"], res["binary"]["dnn"]["macro_f1"]
    print(f"[{name}] binary DNN {res['binary']['dnn']} XGB {res['binary']['xgboost']} | 15-class DNN "
          f"{res['multiclass_15']['dnn']} | stump {res['best_stump_feature']} {res['best_stump_bal_acc']:.3f} "
          f"| counts {res['counts']}", flush=True)
    del X_tr, X_te
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    header = pd.read_csv(raw_csv_path(), nrows=0).columns.tolist()
    ferrag_cols = [c for c in header if c not in FERRAG_DROP + LABELS]
    policy = pd.read_csv(cfg.AUDIT_DIR / "strict_no_mqtt_feature_policy.csv")["feature"].tolist()
    high_card = ["http.file_data", "http.request.uri.query", "http.request.full_uri", "tcp.options", "tcp.payload"]
    strict_cols = [c for c in header if c in policy and c not in high_card]
    empty_cols = empty_token_columns()

    settings = {"replicated": (ferrag_cols, False, True), "canonicalised": (ferrag_cols, True, True),
                "strict": (strict_cols, True, True), "strict_no_dedup": (strict_cols, True, False)}
    results = {"reported": REPORTED}
    for name, (cols, canon, dedup) in settings.items():
        results[name] = run_setting(name, cols, canon, dedup, empty_cols)
    save_result("ferrag_replication", {
        "setting": {"split": "random 80/20 stratified by Attack_type, seed 42",
                    "scaler": "StandardScaler fitted on the training part",
                    "dedup": "exact duplicate rows (all kept columns + labels), 64-bit row hashes",
                    "xgboost": "hist, 300 trees, depth 8, lr 0.1", "dnn": "MLP 64-32, Adam 1e-3, 10 epochs, batch 4096",
                    "stump_scan": f"depth-1 Gini split per column, {STUMP_TRAIN} train / {STUMP_TEST} test rows",
                    "dropped_columns": FERRAG_DROP, "text_columns_one_hot": TEXT_COLS,
                    "strict_columns": strict_cols},
        **results}, __file__)


if __name__ == "__main__":
    main()
