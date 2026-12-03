"""Two-stage head for the confusable CICIoT2023 categories (the #1 'outshine' experiment).

The 22-class CNN-GRU trails on CICIoT2023 because two clusters of categories are mutually confused
(diagnosed in docs/MENTOR_FEEDBACK_RESPONSE.md): {DoS, DDoS} and {Web, Recon, BruteForce}. A single
flat 22-way head is pulled by all classes at once. Here we keep the trained CNN-GRU encoder frozen,
take its 256-d embedding of each CICIoT2023 record, and train a small *specialist* classifier for each
confusable cluster. At inference: if the flat head (stage 1) lands a record inside a cluster, the
cluster's specialist (stage 2) decides the fine class; otherwise the stage-1 label stands.

Frozen encoder + logistic-regression specialists, so this is cheap and adds ~0 size. If the embedding
genuinely separates the pair, the specialist finds it; if it does not, the gain is ~0 and that is an
honest confirmation of the feature ceiling (XGBoost fails on the same classes).

Reads the seed-42 focal checkpoint; writes results/paper/two_stage_head.json. No retraining of the CNN.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.unified.train_cnn_gru_unified import load, VARIANTS
from src.models import UnifiedCNNGRU
from experiments.common import device

GROUPS = [["DoS", "DDoS"], ["Web", "Recon", "BruteForce"]]
V = VARIANTS["seq_agg_w"]


@torch.no_grad()
def cic_embeddings(model, cic, chunk=16384):
    out = [model.encode_cic(cic[i:i + chunk]).cpu().numpy() for i in range(0, len(cic), chunk)]
    return np.concatenate(out)


@torch.no_grad()
def cic_logits(model, cic, chunk=16384):
    out = [model(None, None, cic[i:i + chunk]).cpu().numpy() for i in range(0, len(cic), chunk)]
    return np.concatenate(out)


def main():
    data, classes, *_ = load("random")
    dev = device()
    tr = data["train"]
    model = UnifiedCNNGRU(d_packet=tr["seq"].shape[2], d_cic=tr["cic"].shape[1], num_classes=len(classes),
                          d_agg=tr["agg"].shape[1], conv_filters=V["conv_filters"], gru_units=V["gru_units"],
                          dense_units=V["dense_units"], dropout=0.2).to(dev)
    model.load_state_dict(torch.load(ROOT / "results/experiments/U_cnn_gru_seq_s42/best_model.pt", map_location=dev))
    model.eval()

    CIC = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
    cic_ids = [classes.index(c) for c in CIC]
    cid = {c: classes.index(c) for c in CIC}

    emb_tr = cic_embeddings(model, tr["cic"]); y_tr = tr["y_cic"]
    emb_te = cic_embeddings(model, data["test"]["cic"]); y_te = data["test"]["y_cic"]

    stage1_te = cic_logits(model, data["test"]["cic"]).argmax(1)
    final = stage1_te.copy()

    specialists = {}
    for group in GROUPS:
        gids = [cid[c] for c in group]
        m_tr = np.isin(y_tr, gids)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", multi_class="multinomial", C=1.0)
        clf.fit(emb_tr[m_tr], y_tr[m_tr])
        specialists["+".join(group)] = clf
        route = np.isin(stage1_te, gids)                 # stage-1 landed this record in the cluster
        if route.any():
            final[route] = clf.predict(emb_te[route])
        print(f"specialist {group}: trained on {m_tr.sum()} rows, routed {route.sum()} test records", flush=True)

    base = f1_score(y_te, stage1_te, labels=cic_ids, average="macro", zero_division=0)
    new = f1_score(y_te, final, labels=cic_ids, average="macro", zero_division=0)
    per = {}
    for c in CIC:
        f0 = f1_score(y_te == cid[c], stage1_te == cid[c], zero_division=0)
        f1v = f1_score(y_te == cid[c], final == cid[c], zero_division=0)
        per[c] = {"stage1": round(float(f0), 3), "two_stage": round(float(f1v), 3)}

    out = {"note": "frozen CNN-GRU encoder + per-cluster logistic-regression specialists, seed-42 focal model",
           "groups": GROUPS,
           "cic_fine_macro_f1": {"stage1": round(float(base), 4), "two_stage": round(float(new), 4),
                                 "delta": round(float(new - base), 4)},
           "per_class_f1": per}
    print(json.dumps(out, indent=2))
    (ROOT / "results/paper/two_stage_head.json").write_text(json.dumps(out, indent=2))
    print("\nsaved -> results/paper/two_stage_head.json")


if __name__ == "__main__":
    main()
