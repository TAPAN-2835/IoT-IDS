"""
Knowledge distillation into the unified CNN-GRU (validation experiment).

Teacher: the unified XGBoost (compact configuration). Its predictions for the training rows
are made out of fold (5 folds; each row is predicted by a model that did not see it), so
the soft targets are not just the memorised labels. Student: the CNN-GRU (chosen
architecture), trained on (1 - alpha) * class-weighted cross-entropy + alpha * KL(teacher ||
student). Only the student is kept; the teacher is used at training time only.

Compared on validation with the same CNN-GRU trained without the teacher (search result).
The teacher's out-of-fold probabilities are cached in data/processed_unified/teacher_oof.npy
for the final runs (train_cnn_gru_unified.py --distill).

Writes results/paper/unified_cnn_gru_distill.json.

Usage:
    python experiments/unified/distill_cnn_gru.py --variant seq_agg_w
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import src.config as cfg
from experiments.common import PAPER_RESULTS, Timer, save_result
from experiments.unified.compact_and_explain import train as train_xgb
from experiments.unified.train_cnn_gru_unified import (evaluate, labels_and_source, load, predict, selection_score,
                                                       train, VARIANTS)
from experiments.unified.train_unified import CHUNK, load_unified
from experiments.common import to_numpy
import xgboost as xgb

TEACHER = {"max_depth": 8, "learning_rate": 0.2, "rounds": 300}
OOF_DIR = cfg.DATA_DIR / "processed_unified"


def oof_path(edge_split="random"):
    return OOF_DIR / f"teacher_oof{'' if edge_split == 'random' else '_' + edge_split}.npy"


def teacher_oof(edge_split="random", drop_columns=()):
    """Out-of-fold teacher probabilities for the training rows; drop_columns: union-feature names to remove."""
    data, classes, names = load_unified(edge_split)
    if drop_columns:
        keep = torch.as_tensor([i for i, n in enumerate(names) if n not in set(drop_columns)],
                               device=data["train"][0].device)
        data = {sp: (X[:, keep], y, src) for sp, (X, y, src) in data.items()}
    X, y, src = data["train"]
    K = len(classes)
    oof = np.zeros((len(y), K), dtype=np.float32)
    for k, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=cfg.GLOBAL_SEED).split(y, y)):
        with Timer(f"teacher fold {k + 1}/5"):
            fit_t = torch.as_tensor(fit, device=X.device)
            fold = {"train": (X[fit_t], y[fit], src[fit]), "val": data["val"]}
            b = train_xgb(fold, K, TEACHER)
            Xh = X[torch.as_tensor(held, device=X.device)]
            oof[held] = np.concatenate([b.predict(xgb.DMatrix(to_numpy(Xh[i:i + CHUNK])),
                                                  iteration_range=(0, b.best_iteration + 1))
                                        for i in range(0, len(Xh), CHUNK)])
            del fold, b, Xh
            torch.cuda.empty_cache()
    oof_f1 = evaluate(oof.argmax(1), y, src, classes)
    del data, X
    torch.cuda.empty_cache()
    return oof, y, classes, oof_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="seq_agg_w")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5])
    ap.add_argument("--edge-split", choices=["random", "time"], default="random")
    ap.add_argument("--teacher-only", action="store_true")
    args = ap.parse_args()
    path = oof_path(args.edge_split)
    if path.exists():
        oof = np.load(path)
        teacher_quality = None
    else:
        oof, y_xgb, _, teacher_quality = teacher_oof(args.edge_split)
        np.save(path, oof)
    if args.teacher_only:
        print(f"teacher saved to {path}")
        return
    data, classes, _, _ = load("random")
    y_tr, _ = labels_and_source(data["train"])
    if len(oof) != len(y_tr) or (teacher_quality is not None and not np.array_equal(y_xgb, y_tr)):
        raise RuntimeError("teacher rows are not aligned with the CNN-GRU training rows")
    soft = torch.as_tensor(oof, device=data["train"]["seq"].device)
    search = {v["variant"]: v for f in ("unified_cnn_gru_search.json", "unified_cnn_gru_search_round2.json")
              for v in json.load(open(PAPER_RESULTS / f, encoding="utf-8"))["variants"]}
    rows = []
    y_va, src_va = labels_and_source(data["val"])
    for alpha in args.alphas:
        with Timer(f"student {args.variant} alpha {alpha}"):
            model, info = train(data, classes, args.variant, seed=42, log_prefix=f"[a{alpha}] ", soft=soft, alpha=alpha)
        res = evaluate(predict(model, data["val"], VARIANTS[args.variant]["use_agg"]), y_va, src_va, classes)
        rows.append({"alpha": alpha, "val_score": selection_score(res), "best_epoch": info["best_epoch"],
                     "val_edge_fine": res["Edge-IIoTset"]["fine"]["macro_f1"],
                     "val_cic_fine": res["CICIoT2023"]["fine"]["macro_f1"]})
        print(rows[-1], flush=True)
        del model
        torch.cuda.empty_cache()
    save_result("unified_cnn_gru_distill", {
        "teacher": TEACHER, "teacher_out_of_fold_train_scores": teacher_quality,
        "student_variant": args.variant, "students": rows,
        "without_teacher_val_score": search[args.variant]["val_score"],
    }, __file__)


if __name__ == "__main__":
    main()
