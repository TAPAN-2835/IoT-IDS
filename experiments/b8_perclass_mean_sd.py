"""
B8. Per-class results as mean +- SD over three seeds (matches Sharma's reporting).

  Edge-IIoTset  15 attack types, CNN-GRU with sqrt class weights (loss study,
                L_strict_sqrt_weighted_s{42,7,2024}; already trained).
  CICIoT2023    8 categories (strict features): CNN-GRU with sqrt class weights
                (CS05...) and XGBoost (CS03...). Seed 42 exists; seeds 7 and 2024
                are trained here if missing (about a minute each on the GPU).

Class names: the Edge-IIoTset reports use LabelEncoder indices (alphabetical order of
Attack_type); the mapping is checked by comparing each class's test support with 15%
of its raw row count. CICIoT2023 names come from the dataset's metadata.json.

Writes results/paper/perclass_mean_sd.csv and perclass_mean_sd.json.

Usage:
    python experiments/b8_perclass_mean_sd.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
import pandas as pd
import torch

import src.config as cfg
from experiments.common import PAPER_RESULTS, SEEDS, load_record, raw_labels, save_result
from src.ciciot import CICIOT_STRICT_DIR

EDGE_RUNS = [f"L_strict_sqrt_weighted_s{s}" for s in SEEDS]
CIC_DIR = CICIOT_STRICT_DIR / "category"
CIC_MODELS = {"CNN-GRU (sqrt weights)": "CS05_cnn_gru_category_sqrt_strict",
              "XGBoost": "CS03_xgb_category_strict"}


def cic_run_id(base, seed):
    return base if seed == 42 else f"{base}_s{seed}"


def train_missing_cic_seeds():
    """Seeds 7 and 2024 of the CICIoT2023 category models, on the same strict data as seed 42."""
    from src.train import train_xgb_gpu
    from src.training import train_dl_model
    cfg.PROCESSED_DATA_DIR = CIC_DIR
    meta = json.load(open(CIC_DIR / "metadata.json", encoding="utf-8"))
    for base in CIC_MODELS.values():
        if load_record(base)["preprocessing"]["fingerprint"] != meta["fingerprint"]:
            raise RuntimeError(f"{base} was not trained on {CIC_DIR}.")
        for seed in SEEDS[1:]:
            exp_id = cic_run_id(base, seed)
            if (cfg.EXPERIMENTS_DIR / exp_id / "experiment_record.json").exists():
                continue
            if base.startswith("CS05"):
                train_dl_model(exp_id, "CNN-GRU", "category", "multiclass", loss_type="sqrt_weighted",
                               epochs=cfg.EPOCHS, seed=seed)
            else:
                train_xgb_gpu(exp_id, "category", "multiclass", seed=seed)
            torch.cuda.empty_cache()
    cfg.PROCESSED_DATA_DIR = cfg.DATA_DIR / "processed"


def report(exp_id):
    df = pd.read_csv(cfg.EXPERIMENTS_DIR / exp_id / "classification_report.csv", index_col=0)
    # Rows are the classes in label order (indexed "0".."k" by the CNN-GRU, by class name by XGBoost),
    # followed by the summary rows.
    return df.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg", "micro avg") if i in df.index])


def edge_class_names():
    _, codes, type_names = raw_labels()  # streamed, low RAM
    counts = pd.Series(np.bincount(codes), index=type_names)
    names = sorted(counts.index)  # LabelEncoder order
    support = report(EDGE_RUNS[0])["support"].to_numpy()
    expected = np.array([counts[n] * cfg.TEST_RATIO for n in names])
    if len(support) != len(names) or np.max(np.abs(support - expected)) > 2:
        raise RuntimeError("Class supports do not match the alphabetical Attack_type mapping.")
    return names


def per_class(dataset, model, run_ids, names):
    reports = [report(r) for r in run_ids]
    rows = []
    for i, name in enumerate(names):
        vals = {m: [rep.iloc[i][c] for rep in reports] for m, c in
                (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score"))}
        rows.append({"dataset": dataset, "model": model, "class": name, "support": int(reports[0].iloc[i]["support"]),
                     **{f"{m}_{s}": (float(np.mean(v)) if s == "mean" else float(np.std(v, ddof=1)))
                        for m, v in vals.items() for s in ("mean", "sd")},
                     "n_seeds": len(run_ids)})
    f1s = [load_record(r)["macro_f1"] for r in run_ids]
    return rows, {"runs": run_ids, "macro_f1_values": f1s, "macro_f1_mean": float(np.mean(f1s)),
                  "macro_f1_sd": float(np.std(f1s, ddof=1))}


def main():
    train_missing_cic_seeds()
    rows, summary = [], {}
    r, s = per_class("Edge-IIoTset", "CNN-GRU (sqrt weights)", EDGE_RUNS, edge_class_names())
    rows += r
    summary["Edge-IIoTset | CNN-GRU (sqrt weights)"] = s
    cic_meta = json.load(open(CIC_DIR / "metadata.json", encoding="utf-8"))
    cic_names = [cic_meta["label_mapping"][str(i)] for i in range(cic_meta["n_classes"])]
    for model, base in CIC_MODELS.items():
        r, s = per_class("CICIoT2023", model, [cic_run_id(base, sd) for sd in SEEDS], cic_names)
        rows += r
        summary[f"CICIoT2023 | {model}"] = s

    df = pd.DataFrame(rows)
    df.to_csv(PAPER_RESULTS / "perclass_mean_sd.csv", index=False)
    for k, v in summary.items():
        print(f"{k}: macro-F1 {v['macro_f1_mean']:.4f} +- {v['macro_f1_sd']:.4f}")
    save_result("perclass_mean_sd", {"seeds": SEEDS, "models": summary,
                                     "table": "results/paper/perclass_mean_sd.csv"}, __file__)


if __name__ == "__main__":
    main()
