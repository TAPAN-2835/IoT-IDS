"""
Do the SHAP explanations of the final unified CNN-GRU name what it needs? (retraining test)

The final model (train_cnn_gru_unified.py --mode final, seed 42) is retrained with the same
settings after removing
  * the 5 Edge-IIoTset packet fields and the 5 CICIoT2023 features that SHAP ranks highest
    (both in one run: the two branches are separate), and, as controls,
  * 5 random packet fields + 5 random CICIoT2023 features (N_RANDOM runs).
A removed packet field is removed everywhere it appears: its channel in the packet sequence
and the window summaries derived from it (e.g. tcp_len -> tcp_len_mean/std/max; iat -> rate,
iat_*). "Removed" = the input is held at 0 (its training mean) in every split, so it carries
no information. The SHAP ranking of a packet field counts its sequence and summary parts.

Writes results/paper/unified_cnn_gru_fidelity.json.

Usage:
    python experiments/unified/fidelity_cnn_gru.py --variant <name>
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

import src.config as cfg
from experiments.common import PAPER_RESULTS, Timer, save_result
from experiments.unified.build_edge_windows import BINARY, LENGTHS
from experiments.unified.train_cnn_gru_unified import (VARIANTS, evaluate, labels_and_source, load,
                                                       packet_field_names, predict, train)

N_RANDOM = 3


def derived_summaries(field, agg_names):
    if field in BINARY:
        return [field]
    if field in LENGTHS:
        return [f"{field}_{s}" for s in ("mean", "std", "max")]
    if field == "iat":
        return ["rate", "iat_mean", "iat_std", "iat_max", "iat_min"]
    return []


def field_ranking(expl, packet_names, agg_names):
    """Packet-field importance = sequence attribution + attribution of its window summaries."""
    total = {f: expl["all_packet_fields"].get(f, 0.0) for f in packet_names}
    for name, value in expl.get("all_window_features", {}).items():
        for field in packet_names:
            if name in derived_summaries(field, agg_names):
                total[field] += value
    return sorted(total, key=lambda k: -total[k])


def without(data, seq_idx, agg_idx, cic_idx):
    out = {}
    for split, d in data.items():
        e = dict(d)
        e["seq"], e["agg"], e["cic"] = d["seq"].clone(), d["agg"].clone(), d["cic"].clone()
        if seq_idx:
            e["seq"][:, :, seq_idx] = 0.0
        if agg_idx:
            e["agg"][:, agg_idx] = 0.0
        if cic_idx:
            e["cic"][:, cic_idx] = 0.0
        out[split] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    args = ap.parse_args()
    final = json.load(open(PAPER_RESULTS / "unified_cnn_gru.json", encoding="utf-8"))
    if final["setting"]["variant"] != args.variant:
        raise SystemExit("run the final model with this variant first")
    data, classes, agg_names, cic_names = load("random")
    packet_names = packet_field_names()
    expl = final["explanation"]
    edge_rank = field_ranking(expl["Edge-IIoTset"], packet_names, agg_names)
    cic_rank = [f["feature"] for f in expl["CICIoT2023"]["top_features"]]
    base = final["runs"]["42"]["test"]
    use_agg = VARIANTS[args.variant]["use_agg"]
    y_te, src_te = labels_and_source(data["test"])

    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    sets = [("shap_top5", edge_rank[:5], cic_rank[:5])]
    for r in range(N_RANDOM):
        sets.append((f"random{r}",
                     sorted(rng.choice([f for f in packet_names if f not in edge_rank[:5]], 5, replace=False).tolist()),
                     sorted(rng.choice([f for f in cic_names if f not in cic_rank[:5]], 5, replace=False).tolist())))
    alpha = final["setting"].get("distill_alpha", 0.0) or 0.0
    loss_kind = final["setting"].get("loss", "ce")        # match the final model's loss (focal) in every retrain
    gamma = final["setting"].get("gamma", 2.0)
    results = {}
    for label, edge_fields, cic_feats in sets:
        soft = None
        if alpha:  # the teacher must not see the removed features either
            from experiments.unified.distill_cnn_gru import teacher_oof
            drop_cols = [f"edge:{a}" for f in edge_fields for a in derived_summaries(f, agg_names) if a in agg_names]
            drop_cols += [f"cic:{c}" for c in cic_feats]
            with Timer(f"teacher without {label}"):
                oof = teacher_oof("random", drop_cols)[0]
            soft = torch.as_tensor(oof, device=data["train"]["seq"].device)
            del oof
        seq_idx = [packet_names.index(f) for f in edge_fields]
        agg_idx = [agg_names.index(a) for f in edge_fields for a in derived_summaries(f, agg_names)
                   if a in agg_names] if use_agg else []
        cic_idx = [cic_names.index(f) for f in cic_feats]
        d = without(data, seq_idx, agg_idx, cic_idx)
        with Timer(f"retrain without {label}"):
            model, _ = train(d, classes, args.variant, seed=42, log_prefix=f"[{label}] ", soft=soft, alpha=alpha,
                             loss_kind=loss_kind, gamma=gamma)
            res = evaluate(predict(model, d["test"], use_agg), y_te, src_te, classes)
        results[label] = {"edge_removed": edge_fields, "cic_removed": cic_feats}
        for ds in ("Edge-IIoTset", "CICIoT2023"):
            results[label][ds] = {"fine_macro_f1": res[ds]["fine"]["macro_f1"],
                                  "binary_macro_f1": res[ds]["binary"]["macro_f1"],
                                  "drop_fine": base[ds]["fine"]["macro_f1"] - res[ds]["fine"]["macro_f1"],
                                  "drop_binary": base[ds]["binary"]["macro_f1"] - res[ds]["binary"]["macro_f1"]}
        print(f"   {label}: Edge fine drop {results[label]['Edge-IIoTset']['drop_fine']:+.4f} | "
              f"CIC fine drop {results[label]['CICIoT2023']['drop_fine']:+.4f}", flush=True)
        del model, d, soft
        torch.cuda.empty_cache()
    summary = {}
    for ds in ("Edge-IIoTset", "CICIoT2023"):
        rnd = [results[k][ds]["drop_fine"] for k in results if k.startswith("random")]
        summary[ds] = {"shap_top5_drop_fine": results["shap_top5"][ds]["drop_fine"],
                       "random_drop_fine_mean": float(np.mean(rnd)), "random_drop_fine_max": float(np.max(rnd)),
                       "baseline_fine_macro_f1": base[ds]["fine"]["macro_f1"]}
    save_result("unified_cnn_gru_fidelity", {"variant": args.variant, "distill_alpha": alpha, "sets": results,
                                              "summary": summary,
                                              "removal": "inputs held at 0 (training mean) in every split; with "
                                                         "distillation the teacher is retrained without them too"},
                __file__)


if __name__ == "__main__":
    main()
