"""
The project's final model: ONE CNN-GRU for Edge-IIoTset and CICIoT2023 (src.models.UnifiedCNNGRU).

Edge-IIoTset windows are given to the network as what they are: a sequence of 10
consecutive packets, each a vector of 40 behavioural packet fields plus the time since
the previous packet. The convolution reads neighbouring packets and the GRU follows the
window in time. CICIoT2023 records (flow-window summaries without packet order) go through
the original CNN-GRU over feature positions. Both feed one classifier over 20 classes
(Benign + 12 Edge-IIoTset attack types + 7 CICIoT2023 attack categories).

Data and splits are those of train_unified.py (CICIoT2023: its existing split; Edge-IIoTset:
the stratified random window split, or --edge-split time). Training: mixed batches from
both datasets, square-root class weights, Adam with cosine decay, early stopping on the
validation score (mean of the two datasets' fine-label Macro-F1). Test data is used once.

Modes:
  search  a few architectures, seed 42, validation only -> results/paper/unified_cnn_gru_search.json
  final   the chosen architecture, seeds 42/7/2024, test scores, SHAP (per packet field and per
          time step) -> results/paper/unified_cnn_gru[_time].json, checkpoints in
          results/experiments/U_cnn_gru_seq_s<seed>/

Usage:
    python experiments/unified/train_cnn_gru_unified.py --mode search
    python experiments/unified/train_cnn_gru_unified.py --mode final --variant <name>
    python experiments/unified/train_cnn_gru_unified.py --mode final --variant <name> --edge-split time --seeds 42
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow: release freed buffers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import io
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shap
import torch
import torch.nn as nn

import src.config as cfg
from experiments.b9_event_level import unwrap_midnight
from experiments.common import (SEEDS, Timer, device, load_labels, load_split_tensor, save_result, stream_raw)
from experiments.unified.build_edge_windows import NUMERIC, TEXT, capture_seconds, frame_seconds, packet_features
from experiments.unified.train_unified import EDGE_PATH, CIC_DIR, class_weights, evaluate, selection_score
from src.models import UnifiedCNNGRU

W = 10
PACKET_FIELDS = None  # filled from build_edge_windows.BINARY + LENGTHS at import below
VARIANTS = {
    "seq":       {"use_agg": False, "conv_filters": 64, "gru_units": 128, "dense_units": 64},
    "seq_agg":   {"use_agg": True, "conv_filters": 64, "gru_units": 128, "dense_units": 64},
    "seq_agg_w": {"use_agg": True, "conv_filters": 128, "gru_units": 256, "dense_units": 128},
    # second round (validation only): wider still, and the same width trained longer
    "seq_agg_xw": {"use_agg": True, "conv_filters": 256, "gru_units": 384, "dense_units": 256,
                   "epochs": 60, "patience": 8},
    "seq_agg_w_long": {"use_agg": True, "conv_filters": 128, "gru_units": 256, "dense_units": 128,
                       "epochs": 60, "patience": 8, "lr": 2e-3},
}
ROUNDS = {1: ["seq", "seq_agg", "seq_agg_w"], 2: ["seq_agg_xw", "seq_agg_w_long"]}
TRAIN = {"lr": 3e-3, "batch": 8192, "epochs": 40, "patience": 6, "dropout": 0.2}


def packet_field_names():
    from experiments.unified.build_edge_windows import BINARY, LENGTHS
    return BINARY + LENGTHS + ["iat"]


# ── data ───────────────────────────────────────────────────────────────────────

def edge_sequences(start_rows: np.ndarray, dev) -> torch.Tensor:
    """(n_windows, W, 41) packet sequences rebuilt from the raw CSV (streamed, GPU-resident)."""
    types = {c: pa.float32() for c in NUMERIC}
    types.update({c: pa.string() for c in TEXT})
    parts, times, codes, lookup = [], [], [], {}
    for b in stream_raw(NUMERIC + TEXT, types):
        parts.append(torch.from_numpy(packet_features(b)).to(dev))
        times.append(frame_seconds(b.column("frame.time")))
        enc = pc.dictionary_encode(b.column("Attack_type"))
        local = np.array([lookup.setdefault(v, len(lookup)) for v in enc.dictionary.to_pylist()], np.int8)
        codes.append(local[enc.indices.to_numpy()])
    P, t, code = torch.cat(parts), np.concatenate(times), np.concatenate(codes)
    del parts
    tu = np.zeros(len(t))
    row_has_time = np.ones(len(t), dtype=bool)
    change = np.flatnonzero(code[1:] != code[:-1]) + 1
    for s, e in zip(np.concatenate([[0], change]), np.concatenate([change, [len(code)]])):
        tsec, has_time = capture_seconds(t[s:e])
        tu[s:e] = tsec                                               # zeros for DDoS_UDP / MITM
        if not has_time:
            row_has_time[s:e] = False
    idx = torch.as_tensor(start_rows[:, None] + np.arange(W)[None, :], device=dev)
    seq = P[idx]                                                    # (n, W, 40)
    seq[:, :, -4:] = torch.log1p(seq[:, :, -4:])                     # length fields
    tw = torch.as_tensor(tu, device=dev)[idx]
    iat = torch.cat([torch.zeros_like(tw[:, :1]), torch.diff(tw, dim=1).abs()], dim=1)
    seq = torch.cat([seq, torch.log1p(iat * 1e3).float()[:, :, None]], dim=2)
    # recovered captures (DDoS_UDP, MITM) have no timestamps, so their per-packet iat was set to 0 above;
    # impute it by copying the iat row of a random real window, matching build_edge_windows' window-level
    # timing imputation so recovered windows carry no timing sentinel the model could exploit.
    win_recovered = ~row_has_time[start_rows]
    if win_recovered.any():
        rng = np.random.default_rng(cfg.GLOBAL_SEED)
        real = np.flatnonzero(~win_recovered)
        rec = np.flatnonzero(win_recovered)
        pick = torch.as_tensor(real[rng.choice(len(real), size=len(rec))], device=dev)
        seq[torch.as_tensor(rec, device=dev), :, -1] = seq[pick, :, -1]
    del P
    torch.cuda.empty_cache()
    return seq


def load(edge_split: str):
    dev = device()
    meta = json.loads(EDGE_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    cols = pq.read_table(EDGE_PATH, columns=["attack_type", f"split_{edge_split}", "start_row"])
    e_type = np.array(["Benign" if t == "Normal" else t for t in cols.column(0).to_pylist()])
    e_split = np.array(cols.column(1).to_pylist())
    start = cols.column(2).to_numpy()
    with Timer("Rebuild Edge-IIoTset packet sequences on the GPU"):
        seq = edge_sequences(start, dev)
    agg = torch.empty((len(e_type), len(meta["features"])), dtype=torch.float32, device=dev)
    for j, c in enumerate(meta["features"]):
        agg[:, j] = torch.from_numpy(np.array(pq.read_table(EDGE_PATH, columns=[c]).column(0).to_numpy(),
                                              dtype=np.float32)).to(dev)
    cic_meta = json.loads((CIC_DIR / "metadata.json").read_text(encoding="utf-8"))
    cic_names = [cic_meta["label_mapping"][str(i)] for i in range(cic_meta["n_classes"])]
    classes = ["Benign"] + sorted(set(e_type) - {"Benign"}) + sorted(set(cic_names) - {"Benign"})
    cidx = {c: i for i, c in enumerate(classes)}
    tr = torch.as_tensor(e_split == "train", device=dev)
    s_mu, s_sd = seq[tr].mean(dim=(0, 1)), seq[tr].std(dim=(0, 1)).clamp(min=1e-6)
    a_mu, a_sd = agg[tr].mean(0), agg[tr].std(0).clamp(min=1e-6)
    seq, agg = (seq - s_mu) / s_sd, (agg - a_mu) / a_sd
    data = {}
    for split in ("train", "val", "test"):
        m = torch.as_tensor(e_split == split, device=dev)
        yc = np.array([cidx[cic_names[i]] for i in load_labels(split, data_dir=CIC_DIR)])
        data[split] = {"seq": seq[m], "agg": agg[m], "y_edge": np.array([cidx[t] for t in e_type[e_split == split]]),
                       "cic": load_split_tensor(split, dev, data_dir=CIC_DIR), "y_cic": yc}
    del seq, agg
    torch.cuda.empty_cache()
    return data, classes, meta["features"], cic_meta["feature_names"]


# ── training ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, d, use_agg, chunk=16384):
    model.eval()
    pe = [model(d["seq"][i:i + chunk], d["agg"][i:i + chunk] if use_agg else None, None).argmax(1)
          for i in range(0, len(d["seq"]), chunk)]
    pcic = [model(None, None, d["cic"][i:i + chunk]).argmax(1) for i in range(0, len(d["cic"]), chunk)]
    return torch.cat(pe + pcic).cpu().numpy()


def labels_and_source(d):
    y = np.concatenate([d["y_edge"], d["y_cic"]])
    src = np.concatenate([np.zeros(len(d["y_edge"]), np.int8), np.ones(len(d["y_cic"]), np.int8)])
    return y, src


def train(data, classes, variant, seed, log_prefix="", soft=None, alpha=0.5, loss_kind="ce", gamma=2.0):
    """soft: optional teacher probabilities for the training rows, (n_edge + n_cic, K) on the GPU in the
    same row order (knowledge distillation: loss = (1 - alpha) * CE + alpha * KL(teacher || model)).
    loss_kind: 'ce' = square-root-weighted cross-entropy; 'focal' = class-weighted focal loss (gamma),
    which handles the imbalanced minority attack types without the XGBoost distillation dependency."""
    v = VARIANTS[variant]
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    tr, va = data["train"], data["val"]
    K = len(classes)
    model = UnifiedCNNGRU(d_packet=tr["seq"].shape[2], d_cic=tr["cic"].shape[1], num_classes=K,
                          d_agg=tr["agg"].shape[1] if v["use_agg"] else 0, conv_filters=v["conv_filters"],
                          gru_units=v["gru_units"], dense_units=v["dense_units"], dropout=TRAIN["dropout"]).to(dev)
    y_tr, _ = labels_and_source(tr)
    w = torch.as_tensor(class_weights(y_tr, K, "sqrt"), dtype=torch.float32, device=dev)
    ce = nn.CrossEntropyLoss(weight=w)

    def loss_fn(logits, target):
        if loss_kind == "focal":                                    # class-weighted focal loss
            logp = torch.log_softmax(logits, dim=1)
            logpt = logp.gather(1, target[:, None]).squeeze(1)
            return (-w[target] * (1 - logpt.exp()).pow(gamma) * logpt).mean()
        return ce(logits, target)
    epochs, patience = v.get("epochs", TRAIN["epochs"]), v.get("patience", TRAIN["patience"])
    opt = torch.optim.Adam(model.parameters(), lr=v.get("lr", TRAIN["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ye, yc = torch.as_tensor(tr["y_edge"], device=dev), torch.as_tensor(tr["y_cic"], device=dev)
    nE, nC = len(ye), len(yc)
    n_batches = -(-(nE + nC) // TRAIN["batch"])
    gen = torch.Generator(device=dev).manual_seed(seed)
    y_va, src_va = labels_and_source(va)
    best = {"score": -1.0}
    bad, history = 0, []
    for epoch in range(epochs):
        model.train()
        pe = torch.randperm(nE, device=dev, generator=gen).tensor_split(n_batches)
        pcix = torch.randperm(nC, device=dev, generator=gen).tensor_split(n_batches)
        total = 0.0
        for ie, ic in zip(pe, pcix):
            opt.zero_grad()
            logits = model(tr["seq"][ie], tr["agg"][ie] if v["use_agg"] else None, tr["cic"][ic])
            loss = loss_fn(logits, torch.cat([ye[ie], yc[ic]]))
            if soft is not None:
                target = torch.cat([soft[ie], soft[nE + ic]])
                kd = nn.functional.kl_div(torch.log_softmax(logits, dim=1), target, reduction="batchmean")
                loss = (1 - alpha) * loss + alpha * kd
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        res = evaluate(predict(model, va, v["use_agg"]), y_va, src_va, classes)
        score = selection_score(res)
        history.append({"epoch": epoch + 1, "train_loss": total / n_batches, "val_score": score,
                        "val_edge_fine": res["Edge-IIoTset"]["fine"]["macro_f1"],
                        "val_cic_fine": res["CICIoT2023"]["fine"]["macro_f1"]})
        print(f"{log_prefix}epoch {epoch + 1:2d} loss {total / n_batches:.4f} | val Edge fine "
              f"{history[-1]['val_edge_fine']:.4f} CIC fine {history[-1]['val_cic_fine']:.4f}", flush=True)
        if score > best["score"] + 1e-4:
            best = {"score": score, "epoch": epoch + 1,
                    "state": {k: t.detach().clone() for k, t in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_val_score": best["score"], "history": history}


# ── explanation ────────────────────────────────────────────────────────────────

class _AttackScore(nn.Module):
    """P(attack) = 1 - P(Benign) of one branch, for SHAP."""
    def __init__(self, model, branch, benign):
        super().__init__()
        self.m, self.branch, self.benign = model, branch, benign

    def forward(self, *x):
        if self.branch == "edge":
            logits = self.m(x[0], x[1] if len(x) > 1 else None, None)
        else:
            logits = self.m(None, None, x[0])
        return (1 - torch.softmax(logits, dim=1)[:, self.benign]).unsqueeze(1)


def explain(model, data, classes, use_agg, packet_names, agg_names, cic_names, n_bg=200, n_ex=500):
    benign = classes.index("Benign")
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    tr, te = data["train"], data["test"]
    out = {}
    model.eval()
    with torch.backends.cudnn.flags(enabled=False):  # GRU backward in eval mode
        bi = torch.as_tensor(rng.choice(len(tr["seq"]), n_bg, replace=False), device=tr["seq"].device)
        ei = torch.as_tensor(rng.choice(len(te["seq"]), n_ex, replace=False), device=te["seq"].device)
        wrapper = _AttackScore(model, "edge", benign)
        bg = [tr["seq"][bi]] + ([tr["agg"][bi]] if use_agg else [])
        ex = [te["seq"][ei]] + ([te["agg"][ei]] if use_agg else [])
        torch.manual_seed(0)
        sv = shap.GradientExplainer(wrapper, bg if use_agg else bg[0]).shap_values(ex if use_agg else ex[0])
        sv = sv if isinstance(sv, list) else [sv]
        seq_sv = np.abs(np.asarray(sv[0])).squeeze(-1) if np.asarray(sv[0]).ndim == 4 else np.abs(np.asarray(sv[0]))
        per_field = seq_sv.sum(axis=1).mean(axis=0)                 # summed over time
        per_step = seq_sv.sum(axis=2).mean(axis=0)                  # summed over fields
        edge = {"top_packet_fields": [{"feature": packet_names[i], "mean_abs_shap": float(per_field[i])}
                                      for i in np.argsort(-per_field)[:10]],
                "all_packet_fields": {packet_names[i]: float(per_field[i]) for i in range(len(packet_names))},
                "per_time_step": [float(x) for x in per_step]}
        if use_agg:
            agg_sv = np.abs(np.asarray(sv[1]))
            agg_sv = agg_sv.squeeze(-1) if agg_sv.ndim == 3 else agg_sv
            agg_imp = agg_sv.mean(axis=0)
            edge["top_window_features"] = [{"feature": agg_names[i], "mean_abs_shap": float(agg_imp[i])}
                                           for i in np.argsort(-agg_imp)[:10]]
            edge["all_window_features"] = {agg_names[i]: float(agg_imp[i]) for i in range(len(agg_names))}
            edge["share_sequence_vs_summary"] = float(per_field.sum() / (per_field.sum() + agg_imp.sum()))
        out["Edge-IIoTset"] = edge
        bi = torch.as_tensor(rng.choice(len(tr["cic"]), n_bg, replace=False), device=tr["cic"].device)
        ei = torch.as_tensor(rng.choice(len(te["cic"]), n_ex, replace=False), device=te["cic"].device)
        torch.manual_seed(0)
        cv = np.abs(np.asarray(shap.GradientExplainer(_AttackScore(model, "cic", benign), tr["cic"][bi])
                               .shap_values(te["cic"][ei])))
        cv = cv.squeeze(-1) if cv.ndim == 3 else cv
        imp = cv.mean(axis=0)
        out["CICIoT2023"] = {"top_features": [{"feature": cic_names[i], "mean_abs_shap": float(imp[i])}
                                              for i in np.argsort(-imp)[:10]]}
    return out


def model_size_kb(model):
    buf = io.BytesIO()
    torch.save({k: v.half() for k, v in model.state_dict().items()}, buf)
    return buf.tell() / 1024


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search", "final"], required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="seq")
    ap.add_argument("--edge-split", choices=["random", "time"], default="random")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--round", type=int, choices=list(ROUNDS), default=1)
    ap.add_argument("--distill", type=float, default=0.0,
                    help="alpha of the distillation loss (teacher: data/processed_unified/teacher_oof.npy); 0 = off")
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce",
                    help="ce = sqrt-weighted cross-entropy; focal = class-weighted focal loss (no XGBoost needed)")
    ap.add_argument("--gamma", type=float, default=2.0, help="focal-loss focusing parameter")
    args = ap.parse_args()
    data, classes, agg_names, cic_names = load(args.edge_split)
    packet_names = packet_field_names()
    print("classes", len(classes), "| Edge windows train", len(data["train"]["seq"]),
          "| CIC train", len(data["train"]["cic"]), flush=True)

    if args.mode == "search":
        rows = []
        for name in ROUNDS[args.round]:
            with Timer(f"variant {name}") as t:
                model, info = train(data, classes, name, seed=42, log_prefix=f"[{name}] ")
            rows.append({"variant": name, **VARIANTS[name], "best_epoch": info["best_epoch"],
                         "val_score": info["best_val_score"], "minutes": t.seconds / 60,
                         "size_kb_fp16": model_size_kb(model), "history": info["history"]})
            del model
            torch.cuda.empty_cache()
        save_result(f"unified_cnn_gru_search{'' if args.round == 1 else f'_round{args.round}'}", {"train": TRAIN, "variants": rows,
                                               "selection": "validation mean of the two datasets' fine Macro-F1"},
                    __file__)
        return

    suffix = "" if args.edge_split == "random" else "_time"
    use_agg = VARIANTS[args.variant]["use_agg"]
    soft = None
    if args.distill:
        from experiments.unified.distill_cnn_gru import oof_path
        soft = torch.as_tensor(np.load(oof_path(args.edge_split)), device=data["train"]["seq"].device)
        if len(soft) != len(data["train"]["y_edge"]) + len(data["train"]["y_cic"]):
            raise RuntimeError("teacher predictions do not match the training rows")
    y_te, src_te = labels_and_source(data["test"])
    runs, explanation = {}, None
    for seed in args.seeds:
        with Timer(f"final {args.variant} seed {seed}"):
            model, info = train(data, classes, args.variant, seed, log_prefix=f"[s{seed}] ", soft=soft,
                                alpha=args.distill, loss_kind=args.loss, gamma=args.gamma)
            res = evaluate(predict(model, data["test"], use_agg), y_te, src_te, classes)
        runs[seed] = {"best_epoch": info["best_epoch"], "val_score": info["best_val_score"], "test": res}
        out_dir = cfg.EXPERIMENTS_DIR / f"U_cnn_gru_seq{suffix}_s{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_dir / "best_model.pt")
        (out_dir / "config.json").write_text(json.dumps({"variant": args.variant, **VARIANTS[args.variant],
                                                         "train": TRAIN, "classes": classes, "distill_alpha": args.distill,
                                                         "loss": args.loss, "gamma": args.gamma,
                                                         "edge_split": args.edge_split}, indent=2))
        print(f"   test: Edge bin {res['Edge-IIoTset']['binary']['macro_f1']:.4f} fine "
              f"{res['Edge-IIoTset']['fine']['macro_f1']:.4f} | CIC bin {res['CICIoT2023']['binary']['macro_f1']:.4f} "
              f"fine {res['CICIoT2023']['fine']['macro_f1']:.4f} | overall bin acc {res['overall']['binary_accuracy']:.4f}",
              flush=True)
        if seed == args.seeds[0] and args.edge_split == "random":
            with Timer("SHAP explanation"):
                explanation = explain(model, data, classes, use_agg, packet_names, agg_names, cic_names)
            size_kb = model_size_kb(model)
        del model
        torch.cuda.empty_cache()

    def ms(get):
        vals = [get(r["test"]) for r in runs.values()]
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    summary = {}
    for ds in ("Edge-IIoTset", "CICIoT2023"):
        summary[ds] = {k: ms(lambda r, ds=ds, a=a, b=b: r[ds][a][b]) for k, (a, b) in {
            "binary_macro_f1": ("binary", "macro_f1"), "binary_accuracy": ("binary", "accuracy"),
            "detection_rate": ("binary", "detection_rate"), "false_alarm_rate": ("binary", "false_alarm_rate"),
            "fine_macro_f1": ("fine", "macro_f1"), "fine_accuracy": ("fine", "accuracy"),
            "category_macro_f1": ("category", "macro_f1")}.items()}
    summary["overall"] = {k: ms(lambda r, k=k: r["overall"][k]) for k in
                          ("binary_accuracy", "binary_macro_f1", "fine_accuracy", "fine_macro_f1")}
    print(json.dumps(summary, indent=1))
    save_result(f"unified_cnn_gru{suffix}", {
        "setting": {"variant": args.variant, **VARIANTS[args.variant], "train": TRAIN, "window_packets": W,
                    "distill_alpha": args.distill, "loss": args.loss, "gamma": args.gamma,
                    "edge_split": args.edge_split, "classes": classes, "packet_fields": packet_names},
        "runs": {str(k): v for k, v in runs.items()}, "summary": summary,
        "explanation": explanation, "size_kb_fp16": size_kb if explanation else None,
    }, __file__)


if __name__ == "__main__":
    main()
