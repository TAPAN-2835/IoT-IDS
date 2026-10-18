"""
Deployment cost of the final unified CNN-GRU (seed 42): size and CPU latency per window.

  size     state dict in FP32 and with weights stored in FP16
  F1       test scores of the FP16-stored weights (run in FP32) vs the original
  latency  one window (10 packets for Edge-IIoTset, one flow record for CICIoT2023), one CPU
           thread pinned to a performance core and to an efficiency core (median of 500)

Writes results/paper/unified_cnn_gru_deploy.json.

Usage:
    python experiments/unified/cnn_gru_deploy.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import io
import json
import time

import numpy as np
import torch

import src.config as cfg
from experiments.common import disable_power_throttling, pin_to, save_result, timing_cores
from experiments.unified.train_cnn_gru_unified import VARIANTS, evaluate, labels_and_source, load, predict
from src.models import UnifiedCNNGRU


def build(conf, data, device):
    v = VARIANTS[conf["variant"]]
    tr = data["train"]
    return UnifiedCNNGRU(d_packet=tr["seq"].shape[2], d_cic=tr["cic"].shape[1], num_classes=len(conf["classes"]),
                         d_agg=tr["agg"].shape[1] if v["use_agg"] else 0, conv_filters=v["conv_filters"],
                         gru_units=v["gru_units"], dense_units=v["dense_units"],
                         dropout=conf["train"]["dropout"]).to(device)


def kb(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.tell() / 1024


def p50(fn, n=500):
    for _ in range(30):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def main():
    ckpt = cfg.EXPERIMENTS_DIR / "U_cnn_gru_seq_s42"
    conf = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    use_agg = VARIANTS[conf["variant"]]["use_agg"]
    data, classes, _, _ = load("random")
    gpu = torch.device("cuda")
    state = torch.load(ckpt / "best_model.pt", map_location="cpu")
    half = {k: v.half() for k, v in state.items()}
    y, src = labels_and_source(data["test"])
    scores = {}
    for name, sd in (("FP32", state), ("FP16 weights", {k: v.float() for k, v in half.items()})):
        m = build(conf, data, gpu)
        m.load_state_dict(sd)
        r = evaluate(predict(m, data["test"], use_agg), y, src, classes)
        scores[name] = {ds: {"binary_macro_f1": r[ds]["binary"]["macro_f1"], "fine_macro_f1": r[ds]["fine"]["macro_f1"]}
                        for ds in ("Edge-IIoTset", "CICIoT2023")}

    cpu = torch.device("cpu")
    m = build(conf, data, cpu)
    m.load_state_dict(state)
    m.eval()
    seq = data["test"]["seq"][:1].cpu()
    agg = data["test"]["agg"][:1].cpu() if use_agg else None
    cic = data["test"]["cic"][:1].cpu()
    torch.set_num_threads(1)
    disable_power_throttling()
    lat = {}
    with torch.no_grad():
        for core, idx in timing_cores().items():
            pin_to(idx)
            lat[core] = {"Edge-IIoTset window (10 packets)": p50(lambda: m(seq, agg, None)),
                         "CICIoT2023 flow record": p50(lambda: m(None, None, cic))}
    pin_to(None)
    print(json.dumps({"size_kb": {"FP32": kb(state), "FP16": kb(half)}, "latency_ms": lat, "scores": scores}, indent=1))
    save_result("unified_cnn_gru_deploy", {
        "model": str(ckpt.relative_to(cfg.BASE_DIR)), "variant": conf["variant"],
        "parameters": int(sum(p.numel() for p in m.parameters())),
        "size_kb": {"FP32": kb(state), "FP16": kb(half)}, "test_scores": scores, "latency_ms_one_thread": lat,
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
    }, __file__)


if __name__ == "__main__":
    main()
