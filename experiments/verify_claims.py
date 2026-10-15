"""
Task 1, Part A: re-check every claim the project currently makes (A1-A13).

Each check recomputes the value from raw data, processed data or saved models where
that is feasible, otherwise reads the saved experiment record, and compares it with
the claimed value at the precision the claim is stated in (a claim of "0.858" passes
for 0.8575-0.8585). Counts must match exactly. Latencies ("~6.4 ms") are machine
dependent and pass within +-50%. A FAIL is reported with the actual value, never hidden.

Heavy work runs on the GPU; the raw CSV is streamed in 1 MB blocks (low RAM).
Writes results/paper/claims_check.json and results/paper/claims_check.md.

Usage:
    python experiments/verify_claims.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io
import json
import re
import subprocess
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

import src.config as cfg
from experiments.common import (FINAL_ID, PAPER_RESULTS, SEEDS, XGB_ID, balanced_accuracy, check_same_data,
                                gpu_stump_scan, load_final_data, load_record, load_torch_model, macro_f1,
                                predict_proba, provenance, save_result, stream_raw, to_jsonable, to_numpy, verified_split,
                                disable_power_throttling, pin_to, timing_cores,
                                xgb_predict)
from src.preprocessing import load_processed_metadata

CLAIMS = []


def claim(cid, text, expected, actual, passed, method, note=""):
    CLAIMS.append({"id": cid, "claim": text, "expected": expected, "actual": actual,
                   "status": "PASS" if passed else "FAIL", "method": method, "note": note})
    print(f"{cid:4s} {'PASS' if passed else 'FAIL'}  {actual}", flush=True)


def stated(actual, expected: str) -> bool:
    """True when `actual` rounds to `expected` at the precision it is written with ("0.858", "31.9%")."""
    pct = expected.endswith("%")
    text = expected.rstrip("%")
    decimals = len(text.split(".")[1]) if "." in text else 0
    value = float(text) / (100 if pct else 1)
    tol = 0.5 * 10 ** -(decimals + (2 if pct else 0)) + 1e-9
    return abs(actual - value) <= tol


def guarded(cid, text):
    """Wrap a check so that an exception becomes a FAIL with the error message."""
    def wrap(fn):
        def run():
            try:
                fn()
            except Exception as e:  # report, never hide
                claim(cid, text, "-", f"error: {type(e).__name__}: {e}", False, "check crashed")
            torch.cuda.empty_cache()
        return run
    return wrap


# ── A1 ─────────────────────────────────────────────────────────────────────────
@guarded("A1", 'Empty fields are written "0" in Normal rows and "0.0" in attack rows')
def a1():
    cols = ["dns.qry.name.len", "mqtt.topic", "mqtt.protoname", "mqtt.conack.flags"]
    counts = {c: np.zeros((2, 2), dtype=np.int64) for c in cols}  # [label][spelling "0", "0.0"]
    for b in stream_raw(cols + ["Attack_label"], {c: pa.string() for c in cols}):
        lab = b.column("Attack_label").to_numpy()
        for c in cols:
            col = b.column(c)
            for k, token in enumerate(("0", "0.0")):
                hit = pc.fill_null(pc.equal(col, token), False).to_numpy(zero_copy_only=False)
                for y in (0, 1):
                    counts[c][y, k] += int(np.sum(hit & (lab == y)))
    d = counts["dns.qry.name.len"]
    separates = {c: bool(v[0, 1] == 0 and v[1, 0] == 0 and v[0, 0] > 0 and v[1, 1] > 0) for c, v in counts.items()}
    claim("A1", 'Empty fields are written "0" in Normal rows and "0.0" in attack rows',
          'dns.qry.name.len: Normal "0" = 1,613,798; attack "0.0" = 603,331; zero overlap',
          f'dns.qry.name.len: Normal "0" = {d[0, 0]:,}, Normal "0.0" = {d[0, 1]:,}, attack "0" = {d[1, 0]:,}, '
          f'attack "0.0" = {d[1, 1]:,}; spelling separates the classes in: '
          + ", ".join(c for c, s in separates.items() if s),
          d[0, 0] == 1_613_798 and d[1, 1] == 603_331 and d[0, 1] == 0 and d[1, 0] == 0,
          "streamed the raw CSV")


# ── A2 ─────────────────────────────────────────────────────────────────────────
@guarded("A2", "No single feature gives the answer away after the fix")
def a2():
    meta = load_processed_metadata()
    tag = f"{meta['target_col']}_{meta['fingerprint']}"
    saved = pd.read_csv(cfg.AUDIT_DIR / f"shortcut_scan_{tag}.csv")
    tree_txt = (cfg.AUDIT_DIR / f"shortcut_scan_{tag}_tree.txt").read_text(encoding="utf-8")
    saved_tree = float(re.search(r"balanced accuracy \(val sample\): ([0-9.]+)", tree_txt).group(1))
    # Independent recomputation on the GPU with the same samples as audit_shortcuts.py.
    data, _ = load_final_data(("train", "val"))
    rng = np.random.default_rng(cfg.GLOBAL_SEED)
    tr = rng.choice(len(data["y_train"]), size=300_000, replace=False)
    va = rng.choice(len(data["y_val"]), size=100_000, replace=False)
    X_tr = data["X_train"][torch.from_numpy(tr).to(data["X_train"].device)]
    X_va = data["X_val"][torch.from_numpy(va).to(data["X_val"].device)]
    y_tr, y_va = data["y_train"][tr], data["y_val"][va]
    del data
    stumps = gpu_stump_scan(X_tr, y_tr, X_va, y_va)
    best = int(np.argmax(stumps))
    tree = DecisionTreeClassifier(max_depth=3, random_state=cfg.GLOBAL_SEED).fit(to_numpy(X_tr), y_tr)
    tree_acc = balanced_accuracy(y_va, tree.predict(to_numpy(X_va)))
    del X_tr, X_va
    torch.cuda.empty_cache()
    top = saved.iloc[0]
    # The saved tree score is written with 4 decimals, so the recomputation is compared at that precision.
    agree = abs(stumps[best] - top["stump_balanced_accuracy"]) < 5e-5 and abs(tree_acc - saved_tree) < 5e-5
    claim("A2", "No single feature gives the answer away after the fix",
          "Best single-feature balanced accuracy 0.70 (tcp.flags); depth-3 tree 0.73",
          f"saved scan: {top['feature']} {top['stump_balanced_accuracy']:.4f}, tree {saved_tree:.4f}; "
          f"GPU recomputation: {meta['feature_names'][best]} {stumps[best]:.4f}, tree {tree_acc:.4f}",
          stated(top["stump_balanced_accuracy"], "0.70") and top["feature"] == "num__tcp.flags"
          and stated(saved_tree, "0.73") and agree,
          "read results/audit scan + independent recomputation (same samples)")


# ── A3 ─────────────────────────────────────────────────────────────────────────
@guarded("A3", "Per-packet identifier fields and MQTT removed")
def a3():
    ids = ["tcp.seq", "tcp.ack", "tcp.ack_raw", "tcp.checksum", "icmp.checksum", "icmp.seq_le", "udp.stream"]
    op = set(pd.read_csv(cfg.AUDIT_DIR / "operational_feature_policy.csv")["feature"])
    strict = set(pd.read_csv(cfg.AUDIT_DIR / "strict_no_mqtt_feature_policy.csv")["feature"])
    used = [f.split("__", 1)[1] for f in load_processed_metadata()["feature_names"]]
    in_op = [c for c in ids if c in op]
    leaked = [c for c in ids if c in strict or any(u == c or u.startswith(c + "_") for u in used)]
    mqtt = [c for c in strict if c.startswith("mqtt.")] + [u for u in used if u.startswith("mqtt.")]
    claim("A3", "Per-packet identifier fields and MQTT removed",
          "tcp.seq, tcp.ack, tcp.ack_raw, tcp.checksum, icmp.checksum, icmp.seq_le, udp.stream and all mqtt.* absent",
          f"{len(in_op)}/7 identifiers present in the operational policy, {len(leaked)} in the strict policy or the "
          f"processed features; mqtt.* in strict policy/features: {len(mqtt)}",
          len(in_op) == 7 and not leaked and not mqtt, "compared policy files and processed feature names")


# ── A4 ─────────────────────────────────────────────────────────────────────────
@guarded("A4", "Honest final scores (test split)")
def a4():
    data, meta = load_final_data(("test",))
    final = check_same_data(FINAL_ID, meta)
    check_same_data(XGB_ID, meta)
    y = data["y_test"]
    pred = (predict_proba(load_torch_model(FINAL_ID, meta["n_features"]), data["X_test"]) > final["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    f1, acc, fpr = macro_f1(y, pred), accuracy_score(y, pred), fp / (fp + tn)
    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")
    xgb_f1 = macro_f1(y, (xgb_predict(booster, data["X_test"]) > 0.5).astype(int))
    del data
    torch.cuda.empty_cache()
    claim("A4", "Honest final scores (test split)",
          "CNN-GRU Macro-F1 0.858, accuracy 90.0%, false alarms 0.7%; XGBoost Macro-F1 0.868",
          f"CNN-GRU Macro-F1 {f1:.4f}, accuracy {acc:.4f}, false-alarm rate {fpr:.4f}; XGBoost {xgb_f1:.4f}",
          stated(f1, "0.858") and stated(acc, "90.0%") and stated(fpr, "0.7%") and stated(xgb_f1, "0.868"),
          "re-evaluated the saved models on the test split")


# ── A5 ─────────────────────────────────────────────────────────────────────────
@guarded("A5", "Final CNN-GRU is stable over seeds")
def a5():
    f1 = {s: load_record(f"F_strict_no_mqtt_binary_best_s{s}")["macro_f1"] for s in SEEDS}
    claim("A5", "Final CNN-GRU is stable over seeds", "0.8584 / 0.8583 / 0.8582 (seeds 42 / 7 / 2024)",
          " / ".join(f"{f1[s]:.4f}" for s in SEEDS),
          stated(f1[42], "0.8584") and stated(f1[7], "0.8583") and stated(f1[2024], "0.8582"),
          "read the three experiment records")


# ── A6 + A7 ────────────────────────────────────────────────────────────────────
def pattern_ids(X_tr, X_te):
    """Exact feature-vector pattern id of every train and test row (GPU, no hashing)."""
    _, inv = torch.unique(torch.cat([X_tr, X_te]), dim=0, return_inverse=True)
    return inv[:len(X_tr)], inv[len(X_tr):]


@guarded("A6", "Detection ceiling")
def a6_a7():
    data, meta = load_final_data(("train", "test"))
    p_tr, p_te = pattern_ids(data["X_train"], data["X_test"])
    y_tr = torch.from_numpy(data["y_train"]).to(p_tr.device).float()
    y_te = data["y_test"]
    del data
    torch.cuda.empty_cache()
    n_pat = int(torch.max(torch.cat([p_tr, p_te]))) + 1
    cnt = torch.zeros(n_pat, device=p_tr.device).index_add_(0, p_tr, torch.ones_like(y_tr))
    att = torch.zeros(n_pat, device=p_tr.device).index_add_(0, p_tr, y_tr)
    distinct_train = int((cnt > 0).sum())
    seen = (cnt[p_te] > 0).cpu().numpy()
    share = (att[p_te] / cnt[p_te].clamp(min=1)).cpu().numpy()
    attack = y_te == 1
    hidden = seen & attack & (share < 0.5)
    hidden_pct = hidden.sum() / attack.sum()
    detect = float((share[seen & attack] >= 0.5).mean())
    claim("A6", "Detection ceiling", "11,122 distinct patterns; 31.9% of attacks match mostly-Normal patterns; "
          "ceiling 67.5% detected",
          f"{distinct_train:,} distinct training patterns; {hidden_pct:.2%} of test attacks hidden; "
          f"lookup detection on seen attacks {detect:.2%}; {seen.mean():.2%} of test rows seen in training",
          distinct_train == 11_122 and stated(hidden_pct, "31.9%") and stated(detect, "67.5%"),
          "recomputed on the GPU (exact row patterns, independent of audit_ceiling.py)")

    # A7: which attack types the hidden attacks come from (raw rows via the verified split).
    _, _, idx_test, _, type_code, type_names = verified_split(meta)
    t_test = np.array(type_names)[type_code[idx_test]]
    by_type = pd.DataFrame({"type": t_test[attack], "hidden": hidden[attack]}).groupby("type")["hidden"]
    rate, n_hidden = by_type.mean(), by_type.sum()
    named = ["SQL_injection", "Password", "XSS", "Uploading", "DDoS_HTTP"]
    app_layer = named + ["Backdoor", "Ransomware", "Vulnerability_scanner"]  # attacks above the transport layer
    from_app = n_hidden[app_layer].sum() / n_hidden.sum()
    from_named = n_hidden[named].sum() / n_hidden.sum()
    flood_types = ["DDoS_UDP", "DDoS_TCP", "DDoS_ICMP"]
    floods, flood_rows = n_hidden[flood_types].sum(), by_type.size()[flood_types].sum()
    # Most common hidden pattern and how often it appears in Normal test traffic.
    p_te_np = p_te.cpu().numpy()
    top_pat = pd.Series(p_te_np[hidden]).value_counts().index[0]
    in_normal = int(np.sum((p_te_np == top_pat) & ~attack))
    X_te, _ = load_final_data(("test",))
    row = to_numpy(X_te["X_test"][int(np.flatnonzero(p_te_np == top_pat)[0])])
    del X_te
    names = meta["feature_names"]
    active = [names[j].split("__", 1)[1] for j in range(len(names)) if names[j].startswith("cat__") and row[j] == 1]
    save_result("label_noise", {
        "definition": "test attack rows whose exact feature pattern is mostly Normal in training "
                      "(strict_no_mqtt binary data; final split)",
        "hidden_attacks": int(hidden.sum()), "test_attacks": int(attack.sum()),
        "by_type": {t: {"test_attack_rows": int(by_type.size()[t]), "hidden": int(n_hidden[t]),
                        "hidden_share_of_type": float(rate[t]),
                        "share_of_all_hidden": float(n_hidden[t] / n_hidden.sum())} for t in rate.index},
        "top_hidden_pattern": {"hidden_attacks": int((p_te_np[hidden] == top_pat).sum()),
                               "normal_test_rows_with_it": in_normal, "one_hot_fields": active},
    }, __file__, data_fingerprint=meta["fingerprint"])
    expected_rates = {"SQL_injection": "83%", "Password": "82%", "XSS": "79%", "Uploading": "71%", "DDoS_HTTP": "67%"}
    claim("A7", "The hidden attacks are label noise from application-layer attack captures",
          "94% from the 8 application-layer attack types; hidden share of SQL injection / Password / XSS / Uploading "
          "/ DDoS_HTTP rows 83/82/79/71/67%; DDoS UDP/TCP/ICMP: 1 hidden row at most; top hidden pattern appears "
          "~99k times in Normal test traffic",
          f"{from_app:.1%} of hidden attacks from the 8 application-layer types ({from_named:.1%} from the five named); "
          "hidden share per type: " + ", ".join(f"{t} {rate[t]:.1%}" for t in named)
          + f"; DDoS UDP/TCP/ICMP hidden: {int(floods)} of {int(flood_rows):,}; top hidden pattern "
          f"({int((p_te_np[hidden] == top_pat).sum()):,} hidden attacks) appears {in_normal:,} times in Normal test "
          f"rows; its one-hot fields: {', '.join(active)}",
          stated(from_app, "94%") and all(stated(rate[t], v) for t, v in expected_rates.items())
          and floods <= 1 and abs(in_normal - 99_000) <= 1_500,
          "recomputed (GPU patterns + raw attack types via the verified split)",
          "Corrected 2026-10-14 after this check first failed: the claim said Uploading 70%, DDoS_HTTP 68%, 0 hidden "
          "flood rows, and '94% from web/application attacks' without naming the types (the 94% holds for the 8 "
          "application-layer types; the five named alone give 81%).")


# ── A8 ─────────────────────────────────────────────────────────────────────────
@guarded("A8", "All networks reach the same score (ablation)")
def a8():
    groups = {"MLP": "A_mlp_s{}", "1D-CNN": "A_cnn1d_s{}", "GRU": "A_gru_s{}", "CNN-GRU": "F_strict_no_mqtt_binary_best_s{}"}
    means = {k: float(np.mean([load_record(v.format(s))["macro_f1"] for s in SEEDS])) for k, v in groups.items()}
    mlp_kb = (cfg.EXPERIMENTS_DIR / "A_mlp_s42" / "best_model.pt").stat().st_size / 1024
    claim("A8", "All networks reach the same score (ablation)", "All 0.858 (mean of 3 seeds); MLP 24 KB",
          ", ".join(f"{k} {v:.4f}" for k, v in means.items()) + f"; MLP checkpoint {mlp_kb:.1f} KB",
          all(stated(v, "0.858") for v in means.values()) and stated(mlp_kb, "24"),
          "read 12 experiment records and the MLP checkpoint")


# ── A9 ─────────────────────────────────────────────────────────────────────────
@guarded("A9", "SHAP fidelity (retraining)")
def a9():
    fid = json.load(open(cfg.RESULTS_DIR / "shap_fidelity.json", encoding="utf-8"))
    top, rnd = fid["FID_drop_top5_shap"]["macro_f1"], fid["FID_drop_random5"]["macro_f1"]
    extra = ""
    b5 = PAPER_RESULTS / "fidelity_methods.json"
    if b5.exists():
        b = json.load(open(b5, encoding="utf-8"))
        extra = (f"; independent rerun (B5): SHAP top-5 removed {b['explainers']['shap']['macro_f1']:.4f}, "
                 f"20 random sets {b['random']['macro_f1_mean']:.4f} +- {b['random']['drop_sd']:.4f}")
    claim("A9", "SHAP fidelity (retraining)", "Top-5 SHAP removed: 0.858 -> 0.605; 5 random removed: 0.858",
          f"baseline {fid['baseline_macro_f1']:.4f}; top-5 removed {top:.4f}; 5 random removed {rnd:.4f}" + extra,
          stated(fid["baseline_macro_f1"], "0.858") and stated(top, "0.605") and stated(rnd, "0.858"),
          "read results/shap_fidelity.json (+ B5 rerun if present)")


# ── A10 ────────────────────────────────────────────────────────────────────────
@guarded("A10", "Edge benchmark (CPU)")
def a10():
    data, meta = load_final_data(("test",))
    X = to_numpy(data["X_test"])  # 68 MB: quantised models only run on the CPU
    y = data["y_test"]
    del data
    torch.cuda.empty_cache()
    final = load_record(FINAL_ID)
    thr = final["threshold"]
    cpu = torch.device("cpu")
    fp32 = load_torch_model(FINAL_ID, X.shape[1], cpu)

    def kb(state):
        buf = io.BytesIO()
        torch.save(state, buf)
        return buf.tell() / 1024

    fp16_state = {k: v.half() for k, v in fp32.state_dict().items()}
    fp16 = load_torch_model(FINAL_ID, X.shape[1], cpu)
    fp16.load_state_dict({k: v.float() for k, v in fp16_state.items()})
    int8 = torch.ao.quantization.quantize_dynamic(fp32, {nn.GRU, nn.Linear}, dtype=torch.qint8).eval()
    torch.set_num_threads(4)
    f1 = {name: macro_f1(y, (predict_proba(m, X, cpu) > thr).astype(int))
          for name, m in (("fp32", fp32), ("fp16", fp16), ("int8", int8))}
    torch.set_num_threads(1)

    def p50(fn, n=500):
        for i in range(30):
            fn(X[i:i + 1])
        ts = []
        for i in range(n):
            t0 = time.perf_counter()
            fn(X[i:i + 1])
            ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts))

    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")
    booster.set_param({"device": "cpu", "nthread": 1})
    # Pinned per core type (hybrid CPU), as B10 measures it; unpinned timings varied up to 5x between runs.
    disable_power_throttling()
    lat = {}
    for core, core_index in timing_cores().items():
        pin_to(core_index)
        with torch.no_grad():
            lat[(core, "cnn")] = p50(lambda x: fp32(torch.from_numpy(x)))
        lat[(core, "xgb")] = p50(lambda x: booster.inplace_predict(x))
    pin_to(None)
    torch.set_num_threads(4)
    sizes = {"fp32": kb(fp32.state_dict()), "fp16": kb(fp16_state)}
    within = lambda v, target: target is not None and 0.5 * target <= v <= 1.5 * target
    pareto = pd.read_csv(PAPER_RESULTS / "pareto.csv").set_index("model")
    ref = {("P-core", "cnn"): pareto.loc["CNN-GRU FP32", "latency_ms_p50"],
           ("P-core", "xgb"): pareto.loc["XGBoost", "latency_ms_p50"],
           ("E-core", "cnn"): pareto.loc["CNN-GRU FP32"].get("latency_ms_p50_ecore"),
           ("E-core", "xgb"): pareto.loc["XGBoost"].get("latency_ms_p50_ecore")}
    claim("A10", "Edge benchmark (CPU)",
          "FP32 315 KB; FP16 159 KB, same F1; INT8 GRU+Linear F1 0.782; single-packet latency on one pinned core "
          "as published in results/paper/pareto.csv (B10): " + "; ".join(
              f"{m} {c} {ref[(c, m)]:.2f} ms" for c, m in ref if ref[(c, m)] == ref[(c, m)]),
          f"FP32 {sizes['fp32']:.0f} KB, F1 {f1['fp32']:.4f}; FP16 {sizes['fp16']:.0f} KB, F1 {f1['fp16']:.4f}; "
          f"INT8 F1 {f1['int8']:.4f}; re-measured latency (median, 1 thread): "
          + "; ".join(f"{m} {c} {v:.2f} ms" for (c, m), v in lat.items()),
          stated(sizes["fp32"], "315") and stated(sizes["fp16"], "159") and abs(f1["fp16"] - f1["fp32"]) < 1e-4
          and stated(f1["int8"], "0.782") and all(within(v, ref.get(k)) for k, v in lat.items()),
          "re-measured on this machine's CPU (sizes, F1 on the test split, pinned single-packet latency)",
          "Corrected 2026-10-14 after this check failed: the claim '~6.4 ms (CNN-GRU), ~0.8 ms (XGBoost)' came from "
          "unpinned, below-normal-priority timing on a hybrid CPU, which varied up to 5x between runs; latency is "
          "now measured pinned to a performance core and to an efficiency core.")


# ── A11 ────────────────────────────────────────────────────────────────────────
@guarded("A11", "Loss study (Edge-IIoTset, 15 attack types)")
def a11():
    def ms(loss):
        v = [load_record(f"L_strict_{loss}_s{s}")["macro_f1"] for s in SEEDS]
        return float(np.mean(v)), float(np.std(v, ddof=1))
    sq, fo, ce = ms("sqrt_weighted"), ms("focal"), ms("ce")
    claim("A11", "Loss study (Edge-IIoTset, 15 attack types)",
          "sqrt weights 0.337 +- 0.033 > focal 0.253 > cross-entropy 0.238",
          f"sqrt {sq[0]:.5f} +- {sq[1]:.5f}, focal {fo[0]:.5f} +- {fo[1]:.5f}, CE {ce[0]:.5f} +- {ce[1]:.5f}",
          stated(sq[0], "0.337") and stated(sq[1], "0.033") and stated(fo[0], "0.253") and stated(ce[0], "0.238")
          and sq[0] > fo[0] > ce[0], "read 9 experiment records (sample SD)",
          "Corrected 2026-10-14 after this check first failed: focal was stated as 0.254; the mean is 0.25347.")


# ── A12 ────────────────────────────────────────────────────────────────────────
@guarded("A12", "CICIoT2023 results and artefacts")
def a12():
    f1 = {k: load_record(k)["macro_f1"] for k in ("CS01_xgb_binary_strict", "CS02_cnn_gru_binary_strict",
                                                 "CS03_xgb_category_strict", "CS05_cnn_gru_category_sqrt_strict")}
    log = (cfg.BASE_DIR / "pipeline.log").read_text(encoding="utf-8", errors="ignore")
    removed = [int(m.replace(",", "")) for m in re.findall(r"Removed ([\d,]+) duplicate rows", log)]
    strict_meta = json.load(open(cfg.DATA_DIR / "processed_ciciot_strict" / "category" / "metadata.json"))
    # packet_count per category in the original Parquet (kagglehub cache), streamed by row group.
    from src.ciciot import ciciot_parquet_path
    pf = pq.ParquetFile(ciciot_parquet_path())
    counts = {}  # category -> {packet_count value: rows}
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["packet_count", "category"])
        df = pd.DataFrame({"c": t.column("category").to_numpy(zero_copy_only=False),
                           "p": np.round(t.column("packet_count").to_numpy(zero_copy_only=False), 3)})
        for (cat, v), n in df.groupby(["c", "p"]).size().items():
            counts.setdefault(cat, {})[v] = counts.setdefault(cat, {}).get(v, 0) + int(n)
    share = {c: (max(d, key=d.get), max(d.values()) / sum(d.values())) for c, d in counts.items()}
    save_result("ciciot_packet_count", {
        "source": "original CICIoT2023 Parquet (kagglehub dhoogla/ciciotdataset2023), all rows",
        "by_category": {c: {"rows": sum(d.values()), "most_common_value": v, "share": s, "distinct_values": len(d)}
                        for (c, d), (v, s) in zip(sorted(counts.items()), (share[c] for c in sorted(counts)))},
    }, __file__)
    low = all(share[c][0] == 10 and share[c][1] >= 0.99 for c in ("Benign", "Recon"))
    high = all(share[c][0] == 100 and share[c][1] >= 0.99 for c in ("DDoS", "DoS", "Mirai"))
    claim("A12", "CICIoT2023 results and artefacts",
          "Binary XGBoost 0.917, CNN-GRU 0.890; 8 categories 0.752 / 0.675; 87,418 duplicates removed (strict build); "
          "packet_count = 10 in >= 99% of Benign/Recon windows and 100 in >= 99% of DDoS/DoS/Mirai windows",
          f"binary XGB {f1['CS01_xgb_binary_strict']:.4f}, CNN-GRU {f1['CS02_cnn_gru_binary_strict']:.4f}; "
          f"categories XGB {f1['CS03_xgb_category_strict']:.4f}, CNN-GRU {f1['CS05_cnn_gru_category_sqrt_strict']:.4f}; "
          f"duplicates removed per build (pipeline.log): {', '.join(f'{r:,}' for r in removed)}; "
          "most common packet_count per category: "
          + "; ".join(f"{c} {v:g} ({s:.1%})" for c, (v, s) in sorted(share.items())),
          stated(f1["CS01_xgb_binary_strict"], "0.917") and stated(f1["CS02_cnn_gru_binary_strict"], "0.890")
          and stated(f1["CS03_xgb_category_strict"], "0.752") and stated(f1["CS05_cnn_gru_category_sqrt_strict"], "0.675")
          and bool(removed) and removed[-1] == 87_418 and low and high,
          "read 4 records + pipeline.log; packet_count streamed from the original Parquet",
          f"Corrected 2026-10-14 after this check first failed: the claim said packet_count is 10/100 for 'every' row "
          f"(a few short windows differ) and 87,417 duplicates, which is the flow-feature build; the strict build "
          f"behind CS01-CS05 (created {strict_meta['created_at'][:16]}) removed {removed[-1]:,}." if removed else "")


# ── A13 ────────────────────────────────────────────────────────────────────────
@guarded("A13", "Unit tests pass")
def a13():
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
                          cwd=cfg.BASE_DIR, capture_output=True, text=True, timeout=900)
    last = [l for l in proc.stdout.strip().splitlines() if l.strip()][-1]
    claim("A13", "Unit tests pass", "all pass", last, proc.returncode == 0, "python -m pytest tests")


def main():
    for check in (a1, a2, a3, a4, a5, a6_a7, a8, a9, a10, a11, a12, a13):
        check()
    for i in range(1, 14):
        if not any(c["id"] == f"A{i}" for c in CLAIMS):
            claim(f"A{i}", "-", "-", "not evaluated (an earlier step of its check failed)", False, "-")
    order = {f"A{i}": i for i in range(1, 14)}
    CLAIMS.sort(key=lambda c: order[c["id"]])
    out = {"provenance": provenance(__file__), "rule": "values must round to the claim at its stated precision; "
           "counts exact; latencies within +-50%", "claims": CLAIMS,
           "summary": {s: sum(c["status"] == s for c in CLAIMS) for s in ("PASS", "FAIL")}}
    (PAPER_RESULTS / "claims_check.json").write_text(json.dumps(to_jsonable(out), indent=2), encoding="utf-8")
    md = ["# Claims check (Task 1, Part A)", "",
          f"Generated by `experiments/verify_claims.py` ({out['provenance']['finished_at']}, commit "
          f"{out['provenance']['git_commit']}). Rule: {out['rule']}.", "",
          f"**{out['summary']['PASS']} PASS, {out['summary']['FAIL']} FAIL.**", "",
          "| ID | Claim | Expected | Actual | Status | How checked |", "|---|---|---|---|---|---|"]
    for c in CLAIMS:
        cell = lambda s: str(s).replace("|", "/")
        md.append(f"| {c['id']} | {cell(c['claim'])} | {cell(c['expected'])} | {cell(c['actual'])} | "
                  f"**{c['status']}** | {cell(c['method'])}{('; ' + cell(c['note'])) if c['note'] else ''} |")
    (PAPER_RESULTS / "claims_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n{out['summary']}  ->  results/paper/claims_check.md")


if __name__ == "__main__":
    main()
