"""
Edge-IIoTset as windows of consecutive packets (input for the unified model).

One packet cannot tell the background traffic of an attack capture from normal traffic
(31.9% of test attack packets are identical to mostly-normal ones). A window of W
consecutive packets of one capture adds what a single packet lacks: packet rate,
inter-arrival times, the mix of protocols and TCP flags, request types. This is how
flow-level datasets such as CICIoT2023 are built.

Per packet (strict, behavioural fields only; no addresses, ports, identifiers, MQTT,
or absolute time, which would identify the capture): TCP flag bits, connection
flags, protocol presence (TCP, UDP, ICMP, ARP, HTTP, DNS, Modbus), payload and
content lengths, DNS and HTTP fields, malformed HTTP request lines.
Per window (W packets, non-overlapping, inside one capture): means of the binary
fields, mean/std/max of the lengths, packet rate and inter-arrival statistics
(relative time only).

Recovered (not excluded): the DDoS_UDP and MITM captures. Only their frame.time field is
corrupt (it holds an IP address / a bare number, not a timestamp); every other column is
present and aligned and the behavioural packet fields are intact (verified 2026-10-30).
Their windows are built in capture row order and the 5 timing features are imputed by
sampling real windows, with no capture-identifying flag, so the model must tell them apart
from their behaviour, not from a timing sentinel.

Splits stored with every window:
  split_random  stratified random 70/15/15 by attack type (seed 42), after removing
                exact duplicate windows (the protocol used for every other result)
  split_time    inside each capture the first 70% of windows train, the next 15%
                validation, the last 15% test (robustness check against neighbouring
                windows in train and test)

Writes data/processed_unified/edge_windows_w<W>.parquet + .json (feature list, counts,
audit probes). Data stays on the GPU; the CSV is streamed in 1 MB blocks.

Usage:
    python experiments/unified/build_edge_windows.py --window 10
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")  # before pyarrow: release freed buffers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import torch
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import src.config as cfg
from experiments.b9_event_level import unwrap_midnight
from experiments.common import (Timer, balanced_accuracy, device, gpu_stump_scan, save_result, stream_raw,
                                to_jsonable, to_numpy)
from src.data_loader import canonical_token

OUT_DIR = cfg.DATA_DIR / "processed_unified"
# DDoS_UDP and MITM have a corrupt frame.time (an IP address / a bare number instead of a timestamp),
# but every other column is present and aligned (verified 2026-10-30). They are RECOVERED, not excluded:
# windows are built in capture row order and the 5 timing features are imputed by sampling real windows
# (no capture-identifying flag), so the model separates them from their behavioural features.
RECOVERED = {"DDoS_UDP": "frame.time corrupt (IP in the timestamp field); timing imputed by sampling",
             "MITM": "frame.time corrupt (bare number in the timestamp field); timing imputed by sampling"}
EXCLUDED = {}  # nothing is excluded now (kept so importers that reference it keep working)
NUMERIC = ["tcp.flags", "tcp.len", "tcp.connection.fin", "tcp.connection.rst", "tcp.connection.syn",
           "tcp.connection.synack", "tcp.flags.ack", "http.content_length", "http.response", "dns.qry.name",
           "dns.qry.qu", "dns.qry.type", "dns.retransmission", "dns.retransmit_request", "arp.opcode",
           "icmp.unused", "mbtcp.len",
           # presence only (their values are identifiers or time, never used directly):
           "udp.port", "udp.stream", "icmp.checksum", "icmp.seq_le"]
TEXT = ["frame.time", "Attack_type", "http.request.method", "http.request.version", "http.referer"]
FLAG_BITS = {"fin": 1, "syn": 2, "rst": 4, "psh": 8, "ack": 16, "urg": 32}
HTTP_METHODS = ["GET", "POST", "PUT", "HEAD", "OPTIONS", "DELETE", "TRACE", "PROPFIND"]
STANDARD_VERSIONS = {"HTTP/1.1", "HTTP/1.0"}

# per-packet feature columns (computed in packet_features) and how each is pooled over a window
BINARY = ([f"flag_{f}" for f in FLAG_BITS] + ["conn_fin", "conn_rst", "conn_syn", "conn_synack", "flags_ack",
          "is_tcp", "is_udp", "is_icmp", "is_arp", "is_http", "is_dns", "is_modbus", "http_response",
          "dns_query", "dns_qu", "dns_retransmission", "dns_retransmit_request", "arp_reply",
          "icmp_unused", "http_version_malformed", "http_referer"]
          + [f"http_{m.lower()}" for m in HTTP_METHODS] + ["http_other_method"])
LENGTHS = ["tcp_len", "http_content_length", "mbtcp_len", "dns_qry_type"]


def http_flags(col: pa.ChunkedArray, kind: str) -> np.ndarray:
    """Per-packet flags from a text column, decided once per distinct value (missing = empty field)."""
    enc = pc.dictionary_encode(col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col)
    values = [str(canonical_token(v)) for v in enc.dictionary.to_pylist()]
    empty = lambda v: v in ("0.0", "", "0")
    if kind == "method":
        row = lambda v: [(not empty(v)) and v == m for m in HTTP_METHODS] + [(not empty(v)) and v not in HTTP_METHODS]
        width = len(HTTP_METHODS) + 1
    elif kind == "version":
        row, width = (lambda v: [(not empty(v)) and v not in STANDARD_VERSIONS]), 1
    else:  # referer present
        row, width = (lambda v: [not empty(v)]), 1
    table = np.zeros((len(values) + 1, width), dtype=np.float32)  # last row: missing value
    for i, v in enumerate(values):
        table[i] = row(v)
    idx = enc.indices.to_numpy(zero_copy_only=False)
    idx = np.where(np.isnan(idx), len(values), idx).astype(np.int64) if idx.dtype.kind == "f" else idx.astype(np.int64)
    return table[idx]


def packet_features(b) -> np.ndarray:
    v = {c: np.nan_to_num(b.column(c).to_numpy(zero_copy_only=False).astype(np.float64)) for c in NUMERIC}
    flags = v["tcp.flags"].astype(np.int64)
    cols = [((flags & bit) > 0) for bit in FLAG_BITS.values()]
    cols += [v["tcp.connection.fin"] > 0, v["tcp.connection.rst"] > 0, v["tcp.connection.syn"] > 0,
             v["tcp.connection.synack"] > 0, v["tcp.flags.ack"] > 0]
    method = http_flags(b.column("http.request.method"), "method")
    is_http = (method.sum(axis=1) > 0) | (v["http.response"] > 0)
    cols += [(flags > 0) | (v["tcp.len"] > 0), (v["udp.port"] > 0) | (v["udp.stream"] > 0),
             (v["icmp.checksum"] > 0) | (v["icmp.seq_le"] > 0) | (v["icmp.unused"] > 0), v["arp.opcode"] > 0,
             is_http, (v["dns.qry.name"] > 0) | (v["dns.qry.type"] > 0) | (v["dns.qry.qu"] > 0),
             v["mbtcp.len"] > 0, v["http.response"] > 0, v["dns.qry.name"] > 0, v["dns.qry.qu"] > 0,
             v["dns.retransmission"] > 0, v["dns.retransmit_request"] > 0, v["arp.opcode"] == 2,
             v["icmp.unused"] > 0]
    binary = np.column_stack(cols).astype(np.float32)
    version = http_flags(b.column("http.request.version"), "version")
    referer = http_flags(b.column("http.referer"), "referer")
    lengths = np.column_stack([v["tcp.len"], v["http.content_length"], v["mbtcp.len"], v["dns.qry.type"]])
    return np.hstack([binary, version, referer, method, lengths.astype(np.float32)])


def frame_seconds(col) -> np.ndarray:
    m = pc.extract_regex(pc.utf8_trim_whitespace(col), r"^\d{4} (?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2}(?:\.\d+)?)$")
    parts = [pc.cast(pc.struct_field(m, f), pa.float64()).to_numpy(zero_copy_only=False) for f in ("h", "m", "s")]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def capture_seconds(t_block: np.ndarray):
    """(seconds, has_time) for one capture's packets. has_time is False when frame.time is unusable for
    the whole capture (DDoS_UDP holds an IP, MITM a bare number); zeros are returned and the caller
    imputes timing. A capture with only *some* timestamps missing is a real error and raises."""
    tb = pd.Series(t_block).ffill().bfill().to_numpy()
    if np.isnan(tb).all():
        return np.zeros(len(t_block), dtype=np.float64), False
    if np.isnan(tb).any():
        raise RuntimeError("capture with partial timestamps")
    return unwrap_midnight(tb), True


def window_features(P: torch.Tensor, t: np.ndarray, W: int, has_time: bool = True):
    """P: (n, f) per-packet features of one capture (GPU); t: (n,) seconds. Returns (n // W, F) windows.
    When has_time is False (DDoS_UDP, MITM: no usable frame.time) the 5 timing features are left NaN and
    imputed later from real windows, so no capture-identifying constant is introduced."""
    nw = len(t) // W
    if nw == 0:
        return None
    x = P[:nw * W].reshape(nw, W, -1)
    nb = len(BINARY)
    lens = x[:, :, nb:]
    base = torch.cat([x[:, :, :nb].mean(dim=1), torch.log1p(lens.mean(dim=1)), torch.log1p(lens.std(dim=1)),
                      torch.log1p(lens.max(dim=1).values)], dim=1)
    if has_time:
        tt = torch.as_tensor(t[:nw * W].reshape(nw, W), device=P.device, dtype=torch.float64)
        iat = torch.diff(tt, dim=1).abs()
        duration = (tt.max(dim=1).values - tt.min(dim=1).values).clamp(min=1e-6)
        timing = torch.stack([torch.log1p((W - 1) / duration), torch.log1p(iat.mean(dim=1) * 1e3),
                              torch.log1p(iat.std(dim=1) * 1e3), torch.log1p(iat.max(dim=1).values * 1e3),
                              torch.log1p(iat.min(dim=1).values * 1e3)], dim=1).float()
    else:
        timing = torch.full((nw, 5), float("nan"), device=P.device)
    return torch.cat([base, timing], dim=1)


def feature_names():
    return (BINARY + [f"{c}_mean" for c in LENGTHS] + [f"{c}_std" for c in LENGTHS] + [f"{c}_max" for c in LENGTHS]
            + ["rate", "iat_mean", "iat_std", "iat_max", "iat_min"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=10)
    W = ap.parse_args().window
    dev = device()
    types = {c: pa.float32() for c in NUMERIC}
    types.update({c: pa.string() for c in TEXT})
    parts, times, codes, lookup = [], [], [], {}
    with Timer("Stream Edge-IIoTset packets to the GPU"):
        for b in stream_raw(NUMERIC + TEXT, types):
            parts.append(torch.from_numpy(packet_features(b)).to(dev))
            times.append(frame_seconds(b.column("frame.time")))
            enc = pc.dictionary_encode(b.column("Attack_type"))
            local = np.array([lookup.setdefault(v, len(lookup)) for v in enc.dictionary.to_pylist()], np.int8)
            codes.append(local[enc.indices.to_numpy()])
    P, t, code = torch.cat(parts), np.concatenate(times), np.concatenate(codes)
    del parts, times, codes
    names = list(lookup)

    change = np.flatnonzero(code[1:] != code[:-1]) + 1
    bounds = list(zip(np.concatenate([[0], change]), np.concatenate([change, [len(code)]])))
    windows, labels, block_pos, block_names, starts, had_time = [], [], [], [], [], []
    for s, e in bounds:
        typ = names[code[s]]
        if typ in EXCLUDED:
            continue
        tsec, has_time = capture_seconds(t[s:e])
        wf = window_features(P[s:e], tsec, W, has_time)
        if wf is None:
            continue
        windows.append(wf)
        labels += [typ] * len(wf)
        block_pos.append(np.arange(len(wf)) / len(wf))  # relative position inside the capture
        starts.append(s + W * np.arange(len(wf)))  # raw row of each window's first packet
        block_names += [typ] * len(wf)
        had_time.append(np.full(len(wf), has_time, dtype=bool))
    X = torch.cat(windows)
    del P, windows
    y = np.array(labels)
    pos = np.concatenate(block_pos)
    start_row = np.concatenate(starts)
    had_time = np.concatenate(had_time)
    # impute the 5 timing features of the no-timestamp windows (DDoS_UDP, MITM) by copying whole timing
    # vectors from randomly chosen real windows, so recovered windows are indistinguishable from real ones
    # on timing and the model cannot use a timing sentinel as a capture label.
    if (~had_time).any():
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        real = np.flatnonzero(had_time)
        notime = np.flatnonzero(~had_time)
        pick = torch.as_tensor(real[rng.choice(len(real), size=len(notime))], device=X.device)
        X[torch.as_tensor(notime, device=X.device), -5:] = X[pick, -5:]
    counts = {"packets": int(len(code)), "windows": int(len(y)),
              "recovered_windows": int((~had_time).sum()),
              "windows_by_type": pd.Series(y).value_counts().to_dict()}

    # exact duplicate windows (features + type) are removed before splitting
    type_idx = torch.as_tensor(pd.factorize(y)[0], device=X.device, dtype=torch.float32)
    _, inv = torch.unique(torch.cat([X, type_idx[:, None]], dim=1), dim=0, return_inverse=True)
    _, keep = np.unique(inv.cpu().numpy(), return_index=True)  # first occurrence of each distinct window
    keep = np.sort(keep)
    counts["duplicate_windows_removed"] = int(len(y) - len(keep))
    X, y, pos, start_row = X[torch.as_tensor(keep, device=X.device)], y[keep], pos[keep], start_row[keep]

    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=cfg.RANDOM_SEED, stratify=y)
    va, te = train_test_split(tmp, test_size=0.50, random_state=cfg.RANDOM_SEED, stratify=y[tmp])
    split_random = np.empty(len(y), dtype=object)
    split_random[tr], split_random[va], split_random[te] = "train", "val", "test"
    split_time = np.where(pos < 0.70, "train", np.where(pos < 0.85, "val", "test"))

    # audit probes on the random split: best single feature, depth-3 tree, seen-in-train share
    names_f = feature_names()
    yb = (y != "Normal").astype(int)
    stumps = gpu_stump_scan(X[torch.as_tensor(tr, device=X.device)], yb[tr], X[torch.as_tensor(te, device=X.device)], yb[te])
    order = np.argsort(-stumps)
    tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(to_numpy(X[torch.as_tensor(tr, device=X.device)]), yb[tr])
    tree_bal = balanced_accuracy(yb[te], tree.predict(to_numpy(X[torch.as_tensor(te, device=X.device)])))
    _, inv2 = torch.unique(X, dim=0, return_inverse=True)
    inv2 = inv2.cpu().numpy()
    seen = np.isin(inv2[te], inv2[tr]).mean()
    probes = {"stump_top5": [{"feature": names_f[i], "balanced_accuracy": float(stumps[i])} for i in order[:5]],
              "depth3_tree_balanced_accuracy": tree_bal, "test_windows_seen_in_train": float(seen)}
    print(json.dumps(probes, indent=1))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(to_numpy(X), columns=names_f)
    df["attack_type"], df["split_random"], df["split_time"] = y, split_random, split_time
    df["start_row"] = start_row  # lets the CNN-GRU rebuild the packet sequence of each window
    path = OUT_DIR / f"edge_windows_w{W}.parquet"
    df.to_parquet(path)
    meta = {"window": W, "features": names_f, "excluded_captures": EXCLUDED, "recovered_captures": RECOVERED,
            "timing_imputation": "no-timestamp windows (DDoS_UDP, MITM): 5 timing features sampled from real "
                                 "windows; per-packet iat sampled likewise in train_cnn_gru_unified; no flag",
            "counts": counts, "probes": probes,
            "split_sizes": {s: pd.Series(df[f"split_{s}"]).value_counts().to_dict() for s in ("random", "time")}}
    (OUT_DIR / f"edge_windows_w{W}.json").write_text(json.dumps(to_jsonable(meta), indent=2), encoding="utf-8")
    save_result(f"edge_windows_w{W}", meta, __file__)
    print(f"{len(df):,} windows x {len(names_f)} features -> {path}")


if __name__ == "__main__":
    main()
