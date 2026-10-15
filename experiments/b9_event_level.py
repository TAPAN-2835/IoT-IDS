"""
B9. Event-level detection (no reference paper reports it).

A flood has thousands of packets, so missing a third of the packets can still mean
catching every attack quickly. This turns the per-packet predictions of the final
models into what an operator would see.

Capture order: DNN-EdgeIIoT-dataset.csv holds one contiguous block per traffic type
(one capture per attack), and frame.time increases inside each block apart from a
few reordered packets and midnight wraps (the field has no date). In the DDoS_UDP
and MITM blocks frame.time holds IP addresses / numbers instead of times, so those
two are left out of the time-based measures (recorded below).

Only TEST rows are scored (a random 15% of every capture), mapped back to their raw
position with the verified split from experiments/common.py. Counting rules ("at
least k flagged packets") therefore apply to the sampled stream.

Measures, for the final CNN-GRU (validation threshold) and XGBoost (0.5):
  events   attack sessions = runs of one capture split at gaps > 60 s;
           share detected (>= k flagged test packets), time and raw packets from the
           session start to the first flagged test packet.
  windows  fixed windows of W seconds: share of attack windows that raise an alert
           (>= k flagged), and false alerts per hour on the Normal capture.

Writes results/paper/event_level.json.

Usage:
    python experiments/b9_event_level.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

import src.config as cfg
from experiments.common import (FINAL_ID, XGB_ID, check_same_data, device, load_final_data, load_torch_model,
                                predict_proba, raw_frame_seconds, save_result, verified_split, xgb_predict)
from src.preprocessing import load_processed_metadata

SESSION_GAP_S = 60.0
K_VALUES = (1, 3, 10)
WINDOWS_S = (1.0, 10.0, 60.0)


def unwrap_midnight(t: np.ndarray) -> np.ndarray:
    """Add a day each time the clock jumps back by more than 12 h (the date is not recorded)."""
    jumps = np.concatenate([[0], np.diff(t)]) < -43_200
    return t + 86_400 * np.cumsum(jumps)


def capture_blocks(attack_type: np.ndarray):
    """(type code, start, stop) of each contiguous block; raises if a type appears in two blocks."""
    change = np.flatnonzero(attack_type[1:] != attack_type[:-1]) + 1
    starts = np.concatenate([[0], change])
    stops = np.concatenate([change, [len(attack_type)]])
    blocks = [(attack_type[s], s, e) for s, e in zip(starts, stops)]
    names = [b[0] for b in blocks]
    if len(names) != len(set(names)):
        raise RuntimeError("A traffic type appears in more than one block; capture order is not preserved.")
    return blocks


def sessions(t: np.ndarray, gap: float) -> np.ndarray:
    """Session id per row: a new session starts after a gap longer than `gap` seconds."""
    return np.cumsum(np.concatenate([[0], np.diff(t)]) > gap)


def event_metrics(rows: pd.DataFrame) -> dict:
    """rows: test rows of attack captures with columns type, session, t, raw_pos, start_t, start_pos, flag."""
    out = []
    for (typ, sid), g in rows.groupby(["type", "session"], sort=False):
        g = g.sort_values("raw_pos")
        flagged = g[g["flag"]]
        rec = {"type": typ, "session": int(sid), "test_packets": len(g), "flagged": len(flagged),
               "duration_s": float(g["end_t"].iloc[0] - g["start_t"].iloc[0])}
        for k in K_VALUES:
            rec[f"detected_k{k}"] = len(flagged) >= k
        if len(flagged):
            first = flagged.iloc[0]
            rec["seconds_to_first_flag"] = float(first["t"] - first["start_t"])
            rec["raw_packets_to_first_flag"] = int(first["raw_pos"] - first["start_pos"])
        out.append(rec)
    events = pd.DataFrame(out)
    summary = {"n_events": len(events)}
    for k in K_VALUES:
        summary[f"share_detected_k{k}"] = float(events[f"detected_k{k}"].mean())
    det = events.dropna(subset=["seconds_to_first_flag"])
    summary["seconds_to_first_flag_median"] = float(det["seconds_to_first_flag"].median())
    summary["seconds_to_first_flag_max"] = float(det["seconds_to_first_flag"].max())
    summary["raw_packets_to_first_flag_median"] = float(det["raw_packets_to_first_flag"].median())
    summary["raw_packets_to_first_flag_max"] = int(det["raw_packets_to_first_flag"].max())
    return {"summary": summary, "events": events.to_dict(orient="records")}


def window_metrics(attack_rows: pd.DataFrame, normal_rows: pd.DataFrame) -> dict:
    out = {}
    for w in WINDOWS_S:
        a = attack_rows.assign(win=np.floor(attack_rows["t"] / w))
        a_counts = a.groupby(["type", "session", "win"])["flag"].agg(["sum", "size"])
        n = normal_rows.assign(win=np.floor(normal_rows["t"] / w))
        n_counts = n.groupby("win")["flag"].sum()
        active_hours = len(n_counts) * w / 3600
        res = {"attack_windows": int(len(a_counts)), "normal_windows": int(len(n_counts)),
               "normal_active_hours": active_hours}
        for k in K_VALUES:
            alert_a = a_counts["sum"] >= k
            alert_n = (n_counts >= k).to_numpy()
            wins = n_counts.index.to_numpy()
            # consecutive alerting windows count as one alert episode
            episodes = int(np.sum(alert_n & ~np.concatenate([[False], alert_n[:-1] & (np.diff(wins) == 1)])))
            res[f"k{k}"] = {
                "attack_window_detection_rate": float(alert_a.mean()),
                "attack_window_detection_rate_by_type": alert_a.groupby(level="type").mean().round(4).to_dict(),
                "false_alert_windows": int(alert_n.sum()),
                "false_alert_windows_per_hour": float(alert_n.sum() / active_hours),
                "false_alert_episodes_per_hour": float(episodes / active_hours),
            }
        out[f"{w:g}s"] = res
    return out


def main():
    meta = load_processed_metadata()
    final = check_same_data(FINAL_ID, meta)
    check_same_data(XGB_ID, meta)
    _, _, idx_test, _, type_code, type_names = verified_split(meta)
    data, _ = load_final_data(("test",))

    blocks = capture_blocks(type_code)
    t_raw = raw_frame_seconds()
    t = np.full(len(type_code), np.nan)
    block_info, no_time = [], []
    session_id = np.zeros(len(type_code), dtype=np.int64)
    for code, s, e in blocks:
        typ = type_names[code]
        tb = t_raw[s:e]
        parse_rate = float(np.mean(~np.isnan(tb)))
        block_info.append({"type": typ, "rows": int(e - s), "time_parse_rate": parse_rate})
        if parse_rate < 0.99:
            no_time.append(typ)
            continue
        tb = unwrap_midnight(pd.Series(tb).ffill().bfill().to_numpy())
        t[s:e] = tb
        session_id[s:e] = sessions(tb, SESSION_GAP_S)
        block_info[-1].update({"span_hours": float((tb.max() - tb.min()) / 3600),
                               "sessions": int(session_id[s:e].max() + 1),
                               "backward_steps": int(np.sum(np.diff(tb) < 0))})
    del t_raw

    model = load_torch_model(FINAL_ID, data["X_test"].shape[1], device())
    probs = {"CNN-GRU": predict_proba(model, data["X_test"])}
    booster = xgb.Booster()
    booster.load_model(cfg.EXPERIMENTS_DIR / XGB_ID / "model.ubj")
    probs["XGBoost"] = xgb_predict(booster, data["X_test"])
    thresholds = {"CNN-GRU": final["threshold"], "XGBoost": 0.5}
    del data, model
    torch.cuda.empty_cache()

    names_arr = np.array(type_names)
    test = pd.DataFrame({"raw_pos": idx_test, "type": names_arr[type_code[idx_test]], "t": t[idx_test],
                         "session": session_id[idx_test]})
    starts = {}  # (type, session) -> (start time, start raw position, end time) over ALL raw rows
    for code, s, e in blocks:
        typ = type_names[code]
        if typ in no_time:
            continue
        sid = session_id[s:e]
        for k in np.unique(sid):
            pos = np.flatnonzero(sid == k) + s
            starts[(typ, int(k))] = (t[pos[0]], pos[0], t[pos[-1]])
    key = list(zip(test["type"], test["session"]))
    test["start_t"] = [starts.get(k, (np.nan,) * 3)[0] for k in key]
    test["start_pos"] = [starts.get(k, (np.nan,) * 3)[1] for k in key]
    test["end_t"] = [starts.get(k, (np.nan,) * 3)[2] for k in key]

    results = {}
    for name, p in probs.items():
        test["flag"] = p > thresholds[name]
        timed = test[~test["type"].isin(no_time)]
        attack_rows = timed[timed["type"] != "Normal"]
        normal_rows = timed[timed["type"] == "Normal"]
        results[name] = {
            "threshold": thresholds[name],
            "packet_detection_rate_all_attack_test_rows": float(test.loc[test["type"] != "Normal", "flag"].mean()),
            "packet_detection_rate_by_type": test.groupby("type")["flag"].mean().round(4).to_dict(),
            "events": event_metrics(attack_rows),
            "windows": window_metrics(attack_rows, normal_rows),
        }
        print(name, results[name]["events"]["summary"])
        for w, r in results[name]["windows"].items():
            print(f"  window {w}: k1 detect {r['k1']['attack_window_detection_rate']:.3f} "
                  f"FA/h {r['k1']['false_alert_windows_per_hour']:.1f} | k3 detect "
                  f"{r['k3']['attack_window_detection_rate']:.3f} FA/h {r['k3']['false_alert_windows_per_hour']:.1f}")

    save_result("event_level", {
        "order_preserved": True,
        "order_check": "one contiguous block per traffic type; frame.time increasing inside blocks except "
                       "the counted backward steps (reordering and midnight wraps, unwrapped)",
        "blocks": block_info,
        "excluded_from_time_measures": {t_: "frame.time does not hold a time in this capture" for t_ in no_time},
        "settings": {"session_gap_s": SESSION_GAP_S, "k_values": K_VALUES, "windows_s": WINDOWS_S,
                     "scored_rows": "test split only (random 15% of each capture)"},
        "models": results,
    }, __file__, data_fingerprint=meta["fingerprint"])


if __name__ == "__main__":
    main()
