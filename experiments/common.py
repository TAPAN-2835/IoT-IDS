"""
experiments/common.py

Shared helpers for the Task 1 experiments (B1-B11, verify_claims.py).

Every result file written through save_result() carries a provenance block
(script, git commit, time, data fingerprint), so a number in the paper can be
traced back to the run that produced it.
"""
import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq
import torch
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import src.config as cfg
from src.data_loader import get_csv_files

PAPER_RESULTS = cfg.RESULTS_DIR / "paper"
PAPER_FIGURES = cfg.BASE_DIR / "paper" / "figures"
PAPER_RESULTS.mkdir(parents=True, exist_ok=True)
PAPER_FIGURES.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 7, 2024)
TAG = "strict_no_mqtt_binary"
FINAL_ID = f"F_{TAG}_best_s42"
FINAL_SEED_IDS = [f"F_{TAG}_best_s{s}" for s in SEEDS]
TUNING_ID = f"F_{TAG}_tuning"
XGB_ID = "N01_xgb_binary_strict_nomqtt"
MLP_ID = "A_mlp_s42"
THRESHOLD_GRID = np.arange(0.05, 0.96, 0.01)  # same grid as src.training.choose_threshold

# Raw Edge-IIoTset columns grouped by why they are not behavioural features.
# Used to label the top features of leaky models (B1, B3).
SHORTCUT_GROUPS = {
    "address/identity": ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4",
                         "arp.dst.proto_ipv4", "tcp.srcport", "tcp.dstport", "udp.port"],
    "per-packet identifier": ["tcp.seq", "tcp.ack", "tcp.ack_raw", "tcp.checksum", "icmp.checksum",
                              "icmp.seq_le", "udp.stream", "icmp.transmit_timestamp", "mbtcp.trans_id"],
}


def shortcut_group(raw_column: str, empty_token_columns=()) -> str | None:
    """Why a raw column is a shortcut, or None if it describes packet behaviour."""
    for group, cols in SHORTCUT_GROUPS.items():
        if raw_column in cols:
            return group
    if raw_column.startswith("mqtt."):
        return "MQTT (Normal-only protocol)"
    if raw_column in empty_token_columns:
        return "empty-field spelling (\"0\" vs \"0.0\")"
    return None


def empty_token_columns() -> list:
    """Text columns whose empty-field spelling alone separates the classes (audit_shortcuts.py --raw)."""
    audit = pd.read_csv(cfg.AUDIT_DIR / "empty_token_audit.csv")
    return audit.loc[audit["empty_format_separates_classes"], "column"].tolist()


# ── provenance and output ──────────────────────────────────────────────────────

def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=cfg.BASE_DIR, capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return None


def provenance(script: str, **extra) -> dict:
    return {
        "script": Path(script).name,
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        **extra,
    }


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_result(name: str, payload: dict, script: str, **prov) -> Path:
    """Write results/paper/<name>.json with a provenance block first."""
    out = PAPER_RESULTS / f"{name}.json"
    body = {"provenance": provenance(script, **prov), **payload}
    out.write_text(json.dumps(to_jsonable(body), indent=2), encoding="utf-8")
    print(f"Saved {out.relative_to(cfg.BASE_DIR)}")
    return out


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        print(f"[{datetime.now():%H:%M:%S}] {self.label} ...", flush=True)
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        print(f"[{datetime.now():%H:%M:%S}] {self.label} done in {self.seconds:.1f}s", flush=True)


# ── experiment records and the final binary data ──────────────────────────────

def load_record(exp_id: str) -> dict:
    return json.load(open(cfg.EXPERIMENTS_DIR / exp_id / "experiment_record.json", encoding="utf-8"))


def final_training_settings():
    """(model_kwargs, common kwargs) of the tuned CNN-GRU, exactly as run_final_studies.py uses them."""
    best = json.load(open(cfg.EXPERIMENTS_DIR / TUNING_ID / "best_params.json", encoding="utf-8"))
    model_kwargs = {k: best[k] for k in ("conv_filters", "kernel_size", "gru_units", "dense_units", "dropout")}
    common = dict(loss_type=best["loss"], epochs=cfg.EPOCHS, tune_threshold=True,
                  learning_rate=best["learning_rate"], batch_size=best["batch_size"])
    return model_kwargs, common


# Host RAM is reserved for other work on this machine: feature matrices are read one
# parquet column at a time straight into GPU memory, so a split never sits in RAM.

def load_split_tensor(split: str, dev=None, data_dir=None) -> torch.Tensor:
    path = (data_dir or cfg.PROCESSED_DATA_DIR) / f"X_{split}.parquet"
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    out = torch.empty((pf.metadata.num_rows, len(names)), dtype=torch.float32, device=dev or device())
    for j, c in enumerate(names):
        col = np.array(pq.read_table(path, columns=[c]).column(0).to_numpy(), dtype=np.float32)
        out[:, j] = torch.from_numpy(col).to(out.device)
    return out


def load_labels(split: str, data_dir=None) -> np.ndarray:
    path = (data_dir or cfg.PROCESSED_DATA_DIR) / f"y_{split}.parquet"
    return pq.read_table(path).column(0).to_numpy().astype(np.int64)


def load_final_data(splits=("train", "val", "test"), dev=None):
    """GPU tensors X_<split> and numpy labels y_<split> of data/processed/.

    Refuses to run unless the data is what the final model was trained on.
    """
    from src.preprocessing import load_processed_metadata
    meta = load_processed_metadata()
    expected = load_record(FINAL_ID)["preprocessing"]["fingerprint"]
    if meta["fingerprint"] != expected or meta["target_col"] != "Attack_label":
        raise RuntimeError(
            f"data/processed/ has fingerprint {meta['fingerprint']} (policy={meta['feature_policy']}) but "
            f"{FINAL_ID} was trained on {expected}. Rebuild it with "
            "`python run_clean_baselines.py --policy strict_no_mqtt --stage binary`.")
    data = {}
    for s in splits:
        data[f"X_{s}"] = load_split_tensor(s, dev)
        data[f"y_{s}"] = load_labels(s)
        if data[f"X_{s}"].shape[1] != meta["n_features"]:
            raise RuntimeError("data/processed/metadata.json does not match the parquet files.")
    return data, meta


def to_numpy(X) -> np.ndarray:
    return X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else X


class _TensorChunks(xgb.DataIter):
    """Feeds a (GPU) tensor to XGBoost in host-sized chunks (no cupy needed)."""

    def __init__(self, X, y=None, chunk=200_000):
        self.X, self.y, self.chunk, self.pos = X, y, chunk, 0
        super().__init__()

    def next(self, input_data):
        if self.pos >= len(self.X):
            return 0
        sl = slice(self.pos, self.pos + self.chunk)
        input_data(data=to_numpy(self.X[sl]), label=None if self.y is None else np.asarray(self.y[sl]))
        self.pos += self.chunk
        return 1

    def reset(self):
        self.pos = 0


def xgb_train(params, X, y, rounds):
    """XGBoost on the GPU from a tensor/array, streamed in chunks."""
    return xgb.train(params, xgb.QuantileDMatrix(_TensorChunks(X, y)), num_boost_round=rounds)


def xgb_predict(booster, X, chunk=200_000, **kwargs) -> np.ndarray:
    return np.concatenate([booster.predict(xgb.DMatrix(to_numpy(X[i:i + chunk])), **kwargs)
                           for i in range(0, len(X), chunk)])


def check_same_data(exp_id: str, meta: dict) -> dict:
    record = load_record(exp_id)
    fp = record.get("preprocessing", {}).get("fingerprint")
    if fp != meta["fingerprint"]:
        raise RuntimeError(f"{exp_id} was trained on data {fp}, not the loaded {meta['fingerprint']}.")
    return record


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_torch_model(exp_id: str, input_dim: int, dev=None):
    """Load a binary model from its own checkpoint (architecture taken from the record)."""
    from src.explainability import _architecture_kwargs
    from src.models import CNN1D, CNN_GRU, GRUBaseline, MLP
    exp_dir = cfg.EXPERIMENTS_DIR / exp_id
    name = load_record(exp_id)["model"]
    cls = {"CNN-GRU": CNN_GRU, "MLP": MLP, "1D-CNN": CNN1D, "GRU": GRUBaseline}[name]
    kwargs = _architecture_kwargs(exp_dir) if name == "CNN-GRU" else {}
    model = cls(input_dim, 1, **kwargs)
    model.load_state_dict(torch.load(exp_dir / "best_model.pt", map_location="cpu"))
    return model.to(dev or device()).eval()


@torch.no_grad()
def predict_proba(model, X, dev=None, batch: int = 8192) -> np.ndarray:
    """Sigmoid outputs for a numpy array or a tensor (kept on its device)."""
    dev = dev or next(model.parameters()).device
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        xb = xb.to(dev) if isinstance(xb, torch.Tensor) else \
            torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(dev)
        out.append(torch.sigmoid(model(xb)).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def best_threshold(y_val, p_val) -> float:
    """Validation threshold maximising macro-F1 (same grid as the training code)."""
    scores = [macro_f1(y_val, (p_val > t).astype(int)) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


# ── reproducible single-thread timing on hybrid (P-core / E-core) CPUs ─────────

def efficiency_classes() -> dict:
    """Logical CPU index -> efficiency class (higher = faster core) on Windows; {} elsewhere.

    On hybrid CPUs (e.g. the i7-14650HX used here) one thread is 2-3x faster on a performance
    core than on an efficiency core, and an unpinned, low-priority process may be throttled
    further, so latency is only comparable when the core type is fixed.
    """
    if os.name != "nt":
        return {}
    import ctypes
    import ctypes.wintypes as wt
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    length = wt.ULONG(0)
    k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(length), None, 0)
    buf = (ctypes.c_byte * length.value)()
    if not k32.GetSystemCpuSetInformation(buf, length, ctypes.byref(length), None, 0):
        return {}
    out, off = {}, 0
    while off < length.value:  # SYSTEM_CPU_SET_INFORMATION records
        size = ctypes.c_uint32.from_buffer(buf, off).value
        out[ctypes.c_uint8.from_buffer(buf, off + 14).value] = ctypes.c_uint8.from_buffer(buf, off + 18).value
        off += size
    return out


def timing_cores() -> dict:
    """{'P-core': cpu, 'E-core': cpu} (first logical CPU of each class); {'any': None} if not hybrid."""
    classes = efficiency_classes()
    if len(set(classes.values())) < 2:
        return {"any": None}
    fast, slow = max(classes.values()), min(classes.values())
    return {"P-core": min(c for c, e in classes.items() if e == fast),
            "E-core": min(c for c, e in classes.items() if e == slow)}


def disable_power_throttling():
    """Opt this process out of Windows EcoQoS throttling (best effort) so timings are not slowed down."""
    if os.name != "nt":
        return
    import ctypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    state = _State(1, 0x1, 0x0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED controlled, not throttled
    k32 = ctypes.WinDLL("kernel32")
    k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))


def pin_to(cpu):
    """Restrict this process to one logical CPU (None = all CPUs)."""
    import psutil
    psutil.Process().cpu_affinity([cpu] if cpu is not None else list(range(psutil.cpu_count())))


def balanced_accuracy(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


@torch.no_grad()
def gpu_stump_scan(X_tr, y_tr, X_te, y_te):
    """Balanced test accuracy of a depth-1 Gini tree on each column alone (binary 0/1 labels).

    Same rule as sklearn's DecisionTreeClassifier(max_depth=1): the split minimising the
    weighted Gini impurity, midway between two distinct training values; each side
    predicts its majority class. Runs on the GPU column by column.
    """
    y = torch.as_tensor(np.asarray(y_tr), device=X_tr.device).float()
    y_te_np = np.asarray(y_te)
    n, pos = len(y), y.sum()
    out = []
    for j in range(X_tr.shape[1]):
        v, order = torch.sort(X_tr[:, j])
        cum_pos = torch.cumsum(y[order], 0)[:-1]          # positives left of each cut
        n_left = torch.arange(1, n, device=y.device, dtype=torch.float32)
        valid = v[1:] > v[:-1]
        if not valid.any():
            pred = np.full(len(y_te_np), int(pos * 2 > n))
            out.append(balanced_accuracy(y_te_np, pred))
            continue
        n_right = n - n_left
        p_l, p_r = cum_pos / n_left, (pos - cum_pos) / n_right
        gini = n_left * 2 * p_l * (1 - p_l) + n_right * 2 * p_r * (1 - p_r)
        gini[~valid] = float("inf")
        k = int(torch.argmin(gini))
        thr = (v[k] + v[k + 1]) / 2
        left_cls, right_cls = int(p_l[k] > 0.5), int(p_r[k] > 0.5)
        pred = torch.where(X_te[:, j] <= thr, left_cls, right_cls).cpu().numpy()
        out.append(balanced_accuracy(y_te_np, pred))
    return np.array(out)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def pairwise_jaccard(lists) -> list:
    return [jaccard(lists[i], lists[j]) for i in range(len(lists)) for j in range(i + 1, len(lists))]


def random_feature_draws(feature_names, exclude, n_draws=20, k=5, seed=cfg.GLOBAL_SEED) -> list:
    """The random-control feature sets shared by B2 (zeroing) and B5 (retraining)."""
    rng = np.random.default_rng(seed)
    pool = [f for f in feature_names if f not in set(exclude)]
    return [sorted(rng.choice(pool, size=k, replace=False).tolist()) for _ in range(n_draws)]


def shap_top5() -> list:
    """Top-5 SHAP features of the final model, as used by the original fidelity test (A9)."""
    return json.load(open(cfg.RESULTS_DIR / "shap_fidelity.json", encoding="utf-8"))["top5_shap"]


# ── raw CSV and the row-level split ────────────────────────────────────────────

def raw_csv_path() -> Path:
    return get_csv_files()[0]


def stream_raw(columns, types=None):
    """Yield record batches (1 MB of CSV each) of some raw columns, in file order.

    Small single-threaded blocks keep the reader's peak RAM near 100 MB (16 MB blocks peak ~0.7 GB).
    """
    conv = pv.ConvertOptions(include_columns=list(columns), column_types=types or {}, strings_can_be_null=True)
    with pv.open_csv(raw_csv_path(), read_options=pv.ReadOptions(block_size=1 << 20, use_threads=False),
                     convert_options=conv) as reader:
        yield from reader


def raw_labels():
    """(Attack_label int8, Attack_type code int8, type names) for every raw row, streamed."""
    labels, codes, lookup = [], [], {}
    for b in stream_raw(["Attack_label", "Attack_type"], {"Attack_type": pa.string()}):
        labels.append(b.column("Attack_label").to_numpy().astype(np.int8))
        enc = pc.dictionary_encode(b.column("Attack_type"))
        local = np.array([lookup.setdefault(v, len(lookup)) for v in enc.dictionary.to_pylist()], dtype=np.int8)
        codes.append(local[enc.indices.to_numpy()])
    return np.concatenate(labels), np.concatenate(codes), list(lookup)


def raw_float(column) -> np.ndarray:
    return np.concatenate([b.column(0).to_numpy().astype(np.float32)
                           for b in stream_raw([column], {column: pa.float32()})])


def raw_frame_seconds() -> np.ndarray:
    """frame.time ('2021 HH:MM:SS.f', no date) as seconds since midnight; NaN where it is not a time."""
    out = []
    for b in stream_raw(["frame.time"], {"frame.time": pa.string()}):
        m = pc.extract_regex(pc.utf8_trim_whitespace(b.column(0)),
                             r"^\d{4} (?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2}(?:\.\d+)?)$")
        parts = [pc.cast(pc.struct_field(m, f), pa.float64()).to_numpy(zero_copy_only=False) for f in ("h", "m", "s")]
        out.append(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return np.concatenate(out)


def split_indices(y: np.ndarray, seed: int = cfg.RANDOM_SEED):
    """Raw-row indices of train/val/test, reproducing run_preprocessing_pipeline's two-stage split.

    train_test_split with stratify draws the same permutation for the same labels and
    seed whatever X is, so splitting np.arange(n) recovers which raw row went where.
    """
    test_val_ratio = cfg.VAL_RATIO + cfg.TEST_RATIO
    idx = np.arange(len(y))
    idx_train, idx_temp, _, y_temp = train_test_split(idx, y, test_size=test_val_ratio,
                                                      random_state=seed, stratify=y)
    idx_val, idx_test = train_test_split(idx_temp, test_size=cfg.TEST_RATIO / test_val_ratio,
                                         random_state=seed, stratify=y_temp)
    return idx_train, idx_val, idx_test


def verified_split(meta: dict):
    """Raw-row indices of the processed binary splits, checked against labels and a feature column.

    Returns (idx_train, idx_val, idx_test, y, type_code, type_names) for every raw row.
    """
    y, type_code, type_names = raw_labels()
    if len(y) != meta["train_size"] + meta["val_size"] + meta["test_size"]:
        raise RuntimeError("Raw row count differs from the processed data; cannot map rows.")
    splits = dict(zip(("train", "val", "test"), split_indices(y)))
    tcp_len = raw_float("tcp.len").astype(np.float64)
    for split, idx in splits.items():
        if not np.array_equal(y[idx], load_labels(split)):
            raise RuntimeError(f"Reproduced {split} split labels differ from data/processed/.")
        # The processed column is StandardScaler(raw tcp.len): an exact affine map.
        proc = pq.read_table(cfg.PROCESSED_DATA_DIR / f"X_{split}.parquet", columns=["num__tcp.len"])
        proc_v = proc.column(0).to_numpy().astype(np.float64)
        raw_v = tcp_len[idx]
        slope, intercept = np.polyfit(raw_v[:200_000], proc_v[:200_000], 1)
        if np.max(np.abs(slope * raw_v + intercept - proc_v)) > 1e-3:
            raise RuntimeError(f"Reproduced {split} split rows differ from data/processed/ (tcp.len check).")
    return splits["train"], splits["val"], splits["test"], y, type_code, type_names
