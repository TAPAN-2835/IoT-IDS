"""
dashboard/demo.py

Live-prediction demo for the dashboard: the FINAL unified CNN-GRU (22 classes, focal loss)
classifies real held-out CICIoT2023 flow records (never seen in training) and SHAP explains each
verdict. CICIoT2023 records are served because they load straight from the processed parquet (no
raw-CSV rebuild), so the demo starts quickly and runs on the CPU.

The public interface (DemoModel.info / random_sample / predict, warm_up, get_demo, DemoUnavailable)
is unchanged, so the API and front-end keep working.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

CHECKPOINT = BASE_DIR / "results" / "experiments" / "U_cnn_gru_seq_s42"
# MUST match what the model trained on: train_unified.CIC_DIR = processed_ciciot_strict/category
# (the strict policy has no packet_count / raw-count shortcuts).
CIC_DIR = BASE_DIR / "data" / "processed_ciciot_strict" / "category"
RESULTS = BASE_DIR / "results" / "paper" / "unified_cnn_gru.json"
POOL_PER_CLASS = 120          # held-out records sampled per category for the demo pool
BACKGROUND_ROWS = 100         # SHAP background
PREP_HINT = ("train the final model first: "
             "python experiments/unified/train_cnn_gru_unified.py --mode final --variant seq_agg_w --loss focal")


class DemoUnavailable(RuntimeError):
    pass


class _CicAttackScore(torch.nn.Module):
    """P(attack) = 1 - P(Benign) of the CICIoT2023 branch, for SHAP."""
    def __init__(self, model, benign):
        super().__init__()
        self.m, self.benign = model, benign

    def forward(self, cic):
        logits = self.m(None, None, cic)
        return (1 - torch.softmax(logits, dim=1)[:, self.benign]).unsqueeze(1)


class DemoModel:
    def __init__(self):
        from src.models import UnifiedCNNGRU

        if not (CHECKPOINT / "best_model.pt").exists() or not (CHECKPOINT / "config.json").exists():
            raise DemoUnavailable(f"Final model not found. Run: {PREP_HINT}")
        if not (CIC_DIR / "X_test.parquet").exists() or not (CIC_DIR / "metadata.json").exists():
            raise DemoUnavailable("Processed CICIoT2023 data not found in data/processed_ciciot/category/.")

        cfg = json.load(open(CHECKPOINT / "config.json", encoding="utf-8"))
        self.classes = cfg["classes"]
        self.benign = self.classes.index("Benign")
        meta = json.load(open(CIC_DIR / "metadata.json", encoding="utf-8"))
        if meta.get("feature_policy") != "ciciot_flow_strict":          # guard: must be the shortcut-free data
            raise DemoUnavailable(
                f"CICIoT2023 data has policy '{meta.get('feature_policy')}', but the model was trained on "
                "'ciciot_flow_strict'. Point CIC_DIR at data/processed_ciciot_strict/category.")
        self.feature_names = meta["feature_names"]
        self.cic_label = {int(k): v for k, v in meta["label_mapping"].items()}   # 0..7 -> category name

        # held-out CICIoT2023 test records (loaded exactly as training loads them)
        X = self._load_parquet(CIC_DIR / "X_test.parquet")
        y_cat = pq.read_table(CIC_DIR / "y_test.parquet").column(0).to_numpy().astype(int)
        rng = np.random.default_rng(0)
        pool = []
        for c in np.unique(y_cat):
            idx = np.flatnonzero(y_cat == c)
            pool.append(rng.choice(idx, min(POOL_PER_CLASS, len(idx)), replace=False))
        sel = np.concatenate(pool)
        self.X = X[sel]
        self.y_cat = y_cat[sel]                                   # 0..7 category index
        self.y = (self.y_cat != 0).astype(int)                   # 1 = attack, 0 = Benign (api compatibility)

        torch.set_num_threads(2)
        self.model = UnifiedCNNGRU(d_packet=41, d_cic=self.X.shape[1], num_classes=len(self.classes), d_agg=53,
                                   conv_filters=cfg["conv_filters"], gru_units=cfg["gru_units"],
                                   dense_units=cfg["dense_units"])
        self.model.load_state_dict(torch.load(CHECKPOINT / "best_model.pt", map_location="cpu"))
        self.model.eval()

        import shap
        bg = torch.from_numpy(self._load_parquet(CIC_DIR / "X_train.parquet", limit=BACKGROUND_ROWS))
        self.explainer = shap.GradientExplainer(_CicAttackScore(self.model, self.benign), bg)
        self.lock = threading.Lock()

    @staticmethod
    def _load_parquet(path, limit=None):
        pf = pq.ParquetFile(path)
        if limit is not None:
            batch = next(pf.iter_batches(batch_size=limit))
            return np.ascontiguousarray(batch.to_pandas().to_numpy(dtype=np.float32))
        return np.ascontiguousarray(pq.read_table(path).to_pandas().to_numpy(dtype=np.float32))

    def info(self):
        s = json.load(open(RESULTS, encoding="utf-8"))["summary"]["CICIoT2023"] if RESULTS.exists() else {}
        g = lambda k: round(s[k]["mean"], 4) if k in s else None
        return {
            "experiment_id": "U_cnn_gru_seq_s42",
            "model": "Unified CNN-GRU (final · focal loss · 22 classes)",
            "dataset": "CICIoT2023 flow records (held-out test set)",
            "parameters": 791000,
            "size_kb": 1588,                               # 1.55 MB (FP16)
            "threshold": 0.5,
            "test_macro_f1": g("binary_macro_f1"),          # attack vs normal on CICIoT2023
            "test_category_macro_f1": g("fine_macro_f1"),
            "test_detection_rate": g("detection_rate"),
            "test_false_alarm_rate": g("false_alarm_rate"),
            "pool_size": int(len(self.y)),
        }

    def random_sample(self, kind):
        rng = np.random.default_rng()
        if kind == "attack":
            candidates = np.flatnonzero(self.y == 1)
        elif kind == "normal":
            candidates = np.flatnonzero(self.y == 0)
        else:
            candidates = np.arange(len(self.y))
        return int(rng.choice(candidates))

    def predict(self, sample_id, top_k=6):
        if not 0 <= sample_id < len(self.y):
            raise ValueError(f"sample_id must be between 0 and {len(self.y) - 1}")
        x = torch.from_numpy(self.X[sample_id:sample_id + 1])
        with self.lock, torch.no_grad():
            t0 = time.perf_counter()
            logits = self.model(None, None, x)
            probs = torch.softmax(logits, dim=1)[0]
            latency_ms = (time.perf_counter() - t0) * 1000
        pred_idx = int(torch.argmax(probs).item())
        prob_attack = float(1 - probs[self.benign].item())
        with self.lock:
            sv = np.asarray(self.explainer.shap_values(x, nsamples=100)).reshape(-1)[: len(self.feature_names)]
        order = np.argsort(-np.abs(sv))[:top_k]
        reasons = [{"feature": self.feature_names[j], "value": f"{self.X[sample_id, j]:.4g}",
                    "contribution": float(sv[j]), "pushes_towards": "attack" if sv[j] > 0 else "normal"}
                   for j in order]
        predicted_attack = prob_attack > 0.5
        actual_attack = bool(self.y[sample_id] == 1)
        confidence = prob_attack if predicted_attack else (1.0 - prob_attack)
        pred_cat = self.classes[pred_idx]
        # per-class scores over the 8 CICIoT2023 classes (Benign + 7 categories), for the "data journey" chart
        cic_names = [self.cic_label[i] for i in range(len(self.cic_label))]
        class_probabilities = sorted(
            [{"class": n, "prob": float(probs[self.classes.index(n)])} for n in cic_names],
            key=lambda d: -d["prob"])
        vals = self.X[sample_id]                                   # flow features with the largest magnitude
        active_fields = [{"feature": self.feature_names[j], "value": f"{vals[j]:.4g}"}
                         for j in np.argsort(-np.abs(vals))[:10]]
        top_names = ", ".join(r["feature"] for r in reasons[:3])
        if predicted_attack:
            interpretation = (f"Flagged as ATTACK ({prob_attack * 100:.1f}% attack probability; "
                              f"closest category: {pred_cat}), driven primarily by {top_names}.")
        else:
            interpretation = (f"Classified as NORMAL ({confidence * 100:.1f}% confidence; attack score "
                              f"{prob_attack * 100:.1f}%), shaped by {top_names}.")
        return {
            "sample_id": sample_id,
            "probability_attack": prob_attack,
            "confidence": confidence,
            "threshold": 0.5,
            "prediction": "ATTACK" if predicted_attack else "NORMAL",
            "actual": "ATTACK" if actual_attack else "NORMAL",
            "correct": predicted_attack == actual_attack,
            "predicted_category": pred_cat,
            "actual_category": self.cic_label[int(self.y_cat[sample_id])],
            "latency_ms": latency_ms,
            "top_reasons": reasons,
            "active_fields": active_fields,
            "interpretation": interpretation,
            "class_probabilities": class_probabilities,
            "n_features": int(self.X.shape[1]),
        }


_demo = None
_demo_error = None
_init_lock = threading.Lock()


def warm_up():
    """Load the model and SHAP in the background so the first click is fast."""
    threading.Thread(target=_safe_get, daemon=True).start()


def _safe_get():
    try:
        get_demo()
    except DemoUnavailable:
        pass


def get_demo():
    """Load once on first use; remember a failure so the page can explain it."""
    global _demo, _demo_error
    with _init_lock:
        if _demo is None and _demo_error is None:
            try:
                _demo = DemoModel()
            except DemoUnavailable as e:
                _demo_error = str(e)
        if _demo is None:
            raise DemoUnavailable(_demo_error)
        return _demo
