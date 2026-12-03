"""
IoT-IDS Dashboard API
FastAPI backend serving experiment data, audit info, and model artifacts.
"""

from contextlib import asynccontextmanager
import csv
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    from dashboard.demo import warm_up
    warm_up()
    yield


app = FastAPI(title="IoT-IDS Dashboard API", version="1.1.0", lifespan=_lifespan)

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = Path(__file__).parent / "static"

# ──────────────────────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────────────────────

def _safe_float(val):
    try:
        return float(val) if val not in (None, "", "null") else None
    except (ValueError, TypeError):
        return None


def _read_csv_as_dicts(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _stage_b_snapshot(paper_dir: Path, version: str, label: str, ckpt_dir: Path) -> dict:
    """Summarize one preserved Stage B UnifiedCNNGRU snapshot cleanly for Results Explorer."""
    uc = _read_json(paper_dir / "unified_cnn_gru.json") or {}
    ut = _read_json(paper_dir / "unified_cnn_gru_time.json") or {}
    uf = _read_json(paper_dir / "unified_cnn_gru_fidelity.json") or {}
    ud = _read_json(paper_dir / "unified_cnn_gru_deploy.json") or {}
    st = uc.get("setting", {})
    return {
        "version": version,
        "label": label,
        "status": "Exploratory (Stage B)",
        "live_demo_available": False,
        "checkpoint_present": (ckpt_dir / "best_model.pt").exists(),
        "classes_count": len(st.get("classes", [])),
        "loss": st.get("loss", "ce_sqrt"),
        "distill_alpha": st.get("distill_alpha"),
        "random_summary": uc.get("summary", {}),
        "time_summary": ut.get("summary", {}),
        "fidelity_summary": uf.get("summary", {}),
        "deploy": {
            "parameters": ud.get("parameters"),
            "size_kb": ud.get("size_kb"),
            "latency_ms_one_thread": ud.get("latency_ms_one_thread"),
        } if ud else None,
        "provenance": uc.get("provenance", {}),
    }


# ──────────────────────────────────────────────────────────────────────────────
# API Routes
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/api/status")
def get_status():
    """Return the project phase roadmap and completion status."""
    return {
        "phases": [
            {
                "id": 1,
                "name": "Data Audit & Shortcut Removal",
                "status": "complete",
                "description": "First models scored a fake 100%: empty fields were written \"0\" in Normal and \"0.0\" in attack captures. Canonicalised tokens, removed per-packet identifiers and MQTT, added automatic shortcut scans.",
                "artifacts": ["empty_token_audit.csv", "strict_no_mqtt_feature_policy.csv", "detection_ceiling.json"],
            },
            {
                "id": 2,
                "name": "Honest Baselines & Tuning",
                "status": "complete",
                "description": "Edge-IIoTset Normal vs Attack: CNN-GRU 0.858 Macro-F1 (3 seeds), XGBoost 0.868. Optuna (20 trials) adds nothing: models sit at the measured detection ceiling.",
                "artifacts": ["F_strict_no_mqtt_binary_best_s42", "N01_xgb_binary_strict_nomqtt"],
            },
            {
                "id": 3,
                "name": "Ablation: Is the Hybrid Needed?",
                "status": "complete",
                "description": "MLP, 1D-CNN, GRU and CNN-GRU all reach 0.858 on per-packet features; the MLP is smallest (24 KB).",
                "artifacts": ["A_mlp_s42", "A_cnn1d_s42", "A_gru_s42"],
            },
            {
                "id": 4,
                "name": "Explainability with Fidelity Proof",
                "status": "complete",
                "description": "SHAP top features: tcp.flags, RST/ACK/FIN, tcp.len. Removing the top-5 SHAP features drops Macro-F1 0.858 to 0.605; removing 5 random ones changes nothing.",
                "artifacts": ["FID_drop_top5_shap", "FID_drop_random5"],
            },
            {
                "id": 5,
                "name": "Edge Benchmark & Second Dataset",
                "status": "complete",
                "description": "FP16 model 159 KB with no loss. CICIoT2023 (flow data, window-size shortcut removed): binary 0.917 XGBoost / 0.890 CNN-GRU, 8 categories 0.752 / 0.675.",
                "artifacts": ["CS01_xgb_binary_strict", "CS02_cnn_gru_binary_strict", "CS05_cnn_gru_category_sqrt_strict"],
            },
            {
                "id": 6,
                "name": "Stage B: Unified 22-Class CNN-GRU (Final Model)",
                "status": "complete",
                "description": "One deep-learning UnifiedCNNGRU over 10-packet Edge windows + CICIoT2023 flows, 22 classes, trained with focal loss (no XGBoost distillation — XGBoost kept only as a reference). Random split: Edge 0.997 / 0.993 (15 cls), CICIoT2023 0.897 / 0.716; time-ordered split 0.982 / 0.971. DDoS_UDP and MITM recovered to F1 1.000. 1.55 MB (FP16). SHAP top-5 fidelity drop −0.167 vs −0.000 random on Edge. Open: windowed-MLP ablation and physical Raspberry-Pi validation.",
                "artifacts": ["U_cnn_gru_seq_s42", "U_cnn_gru_seq_s7", "U_cnn_gru_seq_s2024"],
            },
        ]
    }


@app.get("/api/experiments")
def get_experiments():
    """Return all experiments: completed ones from registry + planned future ones."""
    registry_path = RESULTS_DIR / "experiment_registry.csv"
    completed = {}

    if registry_path.exists():
        for row in _read_csv_as_dicts(registry_path):
            numeric_fields = [
                "accuracy", "precision", "recall", "f1",
                "macro_f1", "weighted_f1", "fpr", "fnr",
                "training_time", "inference_latency", "parameters", "model_size_mb",
            ]
            for field in numeric_fields:
                row[field] = _safe_float(row.get(field))
            row["status"] = "complete"
            row["has_artifacts"] = (RESULTS_DIR / "experiments" / row["experiment_id"]).exists()
            completed[row["experiment_id"]] = row

    # Experiments shown on the dashboard, in story order (leaky originals first, for contrast)
    planned_all = [
        {"experiment_id": "E01_random_forest_binary",          "model": "Random Forest (leaky original)", "task": "Binary · Edge-IIoTset",      "phase": 1},
        {"experiment_id": "E05_cnn_gru_binary",                "model": "CNN-GRU (leaky original)",       "task": "Binary · Edge-IIoTset",      "phase": 1},
        {"experiment_id": "N01_xgb_binary_strict_nomqtt",      "model": "XGBoost",                        "task": "Binary · Edge-IIoTset",      "phase": 2},
        {"experiment_id": "F_strict_no_mqtt_binary_best_s42",  "model": "CNN-GRU (final, tuned)",         "task": "Binary · Edge-IIoTset",      "phase": 2},
        {"experiment_id": "A_mlp_s42",                         "model": "MLP",                            "task": "Binary · Edge-IIoTset",      "phase": 3},
        {"experiment_id": "A_cnn1d_s42",                       "model": "1D-CNN",                         "task": "Binary · Edge-IIoTset",      "phase": 3},
        {"experiment_id": "A_gru_s42",                         "model": "GRU",                            "task": "Binary · Edge-IIoTset",      "phase": 3},
        {"experiment_id": "FID_drop_top5_shap",                "model": "CNN-GRU without top-5 SHAP",     "task": "Fidelity test",              "phase": 4},
        {"experiment_id": "FID_drop_random5",                  "model": "CNN-GRU without 5 random",       "task": "Fidelity test",              "phase": 4},
        {"experiment_id": "S03_xgb_multiclass_strict",         "model": "XGBoost",                        "task": "Attack type · Edge-IIoTset", "phase": 3},
        {"experiment_id": "L_strict_sqrt_weighted_s42",        "model": "CNN-GRU (sqrt weights)",         "task": "Attack type · Edge-IIoTset", "phase": 3},
        {"experiment_id": "CS01_xgb_binary_strict",            "model": "XGBoost",                        "task": "Binary · CICIoT2023",        "phase": 5},
        {"experiment_id": "CS02_cnn_gru_binary_strict",        "model": "CNN-GRU",                        "task": "Binary · CICIoT2023",        "phase": 5},
        {"experiment_id": "CS03_xgb_category_strict",          "model": "XGBoost",                        "task": "8 categories · CICIoT2023",  "phase": 5},
        {"experiment_id": "CS05_cnn_gru_category_sqrt_strict", "model": "CNN-GRU (sqrt weights)",         "task": "8 categories · CICIoT2023",  "phase": 5},
    ]

    result = []
    for p in planned_all:
        if p["experiment_id"] in completed:
            row = completed[p["experiment_id"]]
            row["phase"] = p["phase"]
            row["task"] = p["task"]
            pol = str(row.get("feature_policy", ""))
            if pol.startswith("ciciot"):
                row["dataset"] = "CICIoT2023"
            row["setting_badge"] = (
                "Historical (Leaky Baseline)"
                if p["phase"] == 1
                else "Precomputed (Stage A Verified)"
            )
            row["reproducible_locally"] = (
                (RESULTS_DIR / "experiments" / p["experiment_id"] / "best_model.pt").exists()
            )
            result.append(row)
        else:
            exp_dir = RESULTS_DIR / "experiments" / p["experiment_id"]
            status = "in_progress" if p["phase"] == 3 and p["task"] == "Binary" else "pending"
            # If results exist, mark complete
            if exp_dir.exists() and (exp_dir / "experiment_record.json").exists():
                status = "complete"
            result.append({
                **p,
                "status": status,
                "has_artifacts": exp_dir.exists(),
                "accuracy": None, "macro_f1": None,
                "inference_latency": None, "model_size_mb": None,
                "training_time": None, "parameters": None,
            })

    return {"experiments": result}


@app.get("/api/experiments/{exp_id}")
def get_experiment_detail(exp_id: str):
    """Return detailed record for one experiment including classification report and feature importance."""
    exp_dir = RESULTS_DIR / "experiments" / exp_id
    if not exp_dir.exists():
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found or not yet run.")

    record_path = exp_dir / "experiment_record.json"
    if not record_path.exists():
        raise HTTPException(status_code=404, detail="experiment_record.json missing.")

    with open(record_path, "r", encoding="utf-8") as f:
        record = json.load(f)

    # Classification report
    report_path = exp_dir / "classification_report.csv"
    if report_path.exists():
        record["classification_report"] = _read_csv_as_dicts(report_path)

    # Feature importance (top 20)
    fi_path = exp_dir / "feature_importance.csv"
    if fi_path.exists():
        rows = _read_csv_as_dicts(fi_path)
        # Normalise column names: may be 'feature'/'importance' or similar
        fi = []
        for r in rows:
            keys = list(r.keys())
            feat_key = next((k for k in keys if "feat" in k.lower()), keys[0])
            imp_key = next((k for k in keys if "imp" in k.lower()), keys[1] if len(keys) > 1 else keys[0])
            fi.append({"feature": r[feat_key], "importance": _safe_float(r.get(imp_key, 0))})
        fi.sort(key=lambda x: x["importance"] or 0, reverse=True)
        record["feature_importance"] = fi[:20]

    # Available images
    record["images"] = [f.name for f in exp_dir.iterdir() if f.suffix == ".png"]

    return record


@app.get("/api/experiments/{exp_id}/images/{filename}")
def get_experiment_image(exp_id: str, filename: str):
    """Serve a PNG artifact from an experiment directory."""
    image_path = RESULTS_DIR / "experiments" / exp_id / filename
    if not image_path.exists() or image_path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(str(image_path), media_type="image/png")


@app.get("/api/audit")
def get_audit():
    """Return dataset audit summary and leakage candidates."""
    result: dict = {}

    summary_path = RESULTS_DIR / "audit" / "dataset_summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            result["dataset_summary"] = json.load(f)

    leakage_path = RESULTS_DIR / "audit" / "leakage_candidates.txt"
    if leakage_path.exists():
        with open(leakage_path, "r", encoding="utf-8") as f:
            result["leakage_candidates"] = f.read().strip().split("\n")

    policy_path = RESULTS_DIR / "audit" / "operational_feature_policy.csv"
    if policy_path.exists():
        rows = _read_csv_as_dicts(policy_path)
        result["feature_policy_count"] = len(rows)
        result["retained_features"] = [
            r for r in rows
            if r.get("recommended_action", r.get("decision", "")).lower() in ("keep", "retain")
        ]
        result["dropped_features"] = [
            r for r in rows
            if r.get("recommended_action", r.get("decision", "")).lower() not in ("keep", "retain")
        ]

    return result


@app.get("/api/labels")
def get_labels():
    """Return meaningful class mappings for binary live demo and historical multiclass reports."""
    raw_map = {}
    label_path = MODELS_DIR / "label_mapping.json"
    if label_path.exists():
        with open(label_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f)

    edge_15 = {
        "0": "Backdoor", "1": "DDoS_HTTP", "2": "DDoS_ICMP", "3": "DDoS_TCP",
        "4": "DDoS_UDP", "5": "Fingerprinting", "6": "MITM", "7": "Normal",
        "8": "Password", "9": "Port_Scanning", "10": "Ransomware", "11": "SQL_injection",
        "12": "Uploading", "13": "Vulnerability_scanner", "14": "XSS",
    }
    ciciot_8 = {
        "0": "Benign", "1": "BruteForce", "2": "DDoS", "3": "DoS",
        "4": "Mirai", "5": "Recon", "6": "Spoofing", "7": "Web",
    }
    return {
        "0": "Normal",
        "1": "Attack",
        "binary": {"0": "Normal", "1": "Attack"},
        "edge_15": edge_15,
        "ciciot_8": ciciot_8,
        "raw_label_mapping": raw_map,
    }


@app.get("/api/results-explorer")
def get_results_explorer():
    """Serve verified precomputed Stage A/CICIoT evidence and both Stage B exploratory snapshots."""
    paper_dir = RESULTS_DIR / "paper"
    v2_paper = RESULTS_DIR / "stage_b_v2" / "paper"

    pareto_path = paper_dir / "pareto.csv"
    pareto_rows = []
    if pareto_path.exists():
        for r in _read_csv_as_dicts(pareto_path):
            pareto_rows.append({
                "model": r.get("model"),
                "macro_f1": _safe_float(r.get("macro_f1")),
                "latency_ms_p50": _safe_float(r.get("latency_ms_p50")),
                "latency_ms_p99": _safe_float(r.get("latency_ms_p99")),
                "latency_ms_p50_ecore": _safe_float(r.get("latency_ms_p50_ecore")),
                "throughput_rows_per_s": _safe_float(r.get("throughput_rows_per_s")),
                "size_kb": _safe_float(r.get("size_kb")),
                "pareto_optimal": str(r.get("pareto_optimal", "")).lower() == "true",
                "note": r.get("note", ""),
            })

    stage_b_v1 = _stage_b_snapshot(
        paper_dir,
        version="v1",
        label="Stage B v1 — Oct 18 (20 classes, distilled alpha=0.8, DDoS_UDP/MITM excluded)",
        ckpt_dir=RESULTS_DIR / "experiments" / "U_cnn_gru_seq_s42",
    )
    stage_b_v2 = _stage_b_snapshot(
        v2_paper,
        version="v2",
        label="Stage B v2 — Nov 3–14 (22 classes recovered, focal loss, no distillation)",
        ckpt_dir=RESULTS_DIR / "stage_b_v2" / "experiments" / "U_cnn_gru_seq_s42",
    )
    stage_b_v2["follow_ups"] = {
        "recovery_s42": _read_json(v2_paper / "recovery_experiment_s42.json"),
        "weight_s42": _read_json(v2_paper / "weight_experiment_s42.json"),
        "two_stage_head": _read_json(v2_paper / "two_stage_head.json"),
    }

    figures = []
    for source, folder in (("results", RESULTS_DIR / "figures"), ("paper", BASE_DIR / "paper" / "figures")):
        if folder.exists():
            for f in sorted(folder.glob("*.png")):
                figures.append({"source": source, "filename": f.name, "url": f"/api/figures/{source}/{f.name}"})

    return {
        "stage_a": {
            "detection_ceiling": _read_json(RESULTS_DIR / "audit" / "detection_ceiling.json"),
            "claims_check": _read_json(paper_dir / "claims_check.json"),
            "fidelity_methods": _read_json(paper_dir / "fidelity_methods.json"),
            "lime_vs_shap": _read_json(paper_dir / "lime_vs_shap.json"),
            "ferrag_replication": _read_json(paper_dir / "ferrag_replication.json"),
            "ciciot_packet_count": _read_json(paper_dir / "ciciot_packet_count.json"),
            "pareto": pareto_rows,
        },
        "stage_b": {
            "status": "Exploratory Sequence Extension (Offline Precomputed Results Only)",
            "v1": stage_b_v1,
            "v2": stage_b_v2,
            "missing_for_live_demo": [
                "data/processed_unified/edge_windows_w10.parquet (~171 MB)",
                "data/processed_ciciot_strict/ (~90 MB)",
                "results/experiments/U_xgb_unified/model.ubj (~129 MB)",
            ],
        },
        "figures": figures,
    }


@app.get("/api/figures/{source}/{filename}")
def get_figure_image(source: str, filename: str):
    """Serve pre-rendered PNG figures from results/figures or paper/figures."""
    if source == "results":
        root = RESULTS_DIR / "figures"
    elif source == "paper":
        root = BASE_DIR / "paper" / "figures"
    else:
        raise HTTPException(status_code=404, detail="Unknown figure source.")
    path = (root / filename).resolve()
    if path.parent != root.resolve() or not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(str(path), media_type="image/png")


def _demo_or_503():
    from dashboard.demo import DemoUnavailable, get_demo
    try:
        return get_demo()
    except DemoUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/api/demo/info")
def demo_info():
    """Final model used by the live demo, with its test-set metrics."""
    return _demo_or_503().info()


@app.get("/api/demo/sample")
def demo_sample(kind: str = "any"):
    """Pick a random held-out test packet: kind = attack | normal | any."""
    demo = _demo_or_503()
    sample_id = demo.random_sample(kind)
    return {"sample_id": sample_id, "actual": "ATTACK" if demo.y[sample_id] == 1 else "NORMAL"}


@app.post("/api/predict")
def predict(payload: dict):
    """Classify one held-out test packet and explain the verdict with SHAP.

    Body: {"sample_id": <int from /api/demo/sample>}
    """
    demo = _demo_or_503()
    try:
        return demo.predict(int(payload.get("sample_id", -1)))
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


# ──────────────────────────────────────────────────────────────────────────────
# Static file serving
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/api/pipeline-status")
def get_pipeline_status():
    """Live pipeline status — returns clean idle state when no training run is active."""
    status_path = BASE_DIR / "pipeline_status.json"
    if not status_path.exists():
        return JSONResponse({
            "status": "idle",
            "message": "No active training queue running. Stage A live demo and precomputed results are ready.",
        })
    with open(status_path, "r", encoding="utf-8") as f:
        return json.load(f)

@app.get("/api/logs")
def get_logs():
    """Live training logs, tailed straight from pipeline.log.

    pipeline.log is appended to by every logger created via
    src.utils.setup_logger() (preprocessing, training, explainability),
    so this reflects whatever pipeline stage is currently running,
    including per-epoch training progress.
    """
    log_path = BASE_DIR / "pipeline.log"

    if not log_path.exists():
        return {"logs": ["No training logs available yet — pipeline.log has not been created."]}

    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        log_lines = [line.strip() for line in lines if line.strip()][-60:]
    except Exception as e:
        log_lines = [f"Error reading logs: {e}"]

    return {"logs": log_lines}


@app.get("/api/training-progress")
def get_training_progress():
    """Live epoch-level progress for whichever experiment is currently training,
    written incrementally by src/training.py after every epoch."""
    progress_path = BASE_DIR / "training_progress.json"
    if not progress_path.exists():
        return JSONResponse({"status": "idle", "message": "No training in progress."})
    with open(progress_path, "r", encoding="utf-8") as f:
        return json.load(f)



@app.get("/pipeline")
def serve_pipeline():
    return FileResponse(str(STATIC_DIR / "pipeline.html"))


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
