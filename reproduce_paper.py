"""
reproduce_paper.py

One command that regenerates every number, table and figure of the paper from the
committed pipeline, in dependency order, through run_queue.py (keeps Windows awake).

Prerequisites (one-off, not repeated here because they take hours):
  python download_dataset.py                                            # Edge-IIoTset raw CSV
  python run_clean_baselines.py --policy strict_no_mqtt --stage binary  # data/processed + N01/N02
  python run_tune_cnn_gru.py && python run_final_studies.py             # F_*, A_*, SHAP fidelity, edge
  python run_clean_baselines.py --policy strict --study losses          # L_* (attack types)
  python run_ciciot.py --policy strict                                  # CS01-CS05
The steps below check that data/processed/ matches the final model before using it.

Usage:
    python reproduce_paper.py            # all experiments, then figures and numbers
    python reproduce_paper.py --paper    # only figures + paper/numbers.tex from existing results
"""
import subprocess
import sys

EXPERIMENTS = [
    "experiments/b5_fidelity_methods.py",          # ~2 h on an RTX 4060 (33 retrains)
    "experiments/b2_fidelity_zero_vs_retrain.py",  # needs B5
    "experiments/b6_shap_stability.py",
    "experiments/b7_lime_vs_shap.py",              # needs B5 for the comparison rows
    "experiments/b9_event_level.py",
    "experiments/b11_adversarial.py",
    "experiments/b8_perclass_mean_sd.py",
    "experiments/b1_ferrag_replication.py",
    "experiments/b3_munilla_style.py",
    "experiments/b4_unsw_audit.py",                # downloads UNSW-NB15 via kagglehub
    "experiments/b10_pareto.py",                   # CPU latency: run on an idle machine
    "experiments/verify_claims.py",
]
PAPER = ["make_figures.py", "paper/make_paper_figures.py", "paper/build_numbers.py"]


def main():
    steps = PAPER if "--paper" in sys.argv else EXPERIMENTS + PAPER
    cmd = [sys.executable, "run_queue.py", "--keep-going", *steps]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
