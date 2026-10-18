"""
paper/make_unified_figures.py

Figures for the final unified CNN-GRU, built only from results/paper/*.json:
  unified_scores    previous best vs the final CNN-GRU (mean +- SD over 3 seeds) vs the unified XGBoost
  unified_shap      what the CNN-GRU looks at: top Edge-IIoTset packet fields, attribution per
                    packet position in the window, top CICIoT2023 features
Output: paper/figures/unified_*.pdf/.png

Usage:
    python paper/make_unified_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_paper_figures import AQUA, BLUE, INK2, MUTED, ONE_COL, ORANGE, TWO_COL, save

RES = Path(__file__).resolve().parents[1] / "results" / "paper"


def load(name):
    path = RES / f"{name}.json"
    return json.load(open(path, encoding="utf-8")) if path.exists() else None


def fig_scores():
    cnn, xgbm = load("unified_cnn_gru"), load("unified_model")
    if cnn is None or xgbm is None:
        print("  skip unified_scores (results missing)")
        return
    prev = xgbm["previous_best"]
    s, xs = cnn["summary"], xgbm["unified_xgboost_summary"]
    rows = [
        ("Edge-IIoTset\nattack vs normal", prev["Edge-IIoTset (single packets)"]["binary_macro_f1"]["CNN-GRU"],
         s["Edge-IIoTset"]["binary_macro_f1"], xs["Edge-IIoTset"]["binary_macro_f1"]),
        ("Edge-IIoTset\nattack type", prev["Edge-IIoTset (single packets)"]["attack_type_15_macro_f1"]["CNN-GRU"],
         s["Edge-IIoTset"]["fine_macro_f1"], xs["Edge-IIoTset"]["fine_macro_f1"]),
        ("CICIoT2023\nattack vs normal", prev["CICIoT2023"]["binary_macro_f1"]["CNN-GRU"],
         s["CICIoT2023"]["binary_macro_f1"], xs["CICIoT2023"]["binary_macro_f1"]),
        ("CICIoT2023\nattack category", prev["CICIoT2023"]["category_8_macro_f1"]["CNN-GRU"],
         s["CICIoT2023"]["fine_macro_f1"], xs["CICIoT2023"]["fine_macro_f1"]),
    ]
    fig, ax = plt.subplots(figsize=(TWO_COL, 2.6))
    y = np.arange(len(rows))[::-1]
    h = 0.26
    before = [r[1] for r in rows]
    final_mean = [r[2]["mean"] for r in rows]
    final_sd = [r[2]["sd"] for r in rows]
    xgb_v = [r[3] for r in rows]
    b1 = ax.barh(y + h, before, h, color=MUTED, label="Our CNN-GRU before (separate datasets, single packets)")
    b2 = ax.barh(y, final_mean, h, xerr=final_sd, color=BLUE, error_kw={"lw": 0.8, "capsize": 2},
                 label="Final unified CNN-GRU (one model, mean of 3 seeds)")
    b3 = ax.barh(y - h, xgb_v, h, color=ORANGE, hatch="///", edgecolor="white", linewidth=0,
                 label="Unified XGBoost (reference)")
    for bars, vals in ((b1, before), (b2, final_mean), (b3, xgb_v)):
        for b, v in zip(bars, vals):
            ax.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=6.3)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("Test Macro-F1")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.3)
    ax.set_title("One CNN-GRU for both datasets: scores before and after")
    fig.tight_layout()
    save(fig, "unified_scores")


def fig_shap():
    cnn = load("unified_cnn_gru")
    if cnn is None or not cnn.get("explanation"):
        print("  skip unified_shap (results missing)")
        return
    e, c = cnn["explanation"]["Edge-IIoTset"], cnn["explanation"]["CICIoT2023"]
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.4), gridspec_kw={"width_ratios": [1.15, 0.8, 1.15]})
    top = e["top_packet_fields"][:8][::-1]
    axes[0].barh([t["feature"] for t in top], [t["mean_abs_shap"] for t in top], color=BLUE, height=0.6)
    axes[0].set_title("(a) Edge-IIoTset: packet fields")
    axes[0].set_xlabel("mean |SHAP| (summed over packets)")
    steps = e["per_time_step"]
    axes[1].bar(np.arange(1, len(steps) + 1), steps, color=AQUA, width=0.7)
    axes[1].set_ylim(0, max(steps) * 1.15)
    axes[1].set_title("(b) Which packet in the window")
    axes[1].set_xlabel("packet position (1 = oldest)")
    axes[1].set_xticks(np.arange(1, len(steps) + 1))
    topc = c["top_features"][:8][::-1]
    axes[2].barh([t["feature"] for t in topc], [t["mean_abs_shap"] for t in topc], color=ORANGE, height=0.6)
    axes[2].set_title("(c) CICIoT2023: flow features")
    axes[2].set_xlabel("mean |SHAP|")
    for ax in (axes[0], axes[2]):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    save(fig, "unified_shap")


def main():
    for fn in (fig_scores, fig_shap):
        print(fn.__name__)
        fn()


if __name__ == "__main__":
    main()
