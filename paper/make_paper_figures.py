"""
paper/make_paper_figures.py

Paper figures, built only from results/paper/*.json (no number typed by hand).
Vector PDF + 300 dpi PNG in paper/figures/, sized for IEEE columns (3.5 in / 7.16 in).
Print rules: identity never by colour alone (marker shape, line style, direct labels),
readable in greyscale. A figure whose result file is missing is skipped with a note.

Usage:
    python paper/make_paper_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "paper"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical slots (light): blue, orange, aqua; neutral ink for controls.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8c8b86", "#e4e3df"
ONE_COL, TWO_COL = 3.5, 7.16

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold",
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4,
})


def load(name):
    path = RES / f"{name}.json"
    if not path.exists():
        print(f"  skip: {path.relative_to(ROOT)} not found")
        return None
    return json.load(open(path, encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote paper/figures/{name}.pdf/.png")


def short(feature):
    return feature.split("__", 1)[-1]


def fig_fidelity():
    b5 = load("fidelity_methods")
    if b5 is None:
        return
    b2 = load("fidelity_zero_vs_retrain")
    fig, axes = plt.subplots(1, 2 if b2 else 1, figsize=(TWO_COL if b2 else ONE_COL, 2.7 if b2 else 2.3),
                             gridspec_kw={"width_ratios": [1.15, 1]} if b2 else None)
    ax = axes[0] if b2 else axes
    rng = np.random.default_rng(0)
    rows = [("Random sets\n(all features, n=%d)" % len(b5["random"]["draws"]), b5["random"]["draws"], "o"),
            ("Random sets\n(numeric fields, n=%d)" % len(b5["random_numeric"]["draws"]),
             b5["random_numeric"]["draws"], "s")]
    explainers = [("XGBoost gain", "xgb_gain"), ("Permutation", "permutation"), ("SHAP", "shap")]
    labels = [r[0] for r in rows] + [e[0] for e in explainers]
    for i, (_, draws, marker) in enumerate(rows):
        d = np.array([r["drop"] for r in draws])
        ax.scatter(d, i + rng.uniform(-0.18, 0.18, len(d)), s=14, marker=marker, facecolors="none",
                   edgecolors=MUTED, linewidths=0.9, zorder=3)
        ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color=INK2, lw=1.2, zorder=4)
    for j, (_, key) in enumerate(explainers):
        d = b5["explainers"][key]["drop"]
        y = len(rows) + j
        ax.scatter([d], [y], s=42, marker="D", color=BLUE, edgecolors="white", linewidths=1.2, zorder=5)
        ax.annotate(f"{d:.3f}", (d, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Macro-F1 drop after retraining without 5 features")
    ax.set_title("(a) Retraining test" if b2 else "Retraining fidelity test")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=min(-0.005, ax.get_xlim()[0]))

    if b2:
        ax = axes[1]
        sets = b2["sets"]
        groups = [("random", "Random sets, all features", "o", MUTED, "none"),
                  ("randnum", "Random sets, numeric fields", "s", MUTED, "none"),
                  ("explainer", "Explainer top-5, zeroed to mean", "D", BLUE, BLUE)]
        for prefix, label, marker, edge, face in groups:
            keys = [k for k in sets if (k.startswith(prefix) if prefix != "explainer" else
                                        not k.startswith("rand"))]
            if prefix == "random":
                keys = [k for k in keys if not k.startswith("randnum")]
            x = [sets[k]["retrain_drop"] for k in keys]
            y = [sets[k]["zero_mean_drop"] for k in keys]
            ax.scatter(x, y, s=16 if face == "none" else 30, marker=marker, facecolors=face, edgecolors=edge,
                       linewidths=0.9, label=label, zorder=4)
            if prefix == "explainer":
                for k, xi, yi in zip(keys, x, y):
                    left = k == "shap"  # SHAP and permutation sit close together: label them on opposite sides
                    ax.annotate({"shap": "SHAP", "permutation": "Perm.", "xgb_gain": "XGB gain"}.get(k, k),
                                (xi, yi), xytext=(-7, 0) if left else (5, -9), textcoords="offset points",
                                fontsize=6.5, ha="right" if left else "left", va="center" if left else "baseline")
                y_min = [sets[k]["zero_min_drop"] for k in keys]
                ax.scatter(x, y_min, s=30, marker="D", facecolors="none", edgecolors=BLUE, linewidths=1.1,
                           label="Explainer top-5, zeroed to min", zorder=4)
                for xi, y0, y1 in zip(x, y, y_min):
                    ax.plot([xi, xi], [y0, y1], color=BLUE, lw=0.6, alpha=0.5, zorder=3)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], ls="--", color=INK2, lw=0.8, zorder=2)
        ax.annotate("equal drop", (lim * 0.9, lim * 0.9), fontsize=6.5, color=INK2, ha="right",
                    xytext=(-6, 2), textcoords="offset points")
        ax.set_xlabel("Macro-F1 drop, retraining")
        ax.set_ylabel("Macro-F1 drop, zeroed at inference")
        ax.set_title("(b) Zeroing vs retraining")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fidelity_methods")


def fig_pareto():
    path = RES / "pareto.csv"
    if not path.exists():
        print("  skip: results/paper/pareto.csv not found")
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.5))
    # Label placement per model (offset in points, alignment); FP16 shares the FP32 point and label.
    place = {"Logistic regression": ((5, -3), "left", "top"), "Decision tree": ((2, 6), "left", "bottom"),
             "LightGBM": ((0, -7), "center", "top"), "XGBoost": ((6, 0), "left", "center"),
             "MLP": ((6, -2), "left", "top"), "CNN-GRU FP32": ((0, -8), "center", "top")}
    for r in df.itertuples():
        on = bool(r.pareto_optimal)
        ax.scatter(r.latency_ms_p50, r.macro_f1, s=34, marker="o" if on else "s", zorder=4,
                   facecolors=BLUE if on else "none", edgecolors=BLUE if on else INK2, linewidths=1.0)
        if r.model not in place:
            continue
        label = f"{r.model}\n{r.size_kb:,.0f} KB"
        if r.model == "CNN-GRU FP32":
            fp16 = df[df["model"] == "CNN-GRU FP16 weights"]
            if len(fp16):
                label = f"CNN-GRU FP32 / FP16\n{r.size_kb:,.0f} / {fp16['size_kb'].iloc[0]:,.0f} KB"
        offset, ha, va = place[r.model]
        ax.annotate(label, (r.latency_ms_p50, r.macro_f1), xytext=offset, textcoords="offset points",
                    fontsize=6, ha=ha, va=va, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Latency per packet, 1 CPU thread (ms, median, log scale)")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("Accuracy vs latency (filled: Pareto-optimal)")
    pad = (df["macro_f1"].max() - df["macro_f1"].min()) * 0.25 + 0.005
    ax.set_ylim(df["macro_f1"].min() - pad, df["macro_f1"].max() + pad)
    ax.set_xlim(df["latency_ms_p50"].min() / 1.8, df["latency_ms_p50"].max() * 3)
    fig.tight_layout()
    save(fig, "pareto")


def fig_adversarial():
    adv = load("adversarial")
    if adv is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.3), sharey=True)
    styles = {"CNN-GRU": (BLUE, "o"), "MLP": (ORANGE, "s")}
    for ax, mask, title in zip(axes, ("all", "continuous"),
                               ("(a) All 51 inputs may change (upper bound)", "(b) Only continuous fields change")):
        for model, (color, marker) in styles.items():
            for method, ls in (("fgsm", "-"), ("pgd", "--")):
                curve = adv["models"][model][f"{method}_{mask}"]
                eps = [r["eps"] for r in curve]
                ax.plot(eps, [r["macro_f1"] for r in curve], ls=ls, color=color, marker=marker, ms=3.5,
                        label=f"{model} {method.upper()}")
        if mask == "all":
            curve = adv["models"]["CNN-GRU"]["pgd_all"]
            ax.plot([r["eps"] for r in curve], [r["xgboost_transfer"]["macro_f1"] for r in curve], ls=":",
                    color=AQUA, marker="^", ms=3.5, label="XGBoost on CNN-GRU PGD inputs")
            last = curve[-1]
            ax.annotate("XGBoost (transfer)", (last["eps"], last["xgboost_transfer"]["macro_f1"]), xytext=(-4, 6),
                        textcoords="offset points", ha="right", fontsize=6.5, color=INK)
        ax.set_title(title)
        ax.set_xlabel("epsilon (L-inf, in training standard deviations)")
    axes[0].set_ylabel("Test Macro-F1 (20k-row sample)")
    axes[1].legend(loc="lower left", ncol=1)
    fig.tight_layout()
    save(fig, "adversarial")


def fig_label_noise():
    ln = load("label_noise")
    if ln is None:
        return
    df = pd.DataFrame(ln["by_type"]).T
    df = df[df["test_attack_rows"] > 0].sort_values("hidden_share_of_type")
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.8))
    bars = ax.barh(df.index.str.replace("_", " "), df["hidden_share_of_type"] * 100, color=BLUE, height=0.62)
    for b, (_, r) in zip(bars, df.iterrows()):
        ax.annotate(f"{r['hidden_share_of_type']:.0%} ({int(r['hidden']):,})", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.3)
    ax.set_xlabel("Test attack packets indistinguishable from Normal (%)")
    ax.set_title(f"Hidden attacks by type ({ln['hidden_attacks']:,} of {ln['test_attacks']:,})")
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "label_noise")


def main():
    for fn in (fig_fidelity, fig_pareto, fig_adversarial, fig_label_noise):
        print(fn.__name__)
        fn()


if __name__ == "__main__":
    main()
