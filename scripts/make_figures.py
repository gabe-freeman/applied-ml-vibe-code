"""Generate the project's figures from results/*.json.

Every number plotted here is read from a result file written by 02_evaluation.ipynb (which also
runs this script at the end). Nothing is hardcoded, so a figure cannot drift away from the evidence.

    python scripts/make_figures.py      ->  docs/figures/*.png
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 13,
    "axes.titlesize": 16, "axes.titleweight": "bold", "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25,
})
INK, ACCENT, MUTED, WARN = "#1f2d3d", "#2b7bba", "#9aa5b1", "#c0392b"


def load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ 1. the leak
def fig_leak():
    honest = load("e2_window_2s.json")["acc_mean"]
    leaky = load("leak_demo_random_split.json")["acc_mean"]
    chance = load("e2_window_2s.json")["chance"]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    labels = ["Random guessing", "Split by person\n(honest)", "Split by random window\n(leaky)"]
    vals = [chance, honest, leaky]
    colors = [MUTED, ACCENT, WARN]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.1%}", ha="center",
                fontsize=17, fontweight="bold", color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy on 8 exercise classes")
    ax.set_title("Same features, same model — one split decision")
    ax.annotate("", xy=(2, leaky), xytext=(2, honest),
                arrowprops=dict(arrowstyle="<->", color=WARN, lw=2))
    ax.text(2.34, (leaky + honest) / 2, f"+{(leaky - honest) * 100:.0f} points\nof pure illusion",
            color=WARN, fontsize=13, fontweight="bold", va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "01_the_leak.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 2. window sweep
def fig_windows():
    rows = [load(f"e2_window_{w}s.json") for w in (1, 2, 3)]
    x = [r["window_s"] for r in rows]
    y = [r["acc_mean"] for r in rows]
    e = [r["acc_std"] for r in rows]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.errorbar(x, y, yerr=e, marker="o", ms=11, lw=2.5, capsize=6, color=ACCENT)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 14),
                    ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.axhline(0.125, ls="--", color=MUTED)
    ax.text(3.02, 0.145, "chance", color=MUTED, fontsize=10, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)} s" for v in x])
    ax.set_xlabel("Window length (50% overlap)")
    ax.set_ylabel("Accuracy on unseen people")
    ax.set_title("Longer windows help; error bars are fold standard deviation")
    ax.set_ylim(0, 0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "02_window_length.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 3. orientation
def fig_orientation():
    pre = [("e3_baseline_no_rotation", "e3_train_upright_test_rotated", "e3_random_rotation"),
           ("e6_gravity_upright", "e6_gravity_train_upright_test_rotated", "e6_gravity_randomly_rotated"),
           ("e6_yawfree_upright", "e6_yawfree_train_upright_test_rotated", "e6_yawfree_randomly_rotated")]
    vals = [[load(f + ".json")["acc_mean"] for f in row] for row in pre]
    up, mixed, both = zip(*vals)

    groups = ["Per-axis features\n(as measured)", "Gravity-aligned", "Fully rotation-\ninvariant"]
    x = np.arange(len(groups)); w = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w, up, w, label="worn as in training", color=ACCENT)
    b2 = ax.bar(x, mixed, w, label="trained upright, tested rotated", color=WARN)
    b3 = ax.bar(x + w, both, w, label="trained and tested rotated", color=MUTED)
    ax.axhline(0.125, ls="--", color=MUTED, lw=1)
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}",
                    ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("Accuracy on unseen people")
    ax.set_title("Orientation robustness is bought with accuracy")
    ax.legend(frameon=False)
    ax.set_ylim(0, 0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "03_orientation.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 4. coverage
def fig_coverage():
    curve = load("e5_reject_curve.json")["curve"]
    curve = [c for c in curve if c["acc_on_kept"] is not None]
    cov = [c["coverage"] for c in curve]
    acc = [c["acc_on_kept"] for c in curve]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(cov, acc, marker="o", ms=7, lw=2.5, color=ACCENT)
    for c in curve:
        if c["threshold"] in (0.0, 0.5, 0.8):
            ax.annotate(f"threshold {c['threshold']:.1f}", (c["coverage"], c["acc_on_kept"]),
                        textcoords="offset points", xytext=(10, -14), fontsize=11, color=INK)
    ax.set_xlabel("Share of windows the model answers")
    ax.set_ylabel("Accuracy on the windows it answers")
    ax.set_title("It can be accurate if it is allowed to abstain")
    ax.set_xlim(0, 1.05); ax.set_ylim(0.6, 0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "04_abstention.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 5. RecoFit per class
def fig_perclass():
    d = load("recofit_perclass.json")
    rows = d["per_class"][:6] + d["per_class"][-6:]
    labels = [r["label"] for r in rows]
    vals = [r["recall"] for r in rows]
    colors = [ACCENT] * 6 + [WARN] * 6

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ypos = np.arange(len(rows))
    ax.barh(ypos, vals, color=colors)
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=11)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall (share of that exercise correctly identified)")
    ax.set_title(f"RecoFit: {d['n_classes']} classes, {d['acc']:.1%} overall on unseen people")
    ax.text(0.02, 0.02, "blue = best six   red = worst six", transform=ax.transAxes,
            fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_per_class.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 6. pipeline
def fig_pipeline():
    honest = load("e2_window_2s.json")
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3.4); ax.axis("off")

    steps = [
        ("Sensor\nacc + gyro\n25-50 Hz", ACCENT),
        (f"Windows\n{honest['n_windows']:,} x 2 s\n1 s hop", ACCENT),
        (f"Features\n{honest['n_features']} per window", ACCENT),
        ("RandomForest\nvs dummy baseline", ACCENT),
        ("Per-window\nprediction", INK),
        ("Decision layer\nvote / abstain", INK),
    ]
    w, h, y = 1.85, 1.15, 1.15
    for i, (txt, col) in enumerate(steps):
        x = 0.25 + i * 2.12
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                             linewidth=2, edgecolor=col, facecolor="white")
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=11.5, color=INK)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, y + h / 2), (x + 2.12 - 0.03, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=18, color=MUTED, lw=1.8))
    ax.text(0.25, 0.5, "Everything is evaluated with GroupKFold by person: the model never sees a test "
                       "subject's data during training.", fontsize=11, color=MUTED)
    ax.set_title("How one prediction is produced", loc="left", x=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "00_pipeline.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_pipeline(); fig_leak(); fig_windows(); fig_orientation(); fig_coverage()
    if os.path.exists(os.path.join(RES, "recofit_perclass.json")):
        fig_perclass()
    print("wrote:", sorted(os.listdir(FIG)))
