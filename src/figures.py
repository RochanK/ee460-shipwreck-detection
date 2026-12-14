"""Figures for the report, drawn from the files in results/. Run after train.py and agent.py."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from data import FIGURES, RESULTS, load_chips, test_mask, DATA

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "font.family": "sans-serif"})
BLUE, ORANGE, GREEN, GREY = "#2166ac", "#d95f02", "#1b7837", "#8a949b"


def examples():
    table, chips = pd.read_csv(DATA / "objects.csv"), load_chips()
    rng = np.random.default_rng(8)
    big = table[(table.label == 1) & (table.length_m > 40) & (table.height_max > 2) & (table.res_m < 6)].index
    hard = table[table.hard_negative & (table.length_m > 30)].index
    fig, ax = plt.subplots(2, 6, figsize=(7.2, 2.6))
    for r, (idx, name) in enumerate([(big, "Known wrecks"), (hard, "Hard negatives")]):
        for a, i in zip(ax[r], rng.choice(idx, 6, replace=False)):
            a.imshow(chips[i, 2], cmap="gray"); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        ax[r, 0].set_ylabel(name)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.savefig(FIGURES / "examples.png"); plt.close(fig)


def pr_curves():
    s = pd.read_csv(RESULTS / "scores_test.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for name, c, ls in [("PCA anomaly (no labels)", GREY, ":"), ("Logistic regression", GREEN, "-"), ("CNN", ORANGE, "-"),
                        ("Boosted trees", BLUE, "-"), ("Boosted trees + CNN", "black", "--")]:
        p, r, _ = precision_recall_curve(s.label, s[name])
        ax.plot(r, p, color=c, ls=ls, lw=1.5, label=name)
    ax.axhline(s.label.mean(), color=GREY, lw=0.7)
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.03)); ax.legend(frameon=False, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIGURES / "pr_curves.png"); plt.close(fig)


def cnn_size():
    d = pd.read_csv(RESULTS / "cnn_size.csv"); a = d[d.augment]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(a.weights, a.train_pr_auc, "o-", color=GREY, label="training legs")
    ax.plot(a.weights, a.val_pr_auc, "o-", color=ORANGE, label="validation legs")
    n = d[~d.augment].iloc[0]
    ax.plot(n.weights, n.train_pr_auc, "x", color=GREY, ms=7); ax.plot(n.weights, n.val_pr_auc, "x", color=ORANGE, ms=7, label="no augmentation")
    ax.set_xscale("log"); ax.set(xlabel="CNN weights", ylabel="PR-AUC", ylim=(0, 1.03)); ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIGURES / "cnn_size.png"); plt.close(fig)


def learning_curves():
    d = pd.read_csv(RESULTS / "cnn_curves.csv"); d = d[d.width == 16]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for aug, style in ((True, "-"), (False, "--")):
        m = d[d.augment == aug].groupby("epoch")[["train", "val"]].mean()
        tail = "" if aug else ", no augmentation"
        ax.plot(m.index, m.train, style, color=GREY, label="training legs" + tail)
        ax.plot(m.index, m.val, style, color=ORANGE, label="validation legs" + tail)
    ax.set(xlabel="epoch", ylabel="PR-AUC", ylim=(0, 1.03), xlim=(1, 20)); ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig(FIGURES / "learning_curves.png"); plt.close(fig)


def ablation():
    d = pd.read_csv(RESULTS / "feature_ablation.csv")
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    ax.barh(d.features[::-1], d.cv_pr_auc[::-1], color=BLUE, height=0.6)
    for y, v in enumerate(d.cv_pr_auc[::-1]):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8)
    ax.set(xlabel="PR-AUC, cross validation", xlim=(0, 1))
    fig.savefig(FIGURES / "ablation.png"); plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    examples(); pr_curves(); cnn_size(); learning_curves(); ablation()
    print("saved", *sorted(f.name for f in FIGURES.glob("*.png")))
