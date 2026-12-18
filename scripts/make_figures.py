"""Draw the README figures from results/*.csv.

    python scripts/make_figures.py
"""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R, F = Path("results"), Path("figures")
INK, MUTED, ACCENT, GREY = "#1f2937", "#6b7280", "#2563eb", "#cbd5e1"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)


def models(df):
    d = df[df.protocol == "new videos"].copy()
    lo, hi = zip(*[ast.literal_eval(c) for c in d.ci95])
    d["lo"], d["hi"] = lo, hi
    d = d.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(d) + 1))
    best = d.macro_f1.max()
    colors = [ACCENT if v == best else GREY for v in d.macro_f1]
    ax.barh(d.model, d.macro_f1, color=colors)
    err = np.clip([d.macro_f1 - d.lo, d.hi - d.macro_f1], 0, None)
    ax.errorbar(d.macro_f1, d.model, xerr=err, fmt="none", ecolor=MUTED, capsize=3)
    for i, (v, h) in enumerate(zip(d.macro_f1, d.hi)):
        ax.text(max(v, h) + 0.015, i, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.set_xlabel("macro-F1 on new videos (95% CI over videos)")
    ax.set_xlim(0, 1)
    ax.set_title("Giraffe behaviour on videos never seen in training", loc="left", color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(F / "models.png", dpi=150)


def leakage(df):
    g = df.groupby(["model", "split"]).macro_f1.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ms = sorted(g.model.unique())
    x = np.arange(len(ms))
    for j, (split, c) in enumerate([("split by video", ACCENT), ("split at random (leaky)", GREY)]):
        s = g[g.split == split].set_index("model").loc[ms]
        ax.bar(x + (j - 0.5) * 0.38, s["mean"], 0.38, yerr=s["std"], color=c, label=split, capsize=3)
        for xi, v, sd in zip(x, s["mean"], s["std"]):
            ax.text(xi + (j - 0.5) * 0.38, v + sd + 0.03, f"{v:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, ms)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1 (mean of 5 splits)")
    ax.set_title("Random clip splits overstate accuracy", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    style(ax)
    fig.tight_layout()
    fig.savefig(F / "leakage.png", dpi=150)


def efficiency(df):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(df.n_frames, df.macro_f1, "o-", color=ACCENT)
    for x, v in zip(df.n_frames, df.macro_f1):
        ax.text(x, v + 0.006, f"{v:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(df.n_frames, df.n_frames)
    ax.set_ylim(df.macro_f1.min() - 0.02, df.macro_f1.max() + 0.03)
    ax.set_xlabel("frames embedded per clip (log scale)")
    ax.set_ylabel("macro-F1, new videos")
    ax.set_title("How many frames do we need to look at?", loc="left", color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(F / "efficiency.png", dpi=150)


def confusion(preds, key):
    y, p = preds["y_true"], preds[key]
    labels = sorted(set(y))
    cm = confusion_matrix(y, p, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Best model on new videos (rows sum to 1)", loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(F / "confusion.png", dpi=150)


def paired_differences(preds, pairs, n=1000, seed=0):
    """Video bootstrap of the macro-F1 DIFFERENCE between two models on the same clips."""
    from sklearn.metrics import f1_score
    y, vid = preds["y_true"], preds["video"]
    rng = np.random.default_rng(seed)
    vids = np.unique(vid)
    idx = {v: np.flatnonzero(vid == v) for v in vids}
    rows = []
    for a, b in pairs:
        diffs = []
        for _ in range(n):
            i = np.concatenate([idx[v] for v in rng.choice(vids, len(vids))])
            diffs.append(f1_score(y[i], preds[a][i], average="macro") - f1_score(y[i], preds[b][i], average="macro"))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"better": a, "than": b, "diff": f1_score(y, preds[a], average="macro")
                     - f1_score(y, preds[b], average="macro"), "ci_lo": lo, "ci_hi": hi,
                     "share_of_resamples_better": float(np.mean(np.array(diffs) > 0))})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(R / "paired_differences.csv", index=False)
    print(out.to_string())


def main():
    F.mkdir(exist_ok=True)
    res = pd.read_csv(R / "results.csv")
    models(res)
    leakage(pd.read_csv(R / "leakage.csv"))
    efficiency(pd.read_csv(R / "efficiency.csv"))
    preds = dict(np.load(R / "test_predictions.npz", allow_pickle=True))
    fusion = next(k for k in preds if k.startswith("fusion"))
    paired_differences(preds, [("linear_mean+motion", "linear_middle"), ("linear_mean+motion", "linear_mean"),
                               (fusion, "linear_mean+motion"), ("linear_mean+motion", "temporal_ConvNet")])
    confusion(preds, next(k for k in preds if k.startswith("fusion")))


if __name__ == "__main__":
    main()
