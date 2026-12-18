"""Behaviour recognition experiments on KABR giraffe mini-scenes.

1. Protocol: train on training videos, test on *new videos* (official split), vs a
   leaky random split of clips that mixes clips of the same video.
2. Models: one frame, clip average, average + motion, temporal ConvNet.
3. Zero-shot CLIP from class names vs from behaviour descriptions.
4. Efficiency: accuracy vs number of frames looked at per clip.

    python scripts/evaluate.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from behave.temporal import predict, train_temporal  # noqa: E402
from behave.windows import CLASSES, make_windows, pooled  # noqa: E402

DATA, OUT = Path("data"), Path("results")
DESCRIPTIONS = {
    "Walk": "a giraffe walking slowly, moving its long legs one after another",
    "Browse": "a giraffe eating leaves from the top of a tree or bush",
    "Head Up": "a giraffe standing still with its neck upright and head raised, looking around",
    "Run": "a giraffe galloping fast with long strides, all legs off the ground",
}
NAMES = {"Walk": "walking", "Browse": "browsing", "Head Up": "head up", "Run": "running"}
TEMPLATES = ["an aerial drone photo of {}.", "a drone video frame of {}.", "{}."]


def l2n(x):
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def scores(y, pred):
    labels = sorted(set(y))
    per_class = f1_score(y, pred, average=None, labels=labels).round(3).tolist()
    return {"macro_f1": float(f1_score(y, pred, average="macro")),
            "bal_acc": float(balanced_accuracy_score(y, pred)),
            "per_class_f1": dict(zip(map(str, labels), per_class))}


def boot_ci(y, pred, groups, n=200, seed=0):
    """95% CI of macro-F1 resampling whole videos."""
    rng = np.random.default_rng(seed)
    g = np.unique(groups)
    idx = {k: np.flatnonzero(groups == k) for k in g}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.choice(g, len(g))])
        vals.append(f1_score(y[pick], pred[pick], average="macro"))
    return np.percentile(vals, [2.5, 97.5]).round(3).tolist()


def logreg(xtr, ytr, c=1.0):
    return LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(l2n(xtr), ytr)


def main() -> None:
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    frames = pd.read_csv(DATA / "frames.csv")
    scenes = frames.groupby("scene").agg(video=("video", "first"), split=("split", "first")).reset_index()
    scenes = scenes[[(DATA / "feats" / f"{s}.npz").exists() for s in scenes.scene]]
    w = make_windows(DATA / "feats", scenes)
    y = np.array([CLASSES[v] for v in w["y"]])
    tr, te = w["split"] == "train", w["split"] == "val"
    classes = np.array(sorted(set(y[tr])))
    print("windows", {k: int(v) for k, v in zip(*np.unique(y[tr], return_counts=True))}, "test",
          {k: int(v) for k, v in zip(*np.unique(y[te], return_counts=True))}, flush=True)

    # hold out 20% of TRAINING videos for early stopping of the temporal model
    rng = np.random.default_rng(0)
    tv = np.unique(w["video"][tr])
    val_videos = set(rng.choice(tv, max(1, len(tv) // 5), replace=False))
    inner_val = tr & np.isin(w["video"], list(val_videos))
    inner_tr = tr & ~inner_val

    rows, preds = [], {"y_true": y[te], "video": w["video"][te]}

    def add(protocol, model, pred, m, seconds=None, n_frames=None):
        r = {"protocol": protocol, "model": model, **scores(y[m], pred), "n": int(m.sum()),
             "ci95": boot_ci(y[m], pred, w["video"][m]), "train_seconds": seconds, "n_frames": n_frames}
        rows.append(r)
        if protocol == "new videos":
            preds[model] = pred
        print(f"{protocol:22s} {model:32s} F1={r['macro_f1']:.3f} bal={r['bal_acc']:.3f} {r['per_class_f1']}",
              flush=True)

    a, b = tr, te
    for kind in ("middle", "mean", "mean+motion"):
        t0 = time.time()
        clf = logreg(pooled(w["X"][a], kind), y[a])
        add("new videos", f"linear: {kind}", clf.predict(l2n(pooled(w["X"][b], kind))), b, time.time() - t0)
    t0 = time.time()
    net = train_temporal(w["X"][inner_tr], y[inner_tr], w["X"][inner_val], y[inner_val], classes)
    add("new videos", "temporal ConvNet", predict(net, w["X"][b], classes), b, time.time() - t0)
    clf = logreg(w["clip"][a], y[a])
    add("new videos", "linear: CLIP (frame average)", clf.predict(l2n(w["clip"][b])), b)

    # Improvement attempts. Every choice is made on held-out TRAINING videos, never on the test videos.
    # (1) fuse DINOv2 posture+motion with CLIP appearance; pick C on the inner validation videos
    fused = np.concatenate([l2n(pooled(w["X"], "mean+motion")), l2n(w["clip"])], 1)
    best_c = max((0.1, 0.3, 1.0, 3.0, 10.0), key=lambda c: f1_score(
        y[inner_val], logreg(fused[inner_tr], y[inner_tr], c).predict(l2n(fused[inner_val])), average="macro"))
    clf = logreg(fused[a], y[a], best_c)
    add("new videos", f"fusion: DINOv2 motion + CLIP (C={best_c:g})", clf.predict(l2n(fused[b])), b)
    # (2) smooth predictions over neighbouring windows of the same mini-scene (behaviour persists)
    clf = logreg(pooled(w["X"][a], "mean+motion"), y[a])
    prob = clf.predict_proba(l2n(pooled(w["X"][b], "mean+motion")))
    sm, scn = prob.copy(), w["scene"][b]
    for s_ in np.unique(scn):
        i = np.flatnonzero(scn == s_)
        for k, j in enumerate(i):
            sm[j] = prob[i[max(0, k - 2):k + 3]].mean(0)
    add("new videos", "tried: mean+motion + smoothing over 5 windows", clf.classes_[sm.argmax(1)], b)
    # (3) label-free per-video centring of frame embeddings (removes each video's average look)
    Xc = w["X"].copy()
    for v in np.unique(w["video"]):
        m = w["video"] == v
        Xc[m] -= Xc[m].mean((0, 1), keepdims=True)
    clf = logreg(pooled(Xc[a], "mean+motion"), y[a])
    add("new videos", "tried: mean+motion + per-video centring", clf.predict(l2n(pooled(Xc[b], "mean+motion"))), b)

    # leakage: same pool of clips, same model, split by video vs split at random (5 seeds each).
    # Neighbouring windows overlap by 8 frames, so a random split puts near-copies in train and test.
    leak = []
    for seed in range(5):
        r = np.random.default_rng(seed)
        vids = np.unique(w["video"])
        test_v = set(r.choice(vids, max(1, len(vids) // 5), replace=False))
        by_video = np.isin(w["video"], list(test_v))
        at_random = np.zeros(len(y), bool)
        at_random[r.permutation(len(y))[: by_video.sum()]] = True
        for name, m in {"split by video": by_video, "split at random (leaky)": at_random}.items():
            if m.sum() == 0 or m.all():
                continue
            present = sorted(set(y[m]))      # rare classes (Run) can be missing from a random 20% of videos
            for kind in ("middle", "mean+motion"):
                clf = logreg(pooled(w["X"][~m], kind), y[~m])
                p = clf.predict(l2n(pooled(w["X"][m], kind)))
                leak.append({"seed": seed, "split": name, "model": f"linear: {kind}",
                             "macro_f1": float(f1_score(y[m], p, average="macro", labels=present)),
                             "bal_acc": float(balanced_accuracy_score(y[m], p))})
    leak = pd.DataFrame(leak)
    leak.to_csv(OUT / "leakage.csv", index=False)
    print(leak.groupby(["split", "model"])[["macro_f1", "bal_acc"]].agg(["mean", "std"]).round(3), flush=True)

    # zero-shot CLIP
    from behave.features import Encoder
    enc = Encoder("clip_b16")
    for name, texts in {"zero-shot CLIP: class names": {c: f"a giraffe {NAMES[c]}" for c in classes},
                        "zero-shot CLIP: behaviour descriptions": {c: DESCRIPTIONS[c] for c in classes}}.items():
        t = np.stack([l2n(enc.texts([tpl.format(texts[c]) for tpl in TEMPLATES])).mean(0) for c in classes])
        pred = classes[(l2n(w["clip"][te]) @ l2n(t).T).argmax(1)]
        add("new videos", name, pred, te)

    # efficiency: how many frames per clip are needed?
    eff = []
    for nf in (1, 2, 4, 8, 16):
        clf = logreg(pooled(w["X"][tr], "mean+motion", nf), y[tr])
        p = clf.predict(l2n(pooled(w["X"][te], "mean+motion", nf)))
        eff.append({"n_frames": nf, **{k: v for k, v in scores(y[te], p).items() if k != "per_class_f1"}})
        print("frames", nf, eff[-1], flush=True)

    np.savez(OUT / "test_predictions.npz", **{k.replace(":", "").replace(" ", "_"): v for k, v in preds.items()})
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(eff).to_csv(OUT / "efficiency.csv", index=False)
    (OUT / "data_summary.json").write_text(json.dumps({
        "windows_train": int(tr.sum()), "windows_test": int(te.sum()),
        "videos_train": int(len(np.unique(w["video"][tr]))), "videos_test": int(len(np.unique(w["video"][te]))),
        "class_counts_train": {k: int(v) for k, v in zip(*np.unique(y[tr], return_counts=True))},
        "class_counts_test": {k: int(v) for k, v in zip(*np.unique(y[te], return_counts=True))},
    }, indent=1))


if __name__ == "__main__":
    main()
