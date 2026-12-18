"""Cut per-frame features into fixed-length clips ("windows") with one label."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = {0: "Walk", 1: "Graze", 2: "Browse", 3: "Head Up", 4: "Auto-Groom", 5: "Trot", 6: "Run", 7: "Occluded"}


def make_windows(feat_dir: Path, scenes: pd.DataFrame, length: int = 16, stride: int = 8,
                 min_purity: float = 1.0) -> dict:
    """Return windows of ``length`` consecutive embedded frames.

    ``scenes`` has one row per mini-scene with columns scene, video, split.
    A window keeps its label only if at least ``min_purity`` of its frames share it.
    CLIP features (sparser) are averaged over the frames inside the window.
    """
    X, C, y, scene_ids, videos, splits = [], [], [], [], [], []
    for s in scenes.itertuples(index=False):
        z = np.load(Path(feat_dir) / f"{s.scene}.npz")
        d, lab, fid = z["dino"].astype(np.float32), z["label"], z["frame_id"]
        cfid, c = z["clip_frame_id"], z["clip"].astype(np.float32)
        for start in range(0, len(d) - length + 1, stride):
            wl = lab[start:start + length]
            vals, counts = np.unique(wl, return_counts=True)
            if counts.max() / length < min_purity:
                continue
            lo, hi = fid[start], fid[start + length - 1]
            cm = (cfid >= lo) & (cfid <= hi)
            if not cm.any():
                continue
            X.append(d[start:start + length])
            C.append(c[cm].mean(0))
            y.append(int(vals[counts.argmax()]))
            scene_ids.append(s.scene)
            videos.append(s.video)
            splits.append(s.split)
    return {"X": np.stack(X), "clip": np.stack(C), "y": np.array(y), "scene": np.array(scene_ids),
            "video": np.array(videos), "split": np.array(splits)}


def pooled(X: np.ndarray, kind: str, n_frames: int | None = None) -> np.ndarray:
    """Turn (N, T, D) clip features into one vector per clip.

    kind: "middle" (one frame), "mean", or "mean+motion" (mean, std and mean
    absolute frame-to-frame change, a cheap motion descriptor).
    ``n_frames`` subsamples T uniformly first (for the efficiency study).
    """
    if n_frames is not None and n_frames < X.shape[1]:
        idx = np.round(np.linspace(0, X.shape[1] - 1, n_frames)).astype(int)
        X = X[:, idx]
    if kind == "middle":
        return X[:, X.shape[1] // 2]
    if kind == "mean":
        return X.mean(1)
    if kind == "mean+motion":
        motion = np.abs(np.diff(X, axis=1)).mean(1) if X.shape[1] > 1 else np.zeros_like(X[:, 0])
        return np.concatenate([X.mean(1), X.std(1), motion], 1)
    raise ValueError(kind)
