import numpy as np
import pandas as pd
import torch

from behave.temporal import TemporalConv, predict, train_temporal
from behave.windows import make_windows, pooled


def _fake_scene(path, labels, d=8):
    n = len(labels)
    fid = np.arange(n) * 2
    np.savez(path, frame_id=fid, label=np.array(labels), dino=np.random.rand(n, d).astype(np.float16),
             clip_frame_id=fid[::4], clip=np.random.rand(len(fid[::4]), 4).astype(np.float16))


def test_windows_keep_only_pure_clips(tmp_path):
    _fake_scene(tmp_path / "a.npz", [0] * 16 + [2] * 8 + [0] * 8)
    scenes = pd.DataFrame({"scene": ["a"], "video": ["v1"], "split": ["train"]})
    w = make_windows(tmp_path, scenes, length=16, stride=8, min_purity=1.0)
    assert w["X"].shape == (1, 16, 8)            # only the first window is single-label
    assert w["y"].tolist() == [0]
    w2 = make_windows(tmp_path, scenes, length=16, stride=8, min_purity=0.5)
    assert len(w2["y"]) == 3                     # majority label allowed


def test_pooled_shapes_and_motion():
    X = np.zeros((2, 16, 4), dtype=np.float32)
    X[1, ::2] = 1.0                              # clip 1 flickers, clip 0 is static
    assert pooled(X, "middle").shape == (2, 4)
    assert pooled(X, "mean", n_frames=4).shape == (2, 4)
    pm = pooled(X, "mean+motion")
    assert pm.shape == (2, 12)
    assert pm[0, 8:].sum() == 0 and pm[1, 8:].min() > 0.9


def test_temporal_conv_learns_motion_only_signal():
    # Same frames, different order: only a temporal model can separate them.
    rng = np.random.default_rng(0)
    base = rng.normal(size=(200, 1, 16)).astype(np.float32)
    steady = np.repeat(base, 16, 1)
    alternating = steady.copy()
    alternating[:, ::2] *= -1
    X = np.concatenate([steady, alternating])
    y = np.array([0] * 200 + [1] * 200)
    net = train_temporal(X, y, X, y, np.array([0, 1]), epochs=15)
    assert (predict(net, X, np.array([0, 1])) == y).mean() > 0.9
    assert TemporalConv(16, 3)(torch.zeros(2, 5, 16)).shape == (2, 3)
