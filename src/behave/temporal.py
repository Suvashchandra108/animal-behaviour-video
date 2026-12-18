"""A tiny temporal convolutional network over frozen per-frame features.

Input: (N, T, D) DINOv2 features of T consecutive frames. Two 1D convolutions
over time let the model see *changes* between frames (legs moving, head
lowering), which a single frame or a plain average cannot. ~100k parameters,
trains in about a minute on a CPU.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class TemporalConv(torch.nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.inp = torch.nn.Linear(d_in, hidden)
        self.c1 = torch.nn.Conv1d(hidden, hidden, 3, padding=1)
        self.c2 = torch.nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2)
        self.drop = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x: (N, T, D)
        h = self.drop(F.gelu(self.inp(F.normalize(x, dim=-1))))  # (N, T, H)
        h = h.transpose(1, 2)                                    # (N, H, T)
        h = h + F.gelu(self.c1(h))
        h = h + F.gelu(self.c2(h))
        pooled = torch.cat([h.mean(-1), h.amax(-1)], 1)
        return self.out(self.drop(pooled))


def train_temporal(X: np.ndarray, y: np.ndarray, Xval: np.ndarray, yval: np.ndarray, classes: np.ndarray,
                   epochs: int = 40, lr: float = 2e-3, seed: int = 0) -> TemporalConv:
    """Class-balanced training with early stopping on validation macro-F1."""
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[v] for v in y])
    xt = torch.from_numpy(X).float()
    counts = np.bincount(yt.numpy(), minlength=len(classes)).astype(float)
    w = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(classes)).float()
    net = TemporalConv(X.shape[-1], len(classes))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    g = torch.Generator().manual_seed(seed)
    best, best_state = -1.0, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 128):
            b = perm[i:i + 128]
            # temporal jitter: random time reversal is NOT used (walking backwards is not walking)
            loss = F.cross_entropy(net(xt[b]), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred = predict(net, Xval, classes)
        f1 = f1_score(yval, pred, average="macro")
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.eval()


@torch.no_grad()
def predict(net: TemporalConv, X: np.ndarray, classes: np.ndarray) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), 512):
        out.append(net(torch.from_numpy(X[i:i + 512]).float()).argmax(1).numpy())
    return np.asarray(classes)[np.concatenate(out)]
