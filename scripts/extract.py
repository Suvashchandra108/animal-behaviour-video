"""Embed KABR giraffe mini-scene frames with frozen encoders, resumably.

KABR (Kholiavchenko et al., WACV-W 2024) provides drone "mini-scenes": 400x300
crops that follow one animal, with a behaviour label for every frame.

* DINOv2 ViT-S/14: every 2nd frame (used for all trained models),
* CLIP ViT-B/16: every 8th frame (used for zero-shot recognition from text).

One ``.npz`` per mini-scene is written to ``data/feats/``, so an interrupted run
continues where it stopped.

    python scripts/extract.py --zip giraffes.zip --ann-dir KABR/annotation
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from behave.features import Encoder  # noqa: E402

DINO_STRIDE, CLIP_STRIDE = 2, 8


def load_annotations(ann_dir: Path, prefix: str = "G") -> pd.DataFrame:
    parts = []
    for split, name in (("train", "train.csv"), ("val", "val.csv")):
        d = pd.read_csv(ann_dir / name, sep=" ")
        d = d[d.original_vido_id.str.startswith(prefix)].copy()
        d["split"] = split
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).rename(columns={"original_vido_id": "scene", "labels": "label"})
    d["video"] = d.scene.str.split(".").str[0]
    return d[["scene", "video", "frame_id", "path", "label", "split"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--ann-dir", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out)
    (out / "feats").mkdir(parents=True, exist_ok=True)
    ann = load_annotations(Path(args.ann_dir))
    ann.to_csv(out / "frames.csv", index=False)
    dino, clip = Encoder("dinov2_s"), Encoder("clip_b16")
    zf = zipfile.ZipFile(args.zip)
    scenes = sorted(ann.scene.unique())
    t0 = time.time()
    for i, scene in enumerate(scenes):
        f = out / "feats" / f"{scene}.npz"
        if f.exists():
            continue
        g = ann[ann.scene == scene].sort_values("frame_id")
        g = g[(g.frame_id - 1) % DINO_STRIDE == 0]
        imgs = np.stack([np.asarray(Image.open(io.BytesIO(zf.read(p))).convert("RGB").resize((224, 224),
                                                                                            Image.BICUBIC))
                         for p in g.path])
        d = np.concatenate([dino.images(imgs[j:j + args.batch]) for j in range(0, len(imgs), args.batch)])
        ci = np.flatnonzero(((g.frame_id.to_numpy() - 1) % CLIP_STRIDE) == 0)
        c = clip.images(imgs[ci]) if len(ci) else np.zeros((0, 512), np.float32)
        np.savez(out / "feats" / f"{scene}.tmp.npz", frame_id=g.frame_id.to_numpy(), label=g.label.to_numpy(),
                 dino=d.astype(np.float16), clip_frame_id=g.frame_id.to_numpy()[ci], clip=c.astype(np.float16))
        (out / "feats" / f"{scene}.tmp.npz").rename(f)
        if i % 50 == 0:
            print(f"{i + 1}/{len(scenes)} scenes ({time.time() - t0:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
