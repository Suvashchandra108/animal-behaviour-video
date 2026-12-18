"""Frozen image encoders: DINOv2 (self-supervised) and CLIP (vision-language)."""

from __future__ import annotations

import numpy as np
import torch

NORMS = {
    "dinov2_s": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip_b16": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}
CLIP_ID = "hf-hub:timm/vit_base_patch16_clip_224.openai"


class Encoder:
    def __init__(self, name: str):
        self.name = name
        if name == "dinov2_s":
            import timm
            self.model = timm.create_model("hf-hub:timm/vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                           num_classes=0, img_size=224).eval()
            self._encode = self.model
        elif name == "clip_b16":
            import open_clip
            self.model, _, _ = open_clip.create_model_and_transforms(CLIP_ID)
            self.model.eval()
            self.tokenizer = open_clip.get_tokenizer(CLIP_ID)
            self._encode = self.model.encode_image
        else:
            raise ValueError(name)

    def to_tensor(self, batch_uint8: np.ndarray) -> torch.Tensor:
        mean, std = NORMS[self.name]
        x = torch.from_numpy(np.array(batch_uint8)).permute(0, 3, 1, 2).float() / 255.0
        return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)

    @torch.no_grad()
    def images(self, batch_uint8: np.ndarray) -> np.ndarray:
        return self._encode(self.to_tensor(batch_uint8)).float().numpy()

    @torch.no_grad()
    def texts(self, prompts: list[str]) -> np.ndarray:
        return self.model.encode_text(self.tokenizer(prompts)).float().numpy()
