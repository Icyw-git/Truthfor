from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 384
    dropout: float = 0.15
    pretrained: bool = True


class LightweightRetouchNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        weights = MobileNet_V3_Small_Weights.DEFAULT if self.config.pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.stem = backbone.features[:2]
        self.body = backbone.features[2:]
        self.pool = nn.AdaptiveAvgPool2d(1)
        channels = 576
        self.head = nn.Sequential(
            nn.Linear(channels, 256),
            nn.Hardswish(),
            nn.Dropout(self.config.dropout),
        )
        self.grade_heads = nn.ModuleList([nn.Linear(256, 4) for _ in range(4)])
        self.presence_head = nn.Linear(256, 1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.body(self.stem(image))
        pooled = self.pool(features).flatten(1)
        embedding = self.head(pooled)
        grades = torch.stack([head(embedding) for head in self.grade_heads], dim=1)
        return {
            "grades": grades,
            "presence": self.presence_head(embedding).squeeze(1),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

