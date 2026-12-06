from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn


def _unwrap_state_dict(state: object) -> tuple[dict[str, torch.Tensor], dict]:
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        return state["model"], state
    if isinstance(state, dict):
        return state, {}
    raise TypeError("checkpoint must be a state dict or contain a 'model' entry")


def _build_drn_base(repo_path: str | Path) -> nn.Module:
    repo = Path(repo_path).expanduser().resolve()
    module = repo / "networks" / "drn_seg.py"
    if not module.is_file():
        raise FileNotFoundError(
            f"FALdetector code not found at {repo}; run scripts/fetch_fal_teacher.sh first"
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from networks.drn_seg import DRNSub

    return DRNSub(1).base


class FALRetouchTeacher(nn.Module):
    """DRN-C-26 trunk from FALdetector with the repository's multi-task heads.

    FALdetector was trained to detect Photoshop Face-Aware Liquify only, so its
    fine-tuned checkpoint supplies supervision for its labeled tasks. Raw FAL
    weights are only an initialization: the new multi-task heads are random and
    must not be used for distillation before teacher training.
    """

    label_coverage = (0.0, 0.0, 0.0, 0.0)
    presence_coverage = 0.0

    def __init__(self, repo_path: str | Path = "third_party/FALdetector", dropout: float = 0.1) -> None:
        super().__init__()
        self.base = _build_drn_base(repo_path)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.Hardswish(),
            nn.Dropout(dropout),
        )
        self.grade_heads = nn.ModuleList([nn.Linear(256, 4) for _ in range(4)])
        self.presence_head = nn.Linear(256, 1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.base(image)
        pooled = self.pool(features).flatten(1)
        embedding = self.head(pooled)
        grades = torch.stack([head(embedding) for head in self.grade_heads], dim=1)
        return {
            "grades": grades,
            "presence": self.presence_head(embedding).squeeze(1),
        }

    @torch.no_grad()
    def load_fal_global(self, checkpoint: str | Path) -> FALRetouchTeacher:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state_dict, _ = _unwrap_state_dict(state)
        base_state = {
            key.removeprefix("base."): value
            for key, value in state_dict.items()
            if key.startswith("base.")
        }
        if not base_state:
            raise ValueError(f"{checkpoint} does not contain FALdetector base weights")
        missing, unexpected = self.base.load_state_dict(base_state, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"FALdetector weights do not match DRN-C-26: missing={missing[:4]}, unexpected={unexpected[:4]}"
            )
        return self


def load_teacher(
    checkpoint: str | Path,
    *,
    fal_repo: str | Path = "third_party/FALdetector",
    image_size: int = 384,
    dropout: float = 0.15,
) -> tuple[nn.Module, tuple[float, ...], float]:
    """Load a frozen teacher and the label coverage it was actually trained on."""

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict, payload = _unwrap_state_dict(state)
    config = payload.get("config") or {}
    arch = (config.get("model") or {}).get("arch")

    if arch is None:
        if "fc.weight" in state_dict:
            arch = "fal_drn26"
        elif any(key.startswith("stem.") for key in state_dict):
            arch = "mobilenet_v3_small"
        elif any(key.startswith("base.") for key in state_dict):
            arch = "fal_drn26"

    if arch == "fal_drn26":
        teacher = FALRetouchTeacher(repo_path=fal_repo, dropout=dropout)
        if "fc.weight" in state_dict:
            teacher.load_fal_global(checkpoint)
        else:
            teacher.load_state_dict(state_dict)
        coverage = tuple(payload.get("label_coverage") or teacher.label_coverage)
        presence_coverage = float(payload.get("presence_coverage", teacher.presence_coverage))
    elif arch == "mobilenet_v3_small":
        from .model import LightweightRetouchNet, ModelConfig

        teacher = LightweightRetouchNet(
            ModelConfig(image_size=image_size, dropout=dropout, pretrained=False)
        )
        teacher.load_state_dict(state_dict)
        coverage = tuple(payload.get("label_coverage") or (1.0, 1.0, 1.0, 1.0))
        presence_coverage = float(payload.get("presence_coverage", 1.0))
    else:
        raise ValueError(f"unsupported teacher architecture: {arch}")

    teacher.eval()
    teacher.requires_grad_(False)
    return teacher, coverage, presence_coverage
