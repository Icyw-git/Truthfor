from __future__ import annotations

import numpy as np

from ..forensics.skin import skin_mask
from ..imageio import as_float01, to_uint8
from ..types import RestoreOptions, RestoreResult
from .texture import restore_texture
from .tone import restore_tone

DISCLAIMER = (
    "本结果是算法近似重建，不是原始像素恢复。美白/提亮为局部色调反推，"
    "磨皮细节为合成纹理；液化、拉腿、生成式重绘无法还原。"
)


def restore_image(rgb: np.ndarray, options: RestoreOptions | None = None) -> RestoreResult:
    options = options or RestoreOptions()
    source = as_float01(rgb)
    mask = skin_mask(rgb)

    toned, tone_stats = restore_tone(source, mask, options.strength * options.tone_strength)
    textured, texture_stats = restore_texture(
        toned, mask, options.strength * options.texture_strength, seed=options.seed
    )

    image = to_uint8(textured)
    report = {
        "disclaimer": DISCLAIMER,
        "options": {
            "strength": options.strength,
            "tone_strength": options.tone_strength,
            "texture_strength": options.texture_strength,
            "seed": options.seed,
        },
        "tone": tone_stats,
        "texture": texture_stats,
        "skin_fraction": round(float(mask.mean()), 4),
    }
    return RestoreResult(image=image, mask=mask, report=report)
