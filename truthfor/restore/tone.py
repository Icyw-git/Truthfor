from __future__ import annotations

import cv2
import numpy as np

from ..imageio import as_float01


def restore_tone(
    rgb: np.ndarray, mask: np.ndarray, strength: float
) -> tuple[np.ndarray, dict[str, float]]:
    """Conservatively reduce over-brightening and restore local contrast.

    This is not the inverse of a known curve. It targets the observable
    symptoms of whitening: high skin value, low saturation, flattened detail.
    """
    if strength <= 0 or float(mask.mean()) < 0.002:
        return rgb.astype(np.float32), {}

    source = as_float01(rgb)
    hsv = cv2.cvtColor(source, cv2.COLOR_RGB2HSV)
    value = hsv[..., 2]
    saturation = hsv[..., 1]
    skin = mask > 0.35
    median_value = float(np.median(value[skin]))
    median_saturation = float(np.median(saturation[skin]))

    value_gain = 1.0
    if median_value > 0.68:
        value_gain = float(np.clip((0.66 / median_value) ** 0.65, 0.72, 1.0))
    saturation_gain = 1.0
    if median_saturation < 0.24:
        saturation_gain = float(np.clip((0.25 / max(median_saturation, 1e-3)) ** 0.5, 1.0, 1.45))

    feathered = cv2.GaussianBlur(mask, (0, 0), 2.0)[..., None]
    blend = feathered * float(np.clip(strength, 0, 1))

    adjusted = source.copy()
    adjusted = np.clip(adjusted * value_gain, 0.0, 1.0)
    hsv_adjusted = cv2.cvtColor(adjusted, cv2.COLOR_RGB2HSV)
    hsv_adjusted[..., 1] = np.clip(hsv_adjusted[..., 1] * saturation_gain, 0.0, 1.0)
    adjusted = cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2RGB)

    lab = cv2.cvtColor(adjusted, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    low = cv2.GaussianBlur(lightness, (0, 0), 8.0)
    detail = lightness - low
    lab[..., 0] = np.clip(lightness + detail * 0.35 * blend[..., 0], 0, 100)
    adjusted = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    restored = source * (1.0 - blend) + adjusted * blend
    restored_hsv = cv2.cvtColor(np.clip(restored, 0, 1), cv2.COLOR_RGB2HSV)
    value_after = float(np.median(restored_hsv[..., 2][skin]))
    saturation_after = float(np.median(restored_hsv[..., 1][skin]))
    return np.clip(restored, 0.0, 1.0), {
        "skin_value_before": round(median_value, 4),
        "skin_value_after": round(value_after, 4),
        "skin_saturation_before": round(median_saturation, 4),
        "skin_saturation_after": round(saturation_after, 4),
        "value_gain": round(value_gain, 4),
        "saturation_gain": round(saturation_gain, 4),
    }
