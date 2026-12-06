from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from ..forensics.skin import luminance_conditioned_texture
from ..imageio import as_float01, gray_float


def restore_texture(
    rgb: np.ndarray, mask: np.ndarray, strength: float, seed: int = 7
) -> tuple[np.ndarray, dict[str, float]]:
    """Re-synthesize band-limited pore-scale detail inside flattened skin.

    The detail is synthetic. It is deliberately subtle and only added where
    the local high-frequency energy is far below the skin baseline.
    """
    if strength <= 0 or float(mask.mean()) < 0.002:
        return rgb.astype(np.float32), {}

    source = as_float01(rgb)
    gray = gray_float(rgb)
    highpass = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.4))
    local_hf = cv2.boxFilter(highpass, -1, (9, 9))
    skin_pixels = mask > 0.35
    if skin_pixels.sum() < 32:
        return source, {}

    expected = luminance_conditioned_texture(gray, local_hf, mask)
    target = np.maximum(expected * 0.75, 0.008)
    deficit = np.clip(target - local_hf, 0.0, target)
    target_mask = cv2.GaussianBlur(mask * deficit / np.maximum(target, 1e-5), (0, 0), 1.5)

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(gray.shape).astype(np.float32)
    band = gaussian_filter(noise, 0.7) - gaussian_filter(noise, 2.2)
    band /= float(np.std(band) + 1e-6)

    luminance = np.clip(gray, 0.0, 1.0)
    midtone_weight = 0.35 + 0.65 * np.sin(np.pi * luminance)
    amplitude = deficit * float(np.clip(strength, 0, 1)) * midtone_weight * mask

    before = _masked_hf(gray, target_mask)
    detail = band * amplitude
    restored = source + detail[..., None]
    restored = np.clip(restored, 0.0, 1.0)
    after = _masked_hf(gray_float(np.clip(restored * 255, 0, 255).astype(np.uint8)), target_mask)
    return restored, {
        "texture_amplitude": round(float(amplitude.max()), 5),
        "texture_area_fraction": round(float((target_mask > 0.05).mean()), 4),
        "hf_energy_before": round(before, 6),
        "hf_energy_after": round(after, 6),
    }


def _masked_hf(gray: np.ndarray, mask: np.ndarray) -> float:
    highpass = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.4))
    weights = np.clip(mask, 0.0, 1.0)
    total = float(weights.sum())
    if total < 1e-6:
        return 0.0
    return float((highpass * weights).sum() / total)
