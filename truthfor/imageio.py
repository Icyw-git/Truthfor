from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


@dataclass
class ImageBundle:
    path: str
    rgb: np.ndarray
    pil: Image.Image
    raw: bytes
    format: str

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


def read_image(path: str | Path) -> ImageBundle:
    path = str(path)
    raw = Path(path).read_bytes()
    pil = Image.open(path)
    fmt = (pil.format or "").upper()
    pil = ImageOps.exif_transpose(pil)

    if pil.mode in ("RGBA", "LA", "P"):
        pil = pil.convert("RGBA")
        background = Image.new("RGBA", pil.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(background, pil).convert("RGB")
    elif pil.mode != "RGB":
        pil = pil.convert("RGB")

    rgb = np.asarray(pil, dtype=np.uint8)
    return ImageBundle(path=path, rgb=rgb, pil=pil, raw=raw, format=fmt)


def to_float(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float32) / 255.0


def as_float01(image: np.ndarray) -> np.ndarray:
    """Return HxWx3 float data in 0..1 regardless of uint8/float input."""
    data = np.asarray(image, dtype=np.float32)
    if float(data.max()) > 1.5:
        data = data / 255.0
    return data


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(rgb, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def gray_float(rgb: np.ndarray) -> np.ndarray:
    arr = to_float(rgb) if rgb.dtype == np.uint8 else np.asarray(rgb, dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    import cv2

    if mask.shape[:2] == shape:
        return mask.astype(np.float32)
    return cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
