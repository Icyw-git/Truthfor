from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import piexif
from PIL import Image
from skimage import data

from .forensics.skin import skin_mask


def base_portrait() -> np.ndarray:
    rgb = data.astronaut()
    height, width = rgb.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    square = rgb[top : top + side, left : left + side]
    return cv2.resize(square, (512, 512), interpolation=cv2.INTER_AREA)


def beautify(rgb: np.ndarray, seed: int = 3) -> np.ndarray:
    """Apply a known skin smoothing + whitening + warp + double-JPEG pipeline."""
    rng = np.random.default_rng(seed)
    mask = skin_mask(rgb)
    smooth = cv2.bilateralFilter(rgb, 17, 110, 17)
    smooth = cv2.bilateralFilter(smooth, 17, 110, 17)
    blend = cv2.GaussianBlur(mask, (0, 0), 3.0)[..., None] * 0.95
    skin_smoothed = rgb * (1.0 - blend) + smooth * blend

    hsv = cv2.cvtColor(skin_smoothed.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    hsv[..., 2] = np.clip(np.power(hsv[..., 2], 0.80) * 1.05 + 0.025, 0, 1)
    hsv[..., 1] = np.clip(hsv[..., 1] * 0.75, 0, 1)
    whitened = cv2.cvtColor((hsv * 255).astype(np.uint8), cv2.COLOR_HSV2RGB)

    warped = _warp_face(whitened, rng)
    warped = _stretch_lower_body(warped, factor=1.06)

    encoded = cv2.imencode(".jpg", cv2.cvtColor(warped, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
    first = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    encoded = cv2.imencode(".jpg", first, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    final = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(final, cv2.COLOR_BGR2RGB)


def _warp_face(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces):
        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        center_x, center_y = x + w / 2, y + h * 0.55
        radius = max(w, h) * 0.75
    else:
        center_x, center_y = width * 0.55, height * 0.42
        radius = min(width, height) * 0.3

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    distance = np.hypot(xx - center_x, yy - center_y)
    falloff = np.exp(-((distance / radius) ** 2))
    squeeze = 1.0 - 0.12 * falloff
    map_x = center_x + (xx - center_x) * squeeze + rng.normal(0, 0.05, (height, width))
    map_y = center_y + (yy - center_y) * squeeze
    return cv2.remap(
        rgb,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )


def _stretch_lower_body(rgb: np.ndarray, factor: float) -> np.ndarray:
    height, width = rgb.shape[:2]
    start = int(height * 0.72)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    map_y = yy.copy()
    below = yy > start
    map_y[below] = start + (yy[below] - start) / factor
    return cv2.remap(
        rgb,
        xx.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def save_demo_samples(out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean = base_portrait()
    retouched = beautify(clean)

    paths = {
        "clean_png": out / "clean.png",
        "clean_jpeg": out / "clean.jpg",
        "retouched": out / "retouched.jpg",
        "tagged": out / "retouched_tagged.jpg",
    }
    Image.fromarray(clean).save(paths["clean_png"])
    Image.fromarray(clean).save(paths["clean_jpeg"], quality=92)
    Image.fromarray(retouched).save(paths["retouched"], quality=88)
    Image.fromarray(retouched).save(paths["tagged"], quality=88)

    exif = piexif.dump(
        {
            "0th": {
                piexif.ImageIFD.Software: b"Meitu",
                piexif.ImageIFD.Make: b"DemoCam",
            }
        }
    )
    piexif.insert(exif, str(paths["tagged"]))
    return paths
