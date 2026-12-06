from __future__ import annotations

import cv2
import numpy as np

OPERATOR_VERSION = "landmark-retouch-v1"


def _warp_local(image: np.ndarray, sources: np.ndarray, targets: np.ndarray, radius: float) -> np.ndarray:
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[:height, :width].astype(np.float32)
    map_x = grid_x.copy()
    map_y = grid_y.copy()
    sources = np.asarray(sources, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    for source, target in zip(sources, targets, strict=True):
        distance = np.sqrt((grid_x - target[0]) ** 2 + (grid_y - target[1]) ** 2)
        weight = np.clip(1.0 - distance / radius, 0.0, 1.0) ** 2
        map_x += (source[0] - target[0]) * weight
        map_y += (source[1] - target[1]) * weight
    return cv2.remap(image, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def enlarge_eyes(image: np.ndarray, landmarks: np.ndarray, strength: int) -> np.ndarray:
    amount = {1: 0.08, 2: 0.16, 3: 0.24}[strength]
    height, width = image.shape[:2]
    grid_y, grid_x = np.mgrid[:height, :width].astype(np.float32)
    map_x = grid_x.copy()
    map_y = grid_y.copy()
    for eye in (np.array([33, 133, 159, 145]), np.array([362, 263, 386, 374])):
        center = landmarks[eye].mean(axis=0)
        radius = np.linalg.norm(landmarks[eye[0]] - landmarks[eye[1]])
        horizontal = (grid_x - center[0]) / (radius * 1.15)
        vertical = (grid_y - center[1]) / (radius * 0.8)
        distance = np.sqrt(horizontal**2 + vertical**2)
        weight = np.clip(1.0 - distance, 0.0, 1.0) ** 2
        map_x = center[0] + (map_x - center[0]) * (1.0 - amount * weight)
        map_y = center[1] + (map_y - center[1]) * (1.0 - amount * weight)
        map_x = np.clip(map_x, 0, width - 1)
        map_y = np.clip(map_y, 0, height - 1)
    return cv2.remap(image, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def slim_face(image: np.ndarray, landmarks: np.ndarray, strength: int) -> np.ndarray:
    amount = {1: 0.035, 2: 0.07, 3: 0.105}[strength]
    face_width = np.linalg.norm(landmarks[454] - landmarks[234])
    indices = [132, 58, 172, 136, 150, 149, 176, 148, 377, 400, 378, 379, 365, 397, 288, 361]
    sources = landmarks[indices]
    chin = landmarks[152]
    targets = sources.copy()
    targets[:, 0] += (chin[0] - sources[:, 0]) * amount
    vertical_weight = np.clip((sources[:, 1] - landmarks[152, 1] + face_width * 0.65) / (face_width * 0.65), 0.15, 1.0)
    targets[:, 0] = sources[:, 0] + (targets[:, 0] - sources[:, 0]) * vertical_weight
    return _warp_local(image, sources, targets, float(face_width * 0.24))


def _skin_mask(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    outline = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(landmarks[outline]).astype(np.int32)], 255)
    for indices in ([33, 133, 159, 145], [362, 263, 386, 374], [61, 291, 0, 17]):
        contour = cv2.convexHull(np.rint(landmarks[indices]).astype(np.int32))
        cv2.fillConvexPoly(mask, contour, 0)
    face_width = np.linalg.norm(landmarks[454] - landmarks[234])
    kernel = max(3, round(face_width * 0.025) | 1)
    mask = cv2.erode(mask, np.ones((kernel, kernel), dtype=np.uint8))
    return cv2.GaussianBlur(mask, (kernel, kernel), 0).astype(np.float32) / 255.0


def smooth_skin(image: np.ndarray, landmarks: np.ndarray, strength: int) -> np.ndarray:
    mask = _skin_mask(image, landmarks)[..., None]
    sigma = {1: 0.055, 2: 0.085, 3: 0.12}[strength]
    smoothed = cv2.bilateralFilter(image, 0, sigma * 255, 7 + strength * 2)
    detail = image.astype(np.float32) - cv2.GaussianBlur(image, (0, 0), 1.2).astype(np.float32)
    retained = np.clip(smoothed.astype(np.float32) + detail * (0.45 - strength * 0.1), 0, 255)
    return np.clip(image * (1.0 - mask) + retained * mask, 0, 255).astype(np.uint8)


def whiten_skin(image: np.ndarray, landmarks: np.ndarray, strength: int) -> np.ndarray:
    mask = _skin_mask(image, landmarks)[..., None]
    amount = {1: 0.06, 2: 0.12, 3: 0.18}[strength]
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] + 255 * amount, 0, 255)
    lab[..., 1:] -= (lab[..., 1:] - 128) * amount * 0.35
    adjusted = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return np.clip(image * (1.0 - mask) + adjusted * mask, 0, 255).astype(np.uint8)


OPERATORS = {
    "eye_enlarge": enlarge_eyes,
    "face_lift": slim_face,
    "smoothing": smooth_skin,
    "whitening": whiten_skin,
}
