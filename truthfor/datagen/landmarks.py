from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class FaceLandmarks:
    def __init__(self, model_path: str | Path) -> None:
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
        )
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.mp = mp

    def detect(self, rgb: np.ndarray) -> np.ndarray | None:
        height, width = rgb.shape[:2]
        scale = min(1.0, 1024 / max(height, width))
        if scale < 1.0:
            resized = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        else:
            resized = rgb
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(resized))
        result = self.detector.detect(image)
        if len(result.face_landmarks) != 1:
            return None
        points = np.array([(point.x, point.y) for point in result.face_landmarks[0]], dtype=np.float32)
        points *= np.array([width, height], dtype=np.float32)
        return points
