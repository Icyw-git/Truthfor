from __future__ import annotations

import numpy as np

from truthfor.datagen.build import _recipe
from truthfor.datagen.operators import OPERATORS


def _landmarks() -> np.ndarray:
    points = np.zeros((478, 2), dtype=np.float32)
    outline = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
    angles = np.linspace(0, 2 * np.pi, len(outline), endpoint=False)
    points[outline, 0] = 200 + 130 * np.cos(angles)
    points[outline, 1] = 200 + 150 * np.sin(angles)
    points[234] = (70, 210)
    points[454] = (330, 210)
    points[152] = (200, 350)
    for indices, center in (([33, 133, 159, 145], (150, 170)), ([362, 263, 386, 374], (250, 170))):
        points[indices] = np.array([center] * 4) + np.array([[-25, 0], [25, 0], [0, -12], [0, 12]])
    return points


def test_each_operator_changes_image_deterministically() -> None:
    rng = np.random.default_rng(42)
    image = rng.integers(50, 200, (400, 400, 3), dtype=np.uint8)
    landmarks = _landmarks()
    for name, operator in OPERATORS.items():
        first = operator(image, landmarks, 2)
        second = operator(image, landmarks, 2)
        assert first.shape == image.shape
        assert first.dtype == np.uint8
        assert np.array_equal(first, second)
        assert np.mean(np.abs(first.astype(float) - image)) > 0, name


def test_recipe_covers_single_operations_and_has_valid_grades() -> None:
    rng = np.random.default_rng(42)
    for task in range(4):
        labels = _recipe(rng, task)
        assert labels[task] in (1, 2, 3)
        assert sum(value > 0 for value in labels) == 1
    labels = _recipe(rng, 4)
    assert len(labels) == 4
    assert all(0 <= value <= 3 for value in labels)
