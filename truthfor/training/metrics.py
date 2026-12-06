from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .manifest import TASK_NAMES


def _average_binary_metric(labels: np.ndarray, scores: np.ndarray, metric) -> float | None:
    values = []
    for task in range(labels.shape[1]):
        known = labels[:, task] >= 0
        target = (labels[known, task] > 0).astype(np.int64)
        if np.unique(target).size == 2:
            values.append(float(metric(target, scores[known, task])))
    return float(np.mean(values)) if values else None


def evaluate_predictions(
    grade_logits: np.ndarray,
    presence_logits: np.ndarray,
    labels: np.ndarray,
    presence_labels: np.ndarray | None = None,
) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    grade_logits = np.asarray(grade_logits, dtype=np.float64)
    presence_logits = np.asarray(presence_logits, dtype=np.float64)
    if labels.ndim != 2 or labels.shape[1] != 4:
        raise ValueError("labels must have shape [N, 4]")
    if grade_logits.shape != (len(labels), 4, 4) or presence_logits.shape != (len(labels),):
        raise ValueError("prediction shapes do not match labels")

    positive_scores = grade_logits[:, :, 1:].max(axis=2) - grade_logits[:, :, 0]
    tasks: dict[str, float | int | None] = {}
    absolute_errors = []
    for index, name in enumerate(TASK_NAMES):
        known = labels[:, index] >= 0
        target = labels[known, index]
        binary = (target > 0).astype(np.int64)
        has_both_classes = np.unique(binary).size == 2
        tasks[f"{name}_average_precision"] = (
            float(average_precision_score(binary, positive_scores[known, index])) if has_both_classes else None
        )
        tasks[f"{name}_roc_auc"] = (
            float(roc_auc_score(binary, positive_scores[known, index])) if has_both_classes else None
        )
        if known.any():
            logits = grade_logits[known, index]
            probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            expected_grade = probabilities @ np.arange(4, dtype=np.float64)
            error = float(np.mean(np.abs(expected_grade - target)))
            tasks[f"{name}_grade_mae"] = error
            absolute_errors.append(error)
        else:
            tasks[f"{name}_grade_mae"] = None
        tasks[f"{name}_labeled_samples"] = int(known.sum())

    if presence_labels is None:
        known_presence = (labels >= 0).all(axis=1)
        targets = (labels > 0).any(axis=1).astype(np.int64)
    else:
        targets = np.asarray(presence_labels, dtype=np.int64)
        if targets.shape != (len(labels),):
            raise ValueError("presence_labels must have shape [N]")
        known_presence = targets >= 0
    presence_target = targets[known_presence]
    presence_scores = presence_logits[known_presence]
    presence_ap = None
    presence_auc = None
    if np.unique(presence_target).size == 2:
        presence_ap = float(average_precision_score(presence_target, presence_scores))
        presence_auc = float(roc_auc_score(presence_target, presence_scores))
    return {
        "samples": len(labels),
        "binary_average_precision": _average_binary_metric(labels, positive_scores, average_precision_score),
        "binary_roc_auc": _average_binary_metric(labels, positive_scores, roc_auc_score),
        "grade_mae": float(np.mean(absolute_errors)) if absolute_errors else None,
        "presence_average_precision": presence_ap,
        "presence_roc_auc": presence_auc,
        "presence_labeled_samples": int(known_presence.sum()),
        **tasks,
    }
