from __future__ import annotations

import torch
import torch.nn.functional as F


def multitask_retouch_loss(
    predictions: dict[str, torch.Tensor],
    labels: torch.Tensor,
    gamma: float = 1.5,
    type_weight: float = 1.0,
    binary_weight: float = 0.35,
    grade_weight: float = 0.3,
    grade_tolerance: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    grades = predictions["grades"]
    known = labels >= 0
    safe_labels = labels.clamp(min=0)
    type_losses = []
    for task in range(4):
        valid = known[:, task]
        if not valid.any():
            continue
        logits = grades[valid, task]
        target = safe_labels[valid, task]
        binary_target = (target > 0).float()
        positive_logits = logits[:, 1:].max(dim=1).values - logits[:, 0]
        bce = F.binary_cross_entropy_with_logits(positive_logits, binary_target, reduction="none")
        probability = torch.sigmoid(positive_logits)
        pt = probability * binary_target + (1.0 - probability) * (1.0 - binary_target)
        focal = ((1.0 - pt) ** gamma * bce).mean()
        positive_target = target > 0
        if positive_target.any():
            ce = F.cross_entropy(logits[positive_target, 1:], target[positive_target] - 1)
        else:
            ce = logits.sum() * 0.0
        probabilities = F.softmax(logits, dim=1)
        distance = torch.arange(4, device=labels.device, dtype=torch.float32)
        regression = (probabilities * distance).sum(dim=1)
        ordinal = F.smooth_l1_loss(regression, target.float())
        type_losses.append(focal + grade_weight * (ce + grade_tolerance * ordinal))
    type_loss = torch.stack(type_losses).mean() if type_losses else grades.sum() * 0.0

    presence_valid = known.all(dim=1)
    if presence_valid.any():
        target = (safe_labels[presence_valid] > 0).any(dim=1).float()
        presence_loss = F.binary_cross_entropy_with_logits(predictions["presence"][presence_valid], target)
    else:
        presence_loss = grades.sum() * 0.0
    total = type_weight * type_loss + binary_weight * presence_loss
    return total, {
        "loss": float(total.detach()),
        "type_loss": float(type_loss.detach()),
        "presence_loss": float(presence_loss.detach()),
    }

