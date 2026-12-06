from __future__ import annotations

import torch
import torch.nn.functional as F


def multitask_retouch_loss(
    predictions: dict[str, torch.Tensor],
    labels: torch.Tensor,
    presence_labels: torch.Tensor | None = None,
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

    if presence_labels is None:
        presence_valid = known.all(dim=1)
        presence_target = (safe_labels > 0).any(dim=1).long()
    else:
        presence_valid = presence_labels >= 0
        presence_target = presence_labels.clamp(min=0)
    if presence_valid.any():
        target = presence_target[presence_valid].float()
        presence_loss = F.binary_cross_entropy_with_logits(predictions["presence"][presence_valid], target)
    else:
        presence_loss = grades.sum() * 0.0
    total = type_weight * type_loss + binary_weight * presence_loss
    return total, {
        "loss": float(total.detach()),
        "type_loss": float(type_loss.detach()),
        "presence_loss": float(presence_loss.detach()),
    }

