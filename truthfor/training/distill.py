from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DistillationConfig:
    """Knobs for teacher-student distillation of the multi-task detector."""

    temperature: float = 3.0
    alpha: float = 0.6
    unlabeled_weight: float = 0.3
    presence_weight: float = 0.35
    min_task_coverage: float = 0.02
    teacher_coverage: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    presence_coverage: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("distillation temperature must be positive")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("distillation alpha must be between zero and one")
        if self.unlabeled_weight < 0.0:
            raise ValueError("unlabeled_weight must not be negative")
        if self.presence_weight < 0.0:
            raise ValueError("presence_weight must not be negative")
        if len(self.teacher_coverage) != 4:
            raise ValueError("teacher_coverage must contain four values")

    @classmethod
    def from_mapping(
        cls,
        mapping: dict,
        teacher_coverage: tuple[float, ...] | None = None,
        presence_coverage: float = 1.0,
    ) -> DistillationConfig:
        coverage = mapping.get("teacher_coverage", teacher_coverage)
        if coverage is None:
            coverage = (1.0, 1.0, 1.0, 1.0)
        coverage = tuple(float(value) for value in coverage)
        return cls(
            temperature=float(mapping.get("temperature", 3.0)),
            alpha=float(mapping.get("alpha", 0.6)),
            unlabeled_weight=float(mapping.get("unlabeled_weight", 0.3)),
            presence_weight=float(mapping.get("presence_weight", 0.35)),
            min_task_coverage=float(mapping.get("min_task_coverage", 0.02)),
            teacher_coverage=coverage,
            presence_coverage=float(mapping.get("presence_coverage", presence_coverage)),
        )

    def enabled_tasks(self) -> tuple[bool, bool, bool, bool]:
        return tuple(value >= self.min_task_coverage for value in self.teacher_coverage)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _binary_kl(student_logits: torch.Tensor, teacher_probability: torch.Tensor) -> torch.Tensor:
    """KL(Bernoulli(teacher) || Bernoulli(student)), zero for identical logits."""

    cross_entropy = F.binary_cross_entropy_with_logits(
        student_logits, teacher_probability, reduction="none"
    )
    entropy = -(
        teacher_probability * teacher_probability.clamp_min(1e-8).log()
        + (1.0 - teacher_probability) * (1.0 - teacher_probability).clamp_min(1e-8).log()
    )
    return (cross_entropy - entropy).clamp_min(0.0)


def distillation_loss(
    student: dict[str, torch.Tensor],
    teacher: dict[str, torch.Tensor],
    labels: torch.Tensor,
    presence: torch.Tensor,
    config: DistillationConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Soft-target distillation that ignores tasks the teacher never supervised.

    ``labels`` and ``presence`` use ``-1`` for unknown values. Unknown samples are
    still distilled, but with ``unlabeled_weight`` so hard labels dominate.
    """

    temperature = config.temperature
    student_grades = student["grades"].float()
    teacher_grades = teacher["grades"].float().detach()
    known = labels >= 0
    weights = torch.where(known, 1.0, config.unlabeled_weight)

    grade_terms = []
    for task, enabled in enumerate(config.enabled_tasks()):
        if not enabled:
            continue
        teacher_probability = F.softmax(teacher_grades[:, task] / temperature, dim=-1)
        student_log_probability = F.log_softmax(student_grades[:, task] / temperature, dim=-1)
        divergence = F.kl_div(student_log_probability, teacher_probability, reduction="none").sum(dim=-1)
        grade_terms.append(_weighted_mean(divergence, weights[:, task]))

    if grade_terms:
        grade_loss = torch.stack(grade_terms).mean() * temperature**2
    else:
        grade_loss = student_grades.new_zeros(())

    if config.presence_coverage >= config.min_task_coverage:
        teacher_probability = torch.sigmoid(teacher["presence"].float().detach() / temperature)
        divergence = _binary_kl(student["presence"].float() / temperature, teacher_probability)
        presence_weights = torch.where(presence >= 0, 1.0, config.unlabeled_weight)
        presence_loss = _weighted_mean(divergence, presence_weights) * temperature**2
    else:
        presence_loss = student_grades.new_zeros(())

    total = grade_loss + config.presence_weight * presence_loss
    return total, {
        "kd_loss": float(total.detach()),
        "kd_grade": float(grade_loss.detach()),
        "kd_presence": float(presence_loss.detach()),
        "kd_tasks": float(sum(config.enabled_tasks())),
    }
