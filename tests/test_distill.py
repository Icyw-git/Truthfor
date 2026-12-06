from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from truthfor.training.distill import DistillationConfig, distillation_loss
from truthfor.training.fal import FALRetouchTeacher, load_teacher
from truthfor.training.model import LightweightRetouchNet, ModelConfig, build_detector


@contextmanager
def _scratch_dir():
    path = Path(__file__).resolve().parents[1] / ".tmp" / f"distill-{uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _prediction(batch: int = 8, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "grades": torch.randn(batch, 4, 4, generator=generator),
        "presence": torch.randn(batch, generator=generator),
    }


def test_identical_student_and_teacher_have_zero_divergence() -> None:
    prediction = _prediction()
    labels = torch.full((8, 4), -1, dtype=torch.long)
    presence = torch.full((8,), -1, dtype=torch.long)
    loss, metrics = distillation_loss(
        prediction,
        {key: value.clone() for key, value in prediction.items()},
        labels,
        presence,
        DistillationConfig(),
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-5)
    assert metrics["kd_tasks"] == 4.0


def test_disabled_tasks_are_masked() -> None:
    student = _prediction(seed=1)
    teacher = _prediction(seed=2)
    labels = torch.full((8, 4), -1, dtype=torch.long)
    presence = torch.full((8,), -1, dtype=torch.long)
    config = DistillationConfig(teacher_coverage=(1.0, 1.0, 0.0, 0.0))
    baseline, _ = distillation_loss(student, teacher, labels, presence, config)

    changed = {key: value.clone() for key, value in teacher.items()}
    changed["grades"][:, 2:] += 10.0
    revised, _ = distillation_loss(student, changed, labels, presence, config)
    assert revised.item() == pytest.approx(baseline.item(), rel=1e-5)


def test_zero_unlabeled_weight_ignores_unknown_samples() -> None:
    student = _prediction()
    teacher = _prediction(seed=3)
    labels = torch.full((8, 4), -1, dtype=torch.long)
    presence = torch.full((8,), -1, dtype=torch.long)
    loss, _ = distillation_loss(
        student,
        teacher,
        labels,
        presence,
        DistillationConfig(unlabeled_weight=0.0, presence_coverage=0.0),
    )
    assert loss.item() == pytest.approx(0.0)


def test_known_samples_dominate_unknown_samples() -> None:
    student = _prediction()
    teacher = _prediction(seed=4)
    unknown = torch.full((8, 4), -1, dtype=torch.long)
    known = torch.zeros((8, 4), dtype=torch.long)
    presence = torch.full((8,), -1, dtype=torch.long)
    config = DistillationConfig(unlabeled_weight=0.1)
    unknown_loss, _ = distillation_loss(student, teacher, unknown, presence, config)
    known_loss, _ = distillation_loss(student, teacher, known, presence, config)
    assert known_loss.item() > unknown_loss.item()


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        DistillationConfig(temperature=0.0)
    with pytest.raises(ValueError):
        DistillationConfig(alpha=1.5)
    with pytest.raises(ValueError):
        DistillationConfig(teacher_coverage=(1.0, 1.0, 0.0))


def test_build_detector_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError):
        build_detector({"image_size": 64, "dropout": 0.1, "model": {"arch": "unknown"}})


def test_load_lightweight_teacher_keeps_label_coverage() -> None:
    model = LightweightRetouchNet(ModelConfig(image_size=64, pretrained=False))
    checkpoint = {
        "model": model.state_dict(),
        "config": {"model": {"arch": "mobilenet_v3_small"}},
        "label_coverage": [0.5, 0.25, 0.0, 0.0],
        "presence_coverage": 0.75,
    }
    with _scratch_dir() as directory:
        path = directory / "teacher.pt"
        torch.save(checkpoint, path)
        teacher, coverage, presence_coverage = load_teacher(path, image_size=64)
    assert coverage == (0.5, 0.25, 0.0, 0.0)
    assert presence_coverage == pytest.approx(0.75)
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())


def test_fal_teacher_requires_upstream_repository() -> None:
    with _scratch_dir() as directory, pytest.raises(FileNotFoundError):
        FALRetouchTeacher(repo_path=directory / "missing")
