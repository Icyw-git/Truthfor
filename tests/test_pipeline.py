from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from truthfor.analyze import analyze_image
from truthfor.imageio import read_image
from truthfor.restore.pipeline import restore_image
from truthfor.samples import save_demo_samples
from truthfor.types import RestoreOptions


@pytest.fixture(scope="module")
def samples() -> dict:
    out = Path("outputs") / "_test_samples"
    if out.exists():
        shutil.rmtree(out)
    return save_demo_samples(out)


def test_clean_image_is_not_flagged(samples: dict) -> None:
    report = analyze_image(samples["clean_png"])
    assert report.probability < 0.40
    assert report.verdict == "未见明显修图痕迹"
    assert json.dumps(report.to_dict(), ensure_ascii=False)


def test_retouched_image_is_flagged(samples: dict) -> None:
    clean = analyze_image(samples["clean_png"])
    retouched = analyze_image(samples["retouched"])
    assert retouched.probability > 0.65
    assert retouched.probability - clean.probability > 0.35
    assert retouched.verdict != "未见明显修图痕迹"

    checks = {check.key: check for check in retouched.checks}
    assert checks["skin"].score > 0.55
    assert checks["tone"].score > 0.80


def test_software_tag_overrides_other_evidence(samples: dict) -> None:
    report = analyze_image(samples["tagged"])
    metadata = next(check for check in report.checks if check.key == "metadata")
    assert metadata.details["software"] == "Meitu"
    assert metadata.score >= 0.95
    assert report.probability >= 0.90


def test_restore_preserves_shape_and_rebuilds_texture(samples: dict) -> None:
    bundle = read_image(samples["retouched"])
    result = restore_image(
        bundle.rgb,
        RestoreOptions(strength=1.0, tone_strength=1.0, texture_strength=1.0),
    )
    assert result.image.shape == bundle.rgb.shape
    assert result.image.dtype == np.uint8
    assert 0.0 <= float(result.mask.min()) and float(result.mask.max()) <= 1.0

    texture = result.report["texture"]
    assert texture["hf_energy_after"] > texture["hf_energy_before"]
    assert result.report["tone"]["skin_value_after"] < result.report["tone"]["skin_value_before"]
    assert result.report["disclaimer"]


def test_evidence_shapes_match_image(samples: dict) -> None:
    report = analyze_image(samples["retouched"])
    assert report.tamper_map is not None
    assert report.tamper_map.shape == (report.height, report.width)
    for check in report.checks:
        for heat in check.evidence.values():
            assert heat.shape == (report.height, report.width)
