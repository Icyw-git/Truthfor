from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .types import AnalysisReport, RestoreResult
from .visualize import heatmap_rgb, overlay_heatmap


def save_analysis(report: AnalysisReport, out_dir: str | Path, original: np.ndarray) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(report.path).stem
    paths: dict[str, Path] = {}

    report_path = out / f"{stem}_report.json"
    report_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths["report"] = report_path

    if report.tamper_map is not None:
        overlay_path = out / f"{stem}_overlay.png"
        Image.fromarray(overlay_heatmap(original, report.tamper_map)).save(overlay_path)
        paths["overlay"] = overlay_path

    for check in report.checks:
        for name, heat in check.evidence.items():
            evidence_path = out / f"{stem}_evidence_{name}.png"
            Image.fromarray(heatmap_rgb(heat)).save(evidence_path)
            paths[f"evidence_{name}"] = evidence_path
    return paths


def save_restore(
    result: RestoreResult, out_dir: str | Path, stem: str = "restored"
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "image": out / f"{stem}.png",
        "mask": out / f"{stem}_mask.png",
        "report": out / f"{stem}_report.json",
    }
    Image.fromarray(result.image).save(paths["image"])
    Image.fromarray((np.clip(result.mask, 0, 1) * 255).astype(np.uint8)).save(paths["mask"])
    paths["report"].write_text(
        json.dumps(result.report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return paths
