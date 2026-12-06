from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CheckResult:
    key: str
    name: str
    score: float
    weight: float
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "score": round(float(self.score), 4),
            "weight": self.weight,
            "summary": self.summary,
            "details": _jsonable(self.details),
        }


@dataclass
class AnalysisReport:
    path: str
    width: int
    height: int
    format: str
    probability: float
    verdict: str
    confidence: str
    summary: str
    checks: list[CheckResult]
    metadata: dict[str, Any] = field(default_factory=dict)
    tamper_map: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "format": self.format,
            "probability": round(float(self.probability), 4),
            "verdict": self.verdict,
            "confidence": self.confidence,
            "summary": self.summary,
            "checks": [check.to_dict() for check in self.checks],
            "metadata": _jsonable(self.metadata),
            "notes": self.notes,
            "tags": self.tags,
        }


@dataclass
class RestoreOptions:
    strength: float = 0.8
    tone_strength: float = 0.8
    texture_strength: float = 0.8
    seed: int = 7


@dataclass
class RestoreResult:
    image: np.ndarray
    mask: np.ndarray
    report: dict[str, Any]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value

