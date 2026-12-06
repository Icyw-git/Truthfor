from __future__ import annotations

import cv2
import numpy as np

from ..types import CheckResult
from ..visualize import normalize01


def _autocorrelation_peak(residual: np.ndarray) -> float:
    data = residual - residual.mean()
    spectrum = np.fft.rfft2(data)
    autocorr = np.fft.irfft2(spectrum * np.conj(spectrum), s=data.shape)
    autocorr = autocorr / (autocorr[0, 0] + 1e-6)
    lags = np.concatenate([autocorr[0, 2:17], autocorr[2:17, 0]])
    if lags.size == 0:
        return 0.0
    return float(np.max(np.abs(lags)))


def resampling_evidence(gray: np.ndarray) -> tuple[float, np.ndarray, dict[str, float]]:
    highpass = gray - cv2.GaussianBlur(gray, (0, 0), 1.15)
    variance = cv2.boxFilter(highpass * highpass, -1, (7, 7))
    autocorr = _autocorrelation_peak(highpass)

    metrics = {"autocorr_peak": round(autocorr, 3)}
    score = float(np.clip(0.38 + (autocorr - 0.05) * 2.0, 0.0, 0.9))
    heat = normalize01(variance, 5, 99)
    return score, heat, metrics


def analyze_resampling(gray: np.ndarray) -> CheckResult:
    score, heat, metrics = resampling_evidence(gray)
    summary = (
        "残差方差存在周期性峰值，符合缩放/液化/自由变换后的插值特征"
        if score >= 0.62
        else "未发现明显的重采样周期信号"
    )
    return CheckResult(
        key="resample",
        name="重采样与几何变换",
        score=score,
        weight=0.10,
        summary=summary,
        details=metrics,
        evidence={"resample": heat},
    )
