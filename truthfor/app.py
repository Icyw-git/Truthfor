from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from truthfor.analyze import analyze_image
from truthfor.imageio import read_image
from truthfor.restore.pipeline import restore_image
from truthfor.types import RestoreOptions
from truthfor.visualize import heatmap_rgb, overlay_heatmap

st.set_page_config(page_title="TruthFor · 修图检测", page_icon="🔎", layout="wide")

st.title("TruthFor · 照片修图检测与近似还原")
st.caption(
    "检测输出概率与证据图；还原是算法重建，不承诺恢复原始像素。"
)


def _materialize(data: bytes, suffix: str) -> str:
    handle, path = tempfile.mkstemp(suffix=suffix or ".png")
    with os.fdopen(handle, "wb") as file:
        file.write(data)
    return path


@st.cache_data(show_spinner=False)
def run_analysis(data: bytes, filename: str) -> dict:
    path = _materialize(data, Path(filename).suffix)
    try:
        bundle = read_image(path)
        report = analyze_image(path)
        evidence = {
            f"{check.name}:{name}": heat.tolist()
            for check in report.checks
            for name, heat in check.evidence.items()
        }
        return {
            "report": report.to_dict(),
            "rgb": bundle.rgb.tolist(),
            "tamper_map": report.tamper_map.tolist() if report.tamper_map is not None else None,
            "evidence": evidence,
        }
    finally:
        os.unlink(path)


@st.cache_data(show_spinner=False)
def run_restore(data: bytes, strength: float, tone: float, texture: float, seed: int) -> dict:
    path = _materialize(data, ".png")
    try:
        bundle = read_image(path)
        result = restore_image(
            bundle.rgb,
            RestoreOptions(
                strength=strength, tone_strength=tone, texture_strength=texture, seed=seed
            ),
        )
        return {
            "image": result.image.tolist(),
            "mask": result.mask.tolist(),
            "report": result.report,
        }
    finally:
        os.unlink(path)


def _png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


uploaded = st.file_uploader("上传照片", type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"])
if not uploaded:
    st.info("上传一张照片开始。所有计算在本机进程内完成。")
    st.stop()

data = uploaded.getvalue()
with st.spinner("正在做多证据检测…"):
    result = run_analysis(data, uploaded.name)

report = result["report"]
original = np.asarray(result["rgb"], dtype=np.uint8)

columns = st.columns(3)
columns[0].metric("修图概率", f"{report['probability']:.0%}")
columns[1].metric("结论", report["verdict"])
columns[2].metric("置信度", report["confidence"])
st.caption(f"可能类型：{'、'.join(report['tags'])}")

st.progress(min(max(report["probability"], 0.0), 1.0))

tabs = st.tabs(["检测结论", "证据图", "近似还原"])

with tabs[0]:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("原图")
        st.image(original, use_container_width=True)
    with right:
        st.subheader("可疑区域叠加")
        if result["tamper_map"] is not None:
            overlay = overlay_heatmap(original, np.asarray(result["tamper_map"], dtype=np.float32))
            st.image(overlay, use_container_width=True)
        else:
            st.info("没有足够的局部证据生成热力图。")

    frame = pd.DataFrame(
        [
            {
                "检查项": check["name"],
                "分数": round(check["score"], 3),
                "权重": check["weight"],
                "说明": check["summary"],
            }
            for check in report["checks"]
        ]
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)
    for note in report["notes"]:
        st.caption(f"• {note}")

with tabs[1]:
    evidence = result["evidence"]
    if not evidence:
        st.info("没有可展示的证据图。")
    for key, values in evidence.items():
        st.subheader(key.split(":")[0])
        st.image(heatmap_rgb(np.asarray(values, dtype=np.float32)), use_container_width=True)

with tabs[2]:
    st.warning(
        "还原只做近似反推与纹理重建：美白可部分逆转，磨皮纹理是合成的；"
        "液化、拉腿和生成式重绘无法恢复。结果不能作为原始照片证据。"
    )
    with st.sidebar:
        st.header("还原参数")
        strength = st.slider("总强度", 0.0, 1.0, 0.8, 0.05)
        tone = st.slider("色调反推", 0.0, 1.0, 0.8, 0.05)
        texture = st.slider("纹理重建", 0.0, 1.0, 0.8, 0.05)
        seed = st.number_input("随机种子", 0, 9999, 7, 1)

    with st.spinner("正在重建…"):
        restored = run_restore(data, strength, tone, texture, int(seed))
    restored_image = np.asarray(restored["image"], dtype=np.uint8)
    mask = np.asarray(restored["mask"], dtype=np.float32)

    left, right, third = st.columns(3)
    left.image(original, caption="原图", use_container_width=True)
    right.image(restored_image, caption="近似还原", use_container_width=True)
    third.image((np.clip(mask, 0, 1) * 255).astype(np.uint8), caption="处理区域", use_container_width=True)

    st.json(restored["report"])
    st.download_button(
        "下载还原 PNG",
        data=_png_bytes(restored_image),
        file_name=f"{Path(uploaded.name).stem}_restored.png",
        mime="image/png",
    )

st.download_button(
    "下载检测报告 JSON",
    data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
    file_name=f"{Path(uploaded.name).stem}_report.json",
    mime="application/json",
)
