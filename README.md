# TruthFor

照片修图检测与近似还原工具。它把“检测”和“还原”拆成两件事：

- **检测**：多证据融合，输出修图概率、逐项证据、可疑区域热力图。
- **还原**：只做近似反推与纹理重建，输出会明确标注为 AI/算法推测，不冒充原始像素。

## 能力边界

检测是概率判断，不是司法结论。单张经过社交平台二次压缩的图片，证据会明显减弱。
还原无法恢复被覆盖的原始像素：

- 美白/提亮可以用局部色调反推做近似；
- 磨皮抹掉的毛孔只能用匹配噪声重新合成；
- 瘦脸/拉腿的变形场未知，本工具不做几何“复原”；
- 生成式重绘的内容无法反推。

方法细节与可行性边界见 [docs/METHOD.md](docs/METHOD.md)。

## 安装

项目使用独立虚拟环境，依赖不会装进系统 Python：

```powershell
$env:UV_CACHE_DIR='D:\Truthfor\.uv-cache'
uv venv .venv --python D:\Anaconda\python.exe
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

## 使用

```powershell
# 检测
.\.venv\Scripts\python.exe -m truthfor.cli analyze .\samples\retouched.jpg --out .\outputs

# 还原（近似）
.\.venv\Scripts\python.exe -m truthfor.cli restore .\samples\retouched.jpg --out .\outputs --strength 0.8

# 生成演示样本并跑通全流程
.\.venv\Scripts\python.exe -m truthfor.cli demo --out .\outputs

# 图形界面
.\.venv\Scripts\python.exe -m streamlit run truthfor\app.py
```

## 检测项

| 检查 | 说明 | 权重 |
|---|---|---|
| 元数据 | 软件标签、XMP 编辑痕迹、EXIF 缩略图与主图不一致、C2PA 存在性 | 0.24 |
| 皮肤纹理 | 皮肤区域高频能量相对同亮度非皮肤区域是否异常偏低 | 0.20 |
| 噪声一致性 | 分块噪声强度是否局部塌陷，磨皮/修补的典型痕迹 | 0.18 |
| 重采样 | 高通残差 2–16 px 自相关峰值，缩放/液化/自由变换的痕迹 | 0.10 |
| 色调 | 皮肤是否过亮、过低饱和、高光裁切 | 0.12 |
| JPEG | 分块效应与双压缩线索 | 0.08 |
| ELA | 重压缩误差水平分析，定位局部差异 | 0.08 |

每一项输出 0–1 分数，0.5 表示中性。最终概率由加权证据经 logistic 校准得到；
强元数据证据（例如 `Software=Meitu`）会单独抬高结论。

## 输出

`analyze` 会写出：

- `report.json`：完整报告；
- `overlay.png`：原图 + 可疑区域热力图；
- `evidence_*.png`：各项证据图。

`restore` 会写出：

- `restored.png`：近似还原结果；
- `restore_mask.png`：实际处理的区域；
- `restore_report.json`：处理前后指标与免责声明。

## 开发

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check truthfor tests
```

测试用合成样本验证：已知的美白 + 磨皮 + 局部液化图应被判为高概率修图；
干净 PNG 应保持低概率；还原后皮肤区域高频能量应上升。

## 轻量模型训练准备

数据角色、真实数据授权和尺寸处理见 `docs/DATA_RECIPE.md`；远程镜像、多线程下载和断点续传见 `docs/DOWNLOADS.md`；显卡安装、训练、续训与 ONNX 导出见 `docs/TRAINING.md`。
训练骨架已通过合成小清单的 CPU 测试，但主训练数据尚未获得，目前不能声称已训练出可用的新检测器。

```powershell
.\.venv\Scripts\python.exe -m truthfor.training.train --config configs/detector_v1.yaml --smoke --device cpu
.\.venv\Scripts\python.exe -m truthfor.training.export runs/detector_v1/best.pt
```

`--smoke` 需要清单中已有 train/validation 图片；它只用少量图片验证流程，不是性能实验。

## 目录

```text
truthfor/
  analyze.py          证据融合与结论
  forensics/          元数据、ELA、JPEG、重采样、噪声、皮肤、色调
  restore/            色调反推与纹理重建
  app.py              Streamlit 界面
  cli.py              命令行
  samples.py          可复现的合成评测样本
tests/
docs/METHOD.md
```

