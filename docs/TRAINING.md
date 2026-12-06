# 训练前准备

## 当前状态

轻量训练与导出流程已可运行，但真实主训练数据尚未取得，当前没有训练好的新检测器。
此前核对的官方检查点只是研究参照，未接入应用，本机副本已随下载数据一起清理。

- 模型：MobileNetV3-Small，约 108 万参数，ImageNet 初始化。
- 输入：已定位并对齐的人脸，保持比例缩放并补边到 `384×384`；不限制原照片尺寸。
- 输出：四种修图各自 `0/1/2/3` 强度，以及整体修图辅助输出。
- 本地部署：ONNX Runtime CPU 可运行；INT8 需要后续真实校准集与精度验证。

## 硬件

24 GB 显存足以运行当前 `384` 输入的基线，并有空间做原分辨率图块分支。
不必为了最终本地检测购买高端推理卡：训练可以使用独立显卡，部署模型只保留轻量 CPU/ONNX 版本。
当前机器无 CUDA，只完成了小尺寸合成数据 CPU 冒烟测试，不能外推真实训练时长。

- 显卡：支持 CUDA 的 NVIDIA 卡，24 GB 显存优先；首组基线也可用 12–16 GB 降 batch 运行。
- 内存：建议 32 GB，大数据与多 worker 预处理建议 64 GB。
- 硬盘：下载数据清理后本机 D 盘约 112 GiB 可用；大数据仍放在 GPU 主机本地 NVMe。
- 数据策略：保留一份主数据，不默认缓存解码图片；每个实验只保存 `best.pt` 和 `last.pt`。

## 显卡到位后

先按显卡驱动的 CUDA 兼容性安装 PyTorch 官方轮子，不要盲目安装最新 CUDA toolkit。
下面的 `cu128` 是示例索引，不是对所有显卡的固定要求：

```powershell
$env:UV_CACHE_DIR='D:\Truthfor\.uv-cache'
$env:TORCH_HOME='D:\Truthfor\models\torch'
uv pip install --python .\.venv\Scripts\python.exe --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

检查通过后先跑小规模真实训练，再逐步增大 batch；AMP 只在 CUDA 上启用。

```powershell
# 主数据到位后先核对清单、数据分布、人脸对齐和许可
.\.venv\Scripts\python.exe -m truthfor.training.train --config configs/detector_v1.yaml --device cuda

# 从同一实验的 last.pt 继续；先增加配置中的 epochs
.\.venv\Scripts\python.exe -m truthfor.training.train --config configs/detector_v1.yaml --resume runs/detector_v1/last.pt

# 导出并验证不同张量尺寸
.\.venv\Scripts\python.exe -m truthfor.training.export runs/detector_v1/best.pt
.\.venv\Scripts\python.exe -m truthfor.training.benchmark --device cpu --size 384 --checkpoint runs/detector_v1/best.pt
```

训练日志写入 `history.json`，选择指标是各已标注且有正负两类的操作之宏平均 AP。
未知标签不会参与该任务损失；只有四项都已知时才训练整体修图辅助输出。

数据放在 GPU 主机时，在配置中设置 `dataset.root`，清单内使用相对图片路径。
当前参数审计、数据优先级和时间估算见 `docs/EXPERIMENT_PLAN.md`。

## 评估纪律

FAL 始终只用于外部液化测试，不参与训练、阈值拟合、数据配方选择或 INT8 校准。
完整测试集的结果不得与小子集基线直接比较。
还原只在确认原始图与修图图真实配对的数据上报告 PSNR/SSIM；生成纹理不等于恢复原始纹理。
