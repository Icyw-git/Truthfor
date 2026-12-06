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

### Linux 一键配置

先安装 NVIDIA 驱动、Python 和 `uv`，然后在仓库根目录执行：

```bash
bash scripts/bootstrap_gpu.sh
```

脚本把虚拟环境、uv 缓存、PyTorch 权重缓存全部放在项目目录，不修改系统 Python。
脚本会先检查镜像已有的 CUDA PyTorch，能使用就直接复用，不重复下载。
AutoDL 可将 `PYTHON_BIN=/root/miniconda3/bin/python` 传给脚本。
没有可用 PyTorch 时默认 CUDA 索引为 `cu128`；若驱动要求其他版本，显式指定官方索引，例如：

```bash
CUDA_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/bootstrap_gpu.sh
```

若显示 `CPU-only PyTorch installed` 或 `torch.cuda.is_available() == False`，先修环境，不要继续训练。

## SwanLab 训练记录

默认 `tracking.mode: offline`，仅在实验目录记录，不上传。不会上传原始人脸、图片路径或数据集内容。
如需同步 loss、验证 AP、学习率、吞吐和显存到 SwanLab：

```bash
uv pip install --python .venv/bin/python swanlab  # 新环境已随 requirements 安装
read -s SWANLAB_API_KEY; export SWANLAB_API_KEY
.venv/bin/python -m truthfor.training.train --config configs/detector_v1_pilot.yaml --device cuda --tracking online
```

API Key 只放在 shell 环境，不写入 YAML、命令参数、Git 或 SwanLab 配置。
`--tracking offline` 或 `local` 用于无密钥调试，`--tracking disabled` 完全关闭。
运行 `TRACKING=online bash scripts/run_pilot.sh configs/ffhqr_v1_pilot.yaml` 可把试训同步到 SwanLab；密钥仍需先读取到 shell 环境。

## FFHQR 配对小样本

这条路径只训练整体专业修图 `presence`，不把专业修图映射成四项操作或强度。
它复用同一个 MobileNetV3-Small 和整体输出头；四个操作标签保持 `null`，所以不会产生四类 AP。
FFHQ 与 FFHQR 均限非商业用途，需保留作者署名和许可；详见 `docs/DATA_RECIPE.md`。
大数据集的镜像、多线程分段和断点续传命令见 `docs/DOWNLOADS.md`。

先获取官方 `ffhq-dataset-v1.json` 和 FFHQ 许可，保存为 `data/ffhq_meta/`。导入器按需流式扫描 JSON，只保留训练、验证和测试各自候选范围的元数据，避免在 2 GB 无卡环境中把整个 JSON 展开到内存。
官方下载器见 https://github.com/NVlabs/ffhq-dataset 。AutoDL 直连 Google Drive 超时时，
可以使用已经核对过官方像素 MD5 的镜像读取无损 WebP 原图分片，并重新保存为 PNG。

```bash
curl -L --retry 2 --connect-timeout 10 --max-time 180 \
  https://hf-mirror.com/datasets/student/FFHQ/resolve/main/ffhq-dataset-v1.json \
  -o data/ffhq_meta/ffhq-dataset-v1.json
curl -L https://raw.githubusercontent.com/NVlabs/ffhq-dataset/master/LICENSE.txt \
  -o data/ffhq_meta/LICENSE.txt
.venv/bin/python -m truthfor.training.ffhqr \
  --metadata data/ffhq_meta/ffhq-dataset-v1.json \
  --train 128 --validation 32 --test 40 \
  --original-base-url https://hf-mirror.com/datasets/gaunernst/ffhq-1024-wds/resolve/main \
  --retouched-cache-dir data/cache
```

每个官方划分从前 1,000 个可用索引中按顺序抽取，避免管线试训反复扫描大 tar；测试集默认仅 40 对，不能代表完整测试性能。
下载器按分片读取，不保存整个原图/修图 tar；同一原图分片仅拉取一次。
若 `data/cache` 已有 `ffhqr.partN.tar`，修图端直接从本地 tar 按成员读取，不再重复走远程扫描。
每个配对校验官方文件/像素 MD5、尺寸、SHA-256 和作者许可，记录于 `data/ffhqr_pairs.provenance.json`。
中断后重跑会跳过已校验文件；已存在但校验不匹配的文件会拒绝使用，不会静默覆盖。

```bash
.venv/bin/python -m truthfor.training.preflight \
  --config configs/ffhqr_v1.yaml \
  --output configs/ffhqr_v1_pilot.yaml \
  --max-train-samples 256
TRACKING=online bash scripts/run_pilot.sh configs/ffhqr_v1_pilot.yaml
```

`data/manifests/ffhqr_pairs.jsonl` 的 `pair_path` 指向另一版本，供后续配对还原研究使用。
这批数据不代表大眼、瘦脸、磨皮、美白的专项训练集；RetouchingFFHQ 仍需另行官方申请。

### 数据检查与生成试训配置

在 `configs/detector_v1.yaml` 中确认 `dataset.root` 和 `dataset.manifest`，清单内使用相对 `root` 的图片路径。
准备好数据后执行：

```bash
.venv/bin/python -m truthfor.training.preflight \
  --config configs/detector_v1.yaml \
  --output configs/detector_v1_pilot.yaml \
  --max-train-samples 2000
```

该命令检查文件存在性、图片解码、标签范围、同一原图跨 split 泄漏、各操作/强度分布、外部测试集隔离和 CUDA。
不会修改图片或覆盖已存在的试训配置。通过后自动生成 `2000` 张、`2` 轮、`cuda` 的试训配置。
它不会伪造缺失标签，也不能替代人工抽查人脸对齐、配对正确性和数据许可。

### 小范围试训

```bash
bash scripts/run_pilot.sh
```

有 `tmux` 时自动在会话中运行；重新连接后用 `tmux attach -t truthfor-pilot` 查看。
检查 `runs/detector_pilot/history.json`、`runs/pilot.log` 和 `nvidia-smi`。
试训用于发现路径、显存、吞吐、NaN 和验证集错误，不用来选择最终模型或宣传精度。

若显存不足，把生成的 `configs/detector_v1_pilot.yaml` 中 `batch_size` 从 24 降到 16 或 8，并按比例提高 `gradient_accumulation`。
试训成功后，正式首轮建议约 24,000 张、20 轮，独立输出到 `runs/detector_v1`。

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

## FAL 教师后训练与蒸馏

FALdetector 是公开可用的 Photoshop Face-Aware Liquify 检测器。global 分支是 DRN-C-26，约 20.6M 参数，输入按 400 短边缩放；local 分支还要输出全分辨率形变场，更重。它只在大眼、瘦脸这类几何形变上可信，没有磨皮和美白监督，不能直接当成四类检测器。

权重放在 Dropbox，AutoDL 直连会超时。脚本改走 HF 镜像，并用 8 路分段下载：

```bash
bash scripts/fetch_fal_teacher.sh
```

后训练教师时，把 `global.pth` 的 DRN-C-26 trunk 接到四项强度头和 presence 头上，再用我们的清单微调。模板是 `configs/fal_teacher_v1.yaml`：

```bash
.venv/bin/python -m truthfor.training.train --config configs/fal_teacher_v1.yaml --device cuda
```

只有教师训练集中实际出现过的任务才会参与蒸馏，覆盖率会随 checkpoint 保存。原始 FAL 权重只能用于初始化：新接的四项头是随机的，不能直接做教师。先用真实标签后训练教师，再从教师 `best.pt` 蒸馏；FAL 没有磨皮、美白或四类强度标签。

蒸馏到 1.08M 的 MobileNetV3-Small：

```bash
.venv/bin/python -m truthfor.training.train --config configs/distill_v1.yaml --device cuda
```

`distillation.alpha` 控制软标签占比，`temperature` 控制软化程度，`unlabeled_weight` 控制未知标签样本的蒸馏权重。`hard_loss` 和 `kd_loss` 会分别写入 `history.json` 和 SwanLab，用来判断教师是否真的带来增益。教师只做前向，不参与优化，也不会写进学生 checkpoint。

容量判断：1.08M 适合作为整体 presence 和四项粗粒度强度的首选学生，但尚无真实数据证明“足够”。磨皮依赖毛孔级高频纹理，`384×384` 下采样本身就会丢信息，不能只靠增加参数解决。先跑同一数据、同一划分的 `detector_v1`（无蒸馏）和 `distill_v1` 对照；若学生某项 AP 比教师低 3 个点以上，再试 MobileNetV3-Large 或原生 `256×256` 图块分支，不预先宣称蒸馏一定提升精度。

## 评估纪律

FAL 始终只用于外部液化测试，不参与训练、阈值拟合、数据配方选择或 INT8 校准。
完整测试集的结果不得与小子集基线直接比较。
还原只在确认原始图与修图图真实配对的数据上报告 PSNR/SSIM；生成纹理不等于恢复原始纹理。
