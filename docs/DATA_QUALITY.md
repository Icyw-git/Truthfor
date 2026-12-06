# 自动数据质检

质检不修改标签、不删除原图，输出 `accepted.jsonl`、`rejected.jsonl`、逐图指标和 `review.html`。训练使用 accepted 清单，淘汰清单用于抽查误杀和修正配对。

```bash
.venv/bin/python -m truthfor.training.quality \
  --manifest data/manifests/mirrorppr_eye.jsonl \
  --data-root data \
  --output-dir data/quality/mirrorppr_eye
```

## 自动指标

- 单图：尺寸、像素数、Laplacian 清晰度、曝光均值、欠曝/过曝裁切比例、SHA-256。
- 配对：SSIM、平均像素差、有效改变区域比例、边缘 IoU、光流位移、前后清晰度比。
- 淘汰：尺寸不足、空白/严重模糊、严重曝光裁切、无法解码、配对尺寸不一致、明显错位、无有效变化、过大且低相似的变化。
- 报告：按原因统计淘汰数量、重复文件摘要、前 100 个淘汰样本的可视化复核页。

这些规则只负责工程质量和明显配对错误，不替代人脸对齐检查、操作标签验证和人工抽检。阈值集中在 `truthfor/training/quality.py`，应先用一小批数据统计调整，不能靠测试集标签调阈值。

## 自建数据配方

| 目标 | 首选来源 | 进入训练的标注方式 |
|---|---|---|
| 大眼、脸部形变 | MirrorPPR professional 单操作配对 | 保留操作名；只给语义明确的操作标签 |
| 整体专业修图 | FFHQ / FFHQR 同底片配对 | `presence=0/1`，四项保持未知 |
| 专家调色与逆参数 | MMArt-PPR10k / PPR10K | 保存 XMP；按参数筛选调色任务，不自动等同美白 |
| 磨皮、美白专项 | 同一原图经单项 API/软件、多个强度生成 | 记录工具、参数、操作组合，人工抽检后分级 |
| 困难负样本 | 合法 JPEG/WebP、缩放、色调、HDR 摄影 | 只改变增强记录，不改成修图正样本 |

自建数据按原图 `group_id` 划分；同一原图的操作、强度、压缩版本不能跨 split。外部测试集不参与清洗阈值选择、训练或蒸馏。

## 训练前顺序

1. 导入数据，保存来源、工具参数和原始清单。
2. 运行自动质检，查看淘汰页，修正真正错误的配对。
3. 对 accepted 清单按任务和强度分层抽样，检查重复与组泄漏。
4. 运行 `truthfor.training.preflight`，进行小规模真实数据试训。
5. 使用独立测试报告 AP、误报、跨压缩性能；配对还原另报 PSNR/SSIM。
