# 自建修图数据集

目标是用可复现的配对生成替代四类精标数据的缺口，同时把平台对比图作为弱标注补充。两条来源不能混成同一种标签。

## 1. 精标配对生成

输入是已下载的人脸原图目录，输出是原图、单项/组合编辑、操作强度、来源参数、分组清单和自动质检结果。MediaPipe Face Landmarker 负责单脸定位，眼部、下颌和皮肤区域分别施加局部编辑；不会把整张图片直接拉伸成人脸训练输入。

```bash
.venv/bin/python -m truthfor.datagen.build \
  --source-dir data/ffhq_negatives \
  --data-root data \
  --limit 100 --variants 16
```

`--variants 16` 的固定配方：前 12 张是四个操作各自的 1/2/3 级，之后是干净副本与随机组合。增加数量可覆盖更多组合；每项 `labels` 顺序为 `[大眼, 瘦脸, 磨皮, 美白]`。编辑参数固定为可复现的三档，保存于 `generation` 和 provenance，不把任意商业 App 的视觉强度当作同一标度。

```bash
.venv/bin/python -m truthfor.training.quality \
  --manifest data/manifests/selfbuilt.jsonl --data-root data \
  --output-dir data/quality/selfbuilt
```

训练用 `data/quality/selfbuilt/accepted.jsonl`。这些标签表示“本生成器的操作与参数”，不是对任意真实 App 修图强度的普适标定。训练后必须在独立真实修图数据上验证，不能只报告同一生成分布上的精度。

## 2. 平台对比图弱标注

按平台规则收集有授权的作者公开对比图，保存原链接、作者、采集日期和原始文件。不要把水印区域、拼图边框或不同照片当成修图配对。

整理为相同尺寸的 `样例_before.jpg` 与 `样例_after.jpg`，放入同一目录。before 必须是修图前，after 必须是修图后，不能仅凭图片左右位置猜测。

```bash
.venv/bin/python -m truthfor.datagen.pairs \
  --pair-dir data/raw_web_pairs --data-root data
```

管线用 SIFT + RANSAC 估计全局相似变换，将对齐后的配对、光流/边缘/纹理质量写入清单。通过者只标 `presence=0/1`，四项均为 `null`。平台图的“变大眼”“变白”等标题只能作为待复核候选，不能直接变成四项强度真值。

若已有 `data/web_references.json`，可直接执行 `python -m truthfor.datagen.web --metadata data/web_references.json --data-root data`。它会下载指定公开图、按拼图布局拆分，先尝试人脸关键点配准，再进入上述质检。构图不同的人脸可能只能作为弱参考，不能强行当作同底片精标。

若要纳入四类精标，可在平台 after 上检查差异区域，用 `operators.py` 的反向参数拟合估计强度；但需以独立人工分级校准后才能标记为真实强度。当前版本不自动生成这类伪精标。

## 3. 推荐训练配方

- 精标生成配对：负责四项分类和强度监督。
- MirrorPPR 单操作：负责真实几何编辑补充。
- FFHQR 和平台弱配对：负责整体修图与跨域泛化。
- 磨皮/美白真实测试：另留少量人工核验配对，不参与生成和训练。
- 每一原图及其所有编辑、压缩版本共享 `group_id`，不跨 train/validation/test。

先训练 `overall + eye + geometry`，随后逐步启用 smoothing/whitening，比较加入平台弱配对前后的外部 AP 和误报率，避免弱标注噪声淹没精标。
