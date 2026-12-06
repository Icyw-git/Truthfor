# 训练数据配方

## 数据角色

| 数据 | 用途 | 状态与限制 |
|---|---|---|
| RetouchingFFHQ | 主训练集，四种操作、四个强度 | 需按官方流程申请，不接受来历不明镜像 |
| MirrorPPR47M | 结构修图补充：大眼、瘦脸/轮廓、鼻口、身体比例 | HF 公开；全量约 522 GB，只能按元数据和 ID 选子集 |
| SimFace-100 | 结构修图独立测试 | 约 1.24 GB；只测试，不训练、不调参 |
| FALdetector validation | 外部液化泛化测试 | 3,003 个文件；仅测试，不训练、不调参；本机副本已清理 |
| FFHQR | 整体专业修图检测、配对还原研究 | 非商业 CC BY-NC-SA 4.0；官方 split，精选子集，保留作者许可 |
| PPR10K | 专家人像润饰、色调检测、逆参数/还原研究 | 11,161 RAW、3 位专家；仅非商业研究，不含四类强度标签 |
| MDRF / ND-IIITD | 独立人工修图泛化测试 | 需机构签署数据协议，不可直接公开下载 |
| HDR+ | 真实 HDR/降噪困难负样本 | 只用最终 JPEG，CC BY-SA；完整集很大，先取少量场景 |
| PIXEND | 人工质量检查 | 许可证明确禁止未经许可训练，不进入训练清单 |
| HGFR | 痘/痣/斑等皮肤瑕疵辅助 | 论文称将公开，未找到明确下载入口；不能当作真实精度主证据 |
| 自制合成图 | 单元测试、已知前向模型的可逆性测试 | 不作为真实世界精度证据 |

FAL 文件名核对结果：`modified` 与 `reference` 同名，是修图后图像与形变场的配对；`original` 只保证各来源（Flickr/OpenImage）的类别与数量，不与 `modified` 同名对应。
因此 FAL 当前只用于检测泛化，不计算还原 PSNR/SSIM，也不制作伪配对还原训练样本。

官方链接：

- RetouchingFFHQ：https://github.com/yingqichao/retouching_FFHQ_detection
- MirrorPPR47M：https://huggingface.co/datasets/SJTU-DENG-Lab/MirrorPPR47M
- MirrorPPR 代码与构造脚本：https://github.com/SJTU-DENG-Lab/MirrorPPR
- SimFace-100：https://huggingface.co/datasets/SJTU-DENG-Lab/SimFace-100
- FALdetector：https://github.com/PeterWang512/FALdetector
- FFHQR：https://github.com/skylab-tech/ffhqr-dataset
- PPR10K：https://github.com/csjliang/PPR10K
- MDRF / ND-IIITD：https://cvrl.nd.edu/projects/data/
- HDR+：https://hdrplusdata.org/dataset.html

### 数据优先级

1. **RetouchingFFHQ**：四类操作和强度主训练的唯一首选；官方申请表明确仅限学术用途，需要发送至指定复旦邮箱。
2. **MirrorPPR47M professional**：目前最有价值的几何补充。face 元数据有 164,986 条单操作记录、3,789 张源图、22 种原子操作；operation_id 带 `:100`/`:-100` 方向，可用于大眼、瘦脸/下颌/太阳穴等结构检测。它是单操作图块，不应直接伪造成四类强度标签；先做辅助任务或专用形变检测头。
3. **FFHQR**：公开可下载的真实整体修图配对，用于整体专业修图检测和配对还原；与 FFHQ 可能共享底片，必须按同一 `group_id` 隔离。
4. **PPR10K**：XMP 参数有助于研究全局色调和逆参数；不把整体风格修图误标成磨皮，也不要把代码 Apache-2.0 当数据许可。
5. **SimFace-100 / FALdetector / MDRF / ND-IIITD**：保留为独立测试；MDRF 为 1,200 原图 + 2,400 修图，ND-IIITD 为 2,600 原图 + 2,275 修图，不适合替代主训练。
6. **MIT-Adobe FiveK / DPED**：可作为真实摄影、HDR、专家调色的困难负样本/辅助任务，不能当四类修图的弱标签正样本。

下载方式和实测速度见 `docs/DOWNLOADS.md`。MirrorPPR 全量 522 GB、FFHQR 每包 13.2 GB，50 GB 数据盘只能保存精选子集，不能整库缓存。

不优先使用换脸、Deepfake、纯生成图、带水印截图或商业数据商样例训练；它们不能提供当前四类操作的可信标签。

## 标签

统一顺序为 `[大眼, 瘦脸, 磨皮, 美白]`，每项为 `0/1/2/3`。
四个任务是**独立多标签**：同一张图可以同时大眼、瘦脸、磨皮和美白，不能改成互斥四分类。
每个正标签的 `1/2/3` 表示该操作的强度，整体修图标签由任一操作大于零得到。
不确定的标签必须为 `null`，对应损失忽略，不能把“不知道”当作未修图。
可选 `presence` 字段只表示整体专业修图二分类，取值为 `0/1/null`。
FFHQR 的 `presence` 来自其真实配对角色，四项仍为 `[null, null, null, null]`，不能推成四项强度。
显式 `presence` 与四项全知标签冲突时，清单检查直接拒绝。
FAL 液化数据的标签为 `[null, 1, null, null]`；它只标注瘦脸/形变，其他三项仍然是未知。
`presence` 辅助损失只在四项都已知时计算，避免把 FAL 的磨皮/美白未知项错当成干净。

## 划分

- 按 `group_id`（原始照片/人物源）分组，禁止同一原图的不同版本跨训练、验证和测试。
- RetouchingFFHQ 主训练：先使用 `single` 和 `dual` 操作；验证少量加入 `three/four`。
- 测试 API 按源隔离：Megvii/Tencent 训练，Alibaba 作为跨 API 测试。
- FALdetector 只生成 `external_test` 清单。
- 训练完成后测试集只用于最终报告，不根据测试结果反复修改配方。

## 批次配方

初始有效 batch size 为 48（24 × 累积 2）。以下是获得 RetouchingFFHQ 后制作主清单时的**目标采样比例**，并非当前已经下载的数据分布：

- 40% 真实商业 API 单项修图；
- 25% 真实商业 API 多项修图；
- 25% 原始未修图；
- 10% 从原图在线生成的合法增强困难负样本。

RetouchingFFHQ 到位前，pilot 可以先用 FFHQR 整体配对 + FFHQ 干净负样本验证管线；它不能产出四类 AP。
MirrorPPR professional 只用于结构辅助实验，不能把 `high_mouth`、`nose_longer` 等操作映射成磨皮或美白。

每项操作和强度使用分层采样，不让“是否修图”与某一种色调或压缩格式绑定。
主清单生成器必须保证各分层有去重后的真实样本，禁止用重复抽样伪造数据比例；抽样权重由 `sample_weight` 表示，不由重复路径表示。
训练端已支持 `sample_weight` 加权随机采样；每个 batch 的概率组合来自该项权重，每轮仍抽 `N` 次。
清单中的四种操作必须分别设权重，保证大眼、瘦脸、磨皮、美白及强度均有覆盖；不应仅靠 clean/single/multi 三类配额。
训练代码已对正负样本以 50% 概率在线施加合法后处理；不使用随机几何变形作为负样本。
“10% 困难负样本”是上述概率增强的目标组成，不是独立把标签改成正样本，也不会重复读入图片。

## 合法后处理

- JPEG 65–100、WebP 65–100；
- 0.65–1.5 倍缩放再恢复输入尺寸；
- 全局曝光/对比度/白平衡；
- 轻度相机式降噪、锐化；
- Ultra HDR 文件保留为单独的来源标签，不当作篡改。

ELA 和二次 JPEG 是文件历史信号，不进入神经网络的修图正标签。

## 输入尺寸

- 原始照片尺寸不固定；训练前先生成或读取**对齐人脸裁剪**，不能直接把任意整张照片当作人脸训练样本。
- `384×384` 是人脸全局分支的网络输入，不是对原照片尺寸的限制；保持宽高比缩放，再补边，不拉伸人脸。
- 训练与验证都使用相同的 ImageNet 归一化；补边区域归一化后接近零。
- 该分支可能丢失毛孔等微弱细节，因此不能宣称保留原分辨率。后续 `detector_patch` 另行读取原图 `256×256` 图块，与全局分支融合。
- ONNX 导出允许不同固定输入尺寸；同批次仍使用统一张量尺寸，批量图像各自先完成裁剪和 letterbox。

## 首组实验

1. `detector_v1`：384 全局人脸分支，四项多标签输出。
2. `detector_v1_invariant`：加入上述困难负样本，比较跨压缩性能。
3. `detector_patch`：增加原分辨率 256 图块分支，评估磨皮提升与成本。
4. `restore_tone`：已知曲线的参数拟合，只在配对数据上评估。
5. `restore_unet`：获得足够授权配对数据后训练，不使用合成纹理指标代替真实 PSNR/SSIM。

优先保留跨压缩和跨 API 的增益，而不是仅看训练集准确率。

## 当前基线与未完成项

- 2026-12-06 在 FAL 的前 25 张干净图和前 25 张液化图上运行了旧证据融合检测器，阈值固定为 0.62。
- 结果为液化检出率 100%、干净误报率 100%、平衡准确率 50%、ROC-AUC 0.5472。样本很小，只用于说明旧模型未校准且泛化失败，不据此调参或宣称新模型性能。
- 本地逐样本输出已随下载数据清理；正式比较应在独立报告协议下运行完整测试集。
- 真实 RetouchingFFHQ 主数据仍未获得；当前没有正式训练结果、跨 API 精度、压缩鲁棒性或还原 PSNR/SSIM 结论。

