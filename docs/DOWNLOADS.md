# 远程数据下载

更新：2026-12-06。目标环境是 AutoDL RTX 4090，数据盘 50 GB。

## 结论

不要把所有流量都塞进同一个代理。按源分路径：

| 来源 | 推荐路径 | 原因 |
|---|---|---|
| GitHub | `source /etc/network_turbo` | AutoDL 学术加速覆盖 `github.com`、`githubusercontent.com`、`githubassets.com` |
| HuggingFace | AutoDL 学术代理或 `HF_ENDPOINT=https://hf-mirror.com`，用新版 `hf` CLI | 新版 `huggingface_hub` 使用 `hf-xet`，`hf_transfer` 已弃用 |
| FFHQR 官方 tar | `aria2c -x16 -s16` | 源站支持 HTTP Range，单连接实测约 1.66 MB/s |
| AutoDL 公网网盘 | AutoPanel 从阿里云盘、夸克或 OSS 拉到实例 | 官方文档标称约 5–20 MB/s，需先把文件放入云盘 |
| Kaggle 镜像 | 只作备用 | 需要账号凭据，镜像非官方 |

学术加速和国内镜像不要叠加：访问 `hf-mirror.com`、阿里云 OSS 等国内地址前先取消代理。

```bash
source /etc/network_turbo
# 仅访问国内镜像时：
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
```

`network_turbo` 只保证列出的学术域名，不保证 UBC、Kaggle 或其他站点。速度仍取决于源站限速。

## HuggingFace

新版 `huggingface_hub` 已弃用 `hf_transfer`，Xet 仓库默认通过 `hf-xet` 自适应并发。AutoDL 的 `/etc/network_turbo` 覆盖 `huggingface.co`，国内直连也可以试 `hf-mirror.com`。每次下载选一条路，不要把国内镜像请求送进学术代理。

```bash
python -m pip install -U huggingface_hub
export HF_ENDPOINT=https://hf-mirror.com
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
```

有足够 CPU 和网络带宽时，可以用 `HF_XET_HIGH_PERFORMANCE=1` 让 Xet 更积极地占用资源。无卡规格只有 0.5 CPU 时先用默认自适应模式，避免高并发抢占 CPU。AutoDL 最近提示账号月度公网流量接近上限，Xet 并发不能绕过平台限流。

先只取元数据，确认字段和样本，再决定是否下载图块：

```bash
hf download SJTU-DENG-Lab/MirrorPPR47M \
  --repo-type dataset \
  --include "professional/metadata/*" \
  --local-dir data/MirrorPPR47M
```

按图片 ID 取少量真实配对；下面只取一个 PPR10K 源图及其单操作图块：

```bash
hf download SJTU-DENG-Lab/MirrorPPR47M \
  --repo-type dataset \
  --include "professional/cropped_tiles/source/1443/3/*" \
  --include "professional/cropped_tiles/edited/1443/3/*" \
  --local-dir data/MirrorPPR47M \
  --max-workers 8
```

`MirrorPPR47M` 全量约 522 GB，不能整库拉到 50 GB 数据盘。professional face 元数据实际包含 164,986 条单操作记录、3,789 张源图、22 种原子操作；先按操作和图片 ID 选子集。

评测集较小，可以整包：

```bash
hf download SJTU-DENG-Lab/SimFace-100 \
  --repo-type dataset \
  --local-dir data/SimFace-100 \
  --max-workers 8
```

SimFace-100 约 1.24 GB、427 个文件，适合做结构修图的独立测试，不进入训练。

如果镜像很慢，先测 20 MB；仍慢再换 `--max-workers 4`。连接数不是越多越好，HF 对大并发会限流。最近 AutoDL 无卡实例实测下载 `single_ops_face.json` 的 2 MiB 区间，`hf-mirror.com` 直连约 0.13 MiB/s，官方 HF 走学术代理约 0.15 MiB/s，两条路径都受到出口限流影响。

## FFHQR

FFHQR 每个 tar 约 13.16 GB。官方源支持 Range，已用 206 响应确认；单连接下载 512 MB 用了 308 秒，约 1.66 MB/s。整包单线程约 2.2 小时，7 个包约 15 小时。

2026-12-06 本机与 AutoDL 无卡实例分别短测了 HTTP Range：本机 8 路约 1.92 MiB/s，AutoDL 当时 16 路约 0.5 MiB/s，AutoDL 给出的 ETA 约 5–6 小时。本机 16 路没有比 8 路快，建议本机实测 8 路后再选路线。网速随时段和账户公网流量配额变化。

先下载第一个包，使用 16 路分段和断点续传：

```bash
command -v aria2c >/dev/null || { apt-get update && apt-get install -y aria2; }
mkdir -p data/cache
aria2c --continue=true \
  --max-connection-per-server=16 \
  --split=16 \
  --min-split-size=4M \
  --file-allocation=none \
  --summary-interval=10 \
  --dir=data/cache \
  --out=ffhqr.part1.tar \
  https://www.cs.ubc.ca/research/AutoRetouch/ffhqr.part1.tar
```

如果源站限制并发，降到 `-x4 -s4`；不要超过 16。下载中断后重复同一命令会续传。

无卡模式曾观察到 FFHQR 速度降至约 26 KiB/s，aria2 一度退化为单连接。重启 16 路后约 0.5 MiB/s，短区间复测 UBC 约 38 KiB/s。AutoDL 已发出月度公网流量接近上限提示，连接数提升无法绕过平台限流。

## AutoDL 公网网盘中转

AutoDL 的 AutoPanel 可将阿里云盘、夸克网盘或兼容 S3 的 OSS 文件直接下载到实例 `/root/autodl-tmp`。官方文档给出的常见传输速度为 5–20 MB/s，受云盘会员、平台负载和网络状态影响。无卡模式计算大文件哈希会慢一些，但不影响之后本地从数据盘读取。

当 AutoDL 到 UBC/HuggingFace 出口被限速时，可在本地电脑或另一条更快的网络先获取完整 tar，上传至自己的阿里云盘/OSS，再在 AutoPanel 中下载到 `/root/autodl-tmp/Truthfor/data/cache/`。官方文档标称网盘到实例通常约 5–20 MB/s。本机短测 UBC 8 路约 1.92 MiB/s，AutoDL 实例当前约 0.5 MiB/s，因此本机下载后走公网网盘很可能缩短等待时间。AutoDL 不提供 Kaggle 直连网盘。

搜索结果仍列出 Kaggle 的 `jadesag3/ffhqr-part1` 页面，但本次 AutoDL 上 Kaggle 下载 API 返回 404，页面脚本也未能正常加载，暂时不能作为可靠下载路径。官方数据源仍是 UBC 的 tar 链接。

导入器会优先读取本地 `ffhqr.partN.tar`，不再远程流式扫描：

```bash
.venv/bin/python -m truthfor.training.ffhqr \
  --metadata data/ffhq_meta/ffhq-dataset-v1.json \
  --train 128 --validation 32 --test 40 \
  --original-base-url https://hf-mirror.com/datasets/gaunernst/ffhq-1024-wds/resolve/main \
  --retouched-cache-dir data/cache
```

每个本地 tar 只建立一次索引，之后按成员读取。源图仍从 HF 镜像分片取，同一分片只拉一次。

FFHQR 的官方 train 在 part1，validation 在 part6，test 在 part7。只缓存 part1 时，validation/test 会自动回退为远程流式扫描；50 GB 数据盘不建议同时缓存三个完整包（约 39 GB）。pilot 可只缓存 part1，val/test 各取少量样本。

只想验证管线、不想下 13 GB 时，仍可取前 512 MB：

```bash
curl -L --retry 3 \
  --range 0-536870911 \
  https://www.cs.ubc.ca/research/AutoRetouch/ffhqr.part1.tar \
  -o data/cache/ffhqr.prefix512.tar
```

注意：`.prefix512.tar` 只用于探测速度和检查成员布局，不是可索引的完整包，不能传给 `--retouched-cache-dir`。正式导入应下载完整 tar。

## GitHub

优先使用 AutoDL 学术加速，并把 HTTP 版本固定为 1.1，减少 TLS/HTTP2 断流：

```bash
source /etc/network_turbo
git config --global http.version HTTP/1.1
git clone --depth 1 https://github.com/Icyw-git/Truthfor.git
```

学术加速不可用时，从 https://ghproxy.link/ 查当前可用代理，不要硬编码过期域名：

```bash
git clone --depth 1 <代理地址>/https://github.com/Icyw-git/Truthfor.git
```

代理地址会变；克隆失败先换地址，不要反复重试同一个域名。

## FALdetector 权重

FALdetector 的 `global.pth` / `local.pth` 原始链接在 Dropbox，AutoDL 直连会超时。HF 有可用的权重镜像，单文件约 82 MB：

```bash
bash scripts/fetch_fal_teacher.sh
```

脚本会克隆上游代码到 `third_party/FALdetector`，用 `aria2c -x8 -s8` 从 `https://huggingface.co/radames/FALdetector` 下载，并用 `FAL_HF_BASE` 支持切换镜像。单连接实测约 0.18 MiB/s，8 路分段本机约 5.2 MiB/s，因此不要用单线程 `wget`。

## 备用源

- Kaggle 的 FFHQR 包约 13.15 GB，需要 Kaggle 凭据；只作为官方源长期不可用时的备用，不写入正式数据来源。
- PPR10K 完整 RAW 约 406 GB，360p 约 91 GB；50 GB 数据盘不适合整库。优先用 MirrorPPR 已裁剪的 professional 图块。
- RetouchingFFHQ 仍需官方申请，没有可靠的公开整库镜像。

## 磁盘预算

| 内容 | 大小 | 建议 |
|---|---:|---|
| FFHQR 1 个 tar | 13.2 GB | 下 1 个，导入后决定是否删除 |
| FFHQR 200 对成品 | 约 1 GB | 保留 |
| MirrorPPR face 元数据 | 约 59 MB | 必留 |
| MirrorPPR 1 张源图 + 44 个操作 | 约 50 MB | 按实验选 |
| SimFace-100 | 1.24 GB | 外部测试保留 |
| FFHQ 原图分片缓存 | 按 shard | 导入后清理 |

正式训练前至少保留 15 GB 余量给检查点、日志和临时文件。
