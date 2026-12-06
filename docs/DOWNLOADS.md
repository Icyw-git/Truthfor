# 远程数据下载

更新：2026-12-06。目标环境是 AutoDL RTX 4090，数据盘 50 GB。

## 结论

不要把所有流量都塞进同一个代理。按源分路径：

| 来源 | 推荐路径 | 原因 |
|---|---|---|
| GitHub | `source /etc/network_turbo` | AutoDL 学术加速覆盖 `github.com`、`githubusercontent.com`、`githubassets.com` |
| HuggingFace | `HF_ENDPOINT=https://hf-mirror.com` + `hf_transfer` | 国内镜像，不需要学术代理 |
| FFHQR 官方 tar | `aria2c -x16 -s16` | 源站支持 HTTP Range，单连接实测约 1.66 MB/s |
| Kaggle 镜像 | 只作备用 | 需要账号凭据，镜像非官方 |

学术加速和国内镜像不要叠加：访问 `hf-mirror.com`、阿里云 OSS 等国内地址前先取消代理。

```bash
source /etc/network_turbo
# 仅访问国内镜像时：
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
```

`network_turbo` 只保证列出的学术域名，不保证 UBC、Kaggle 或其他站点。速度仍取决于源站限速。

## HuggingFace

安装一次 `hf_transfer`，后续都用 `hf` 的多线程下载：

```bash
python -m pip install -U "huggingface_hub[hf_transfer]"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1
```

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

如果镜像很慢，先测 20 MB；仍慢再换 `--max-workers 4`。连接数不是越多越好，HF 对大并发会限流。

## FFHQR

FFHQR 每个 tar 约 13.16 GB。官方源支持 Range，已用 206 响应确认；单连接下载 512 MB 用了 308 秒，约 1.66 MB/s。整包单线程约 2.2 小时，7 个包约 15 小时。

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

## 备用源

- Kaggle 的 FFHQR 包约 13.15 GB，需要 Kaggle 凭据；只作为官方源长期不可用时的备用，不写入正式数据来源。
- PPR10K 完整 RAW 约 406 GB，360p 约 91 GB；50 GB 数据盘不适合整库。优先用 MirrorPPR 已裁剪的 professional 图块。
- RetouchingFFHQ 仍需官方申请，没有可靠的公开整库镜像。

## 磁盘预算

| 内容 | 大小 | 建议 |
|---|---:|---|
| FFHQR 1 个 tar | 13.2 GB | 下 1 个，导入后决定是否删除 |
| FFHQR 200 对成品 | 约 1 GB | 保留 |
| MirrorPPR 元数据 | 约 70 MB | 必留 |
| MirrorPPR 1 张源图 + 44 个操作 | 约 50 MB | 按实验选 |
| SimFace-100 | 1.24 GB | 外部测试保留 |
| FFHQ 原图分片缓存 | 按 shard | 导入后清理 |

正式训练前至少保留 15 GB 余量给检查点、日志和临时文件。
