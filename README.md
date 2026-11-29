# dubbing-workers

译声（video-dubbing-tool）的**远程音频处理 Worker**。
每个容器/服务只做一件事，通过统一 HTTP API 调用。

## 四个服务

| 服务 | 镜像 | 用途 | 硬件 |
|---|---|---|---|
| `sep` | `ghcr.io/chengongguo/dub-sep` | 人声/伴奏分离（Demucs） | CPU |
| `diar` | `ghcr.io/chengongguo/dub-diar` | 说话人识别（DiariZen / pyannote） | CPU/GPU |
| `tts` | `ghcr.io/chengongguo/dub-tts` | IndexTTS2 声音克隆 | **GPU** |
| `voxcpm` | `ghcr.io/chengongguo/dub-voxcpm` | VoxCPM2 声音克隆 | **GPU** |

镜像私有，拉取前先登录：

```bash
echo "<你的 GitHub PAT>" | docker login ghcr.io -u chengongguo --password-stdin
```

## 统一接口

```
GET  /health                       → {ok, service, gpu, device, kinds, models}
POST /v1/separate   (file)         → {id}     人声分离
POST /v1/diarize    (file)         → {id}     说话人识别
POST /v1/tts        (payload+files)→ {id}     语音克隆
GET  /v1/jobs/{id}                 → {status, progress, result, error}
GET  /v1/files/{id}/{name}         → 文件
POST /v1/jobs/{id}/cancel
```

鉴权：`Authorization: Bearer <WORKER_TOKEN>`（未设置则该接口不校验）。

## 启动方式

### 本地 / 有 GPU 的机器（推荐）

```bash
# 分离（CPU）
docker run -d --name dub-sep -p 8101:8000 -e WORKER_TOKEN=xxx \
  -v /mnt/data:/data ghcr.io/chengongguo/dub-sep:latest

# 克隆（GPU，需要 NVIDIA Container Toolkit）
docker run -d --name dub-tts --gpus all -p 8103:8000 -e WORKER_TOKEN=xxx \
  -v /mnt/data:/data ghcr.io/chengongguo/dub-tts:latest
```

### Google Colab（一键）

打开 [colab.ipynb](colab.ipynb)：

```
https://colab.research.google.com/github/chengongguo/dubbing-workers/blob/main/colab.ipynb
```

把 `SERVICE` 改成 `tts`，运行时选 T4 GPU，全部运行。

### 魔搭 ModelScope（粘贴一次）

打开 [modelscope.ipynb](modelscope.ipynb)，新建 Notebook 后依次运行三个单元格。
CPU 环境 8C/32G 免费不限时，GPU 环境 A10 24G 赠送 36 小时。

### Kaggle（全自动）

已有官方 API，项目内 `kaggle_runner` 直接调用，无需人工操作。

## 说明

- Colab / Kaggle **不能**跑 Docker（无 daemon），所以用 `bootstrap.py` 直接 pip/uv 安装后启动
- 三者都会用 `cloudflared` 建立公网隧道（免注册），并把地址自动回填到项目
- 魔搭若支持「端口映射」，可不用隧道，直接暴露端口
