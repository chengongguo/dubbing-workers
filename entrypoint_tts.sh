#!/usr/bin/env bash
# TTS 镜像入口：权重不烤进镜像（省 6GB），首次启动按需下载到 /models
set -e
WEIGHTS="${TTS_WEIGHTS:-/models/indextts}"
if [ ! -f "$WEIGHTS/config.yaml" ]; then
  echo "[entrypoint] 下载 IndexTTS2 权重 -> $WEIGHTS"
  python - <<'PY'
import os
from huggingface_hub import snapshot_download
target = os.environ.get("TTS_WEIGHTS", "/models/indextts")
snapshot_download(os.environ.get("INDEX_TTS_REPO", "IndexTeam/IndexTTS-2"), local_dir=target)
print("[entrypoint] 权重就绪")
PY
fi
exec "$@"
