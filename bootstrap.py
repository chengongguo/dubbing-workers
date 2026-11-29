"""远程算力 Worker 一键启动（Colab / Kaggle 通用）。

用法（在 Colab 或 Kaggle 的单元格里粘贴运行）：

    !python bootstrap.py --service sep --token mytoken
    !python bootstrap.py --service diar --token mytoken
    !python bootstrap.py --service tts  --token mytoken

它会依次：
  1. 安装该服务需要的依赖
  2. 下载模型权重（DiariZen / IndexTTS2）
  3. 启动 FastAPI worker（本地 8000 端口）
  4. 下载 cloudflared 并建立公网隧道（Colab/Kaggle 都没有入站端口）
  5. 把隧道地址自动回填到你的服务器（不用手动复制）

注意：Colab / Kaggle 都**不能**跑 Docker（无 daemon 权限），
所以这里直接用 pip + uvicorn，镜像仅作为可复现的构建配方。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

DEFAULT_CONTROL = os.environ.get("DUBBING_CONTROL_URL", "")


# ---------------------------------------------------------------- 依赖安装
def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


INDEX_REPO = "/tmp/index-tts"


def _install_indextts() -> None:
    """index-tts 用 pyproject + uv.lock 锁 torch；pip 直装会失败，必须 uv sync。"""
    pip("uv")
    if not os.path.isdir(INDEX_REPO):
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/index-tts/index-tts.git", INDEX_REPO], check=True)
    subprocess.run([sys.executable, "-m", "uv", "sync", "--no-dev"], cwd=INDEX_REPO, check=True)
    pip("fastapi", "uvicorn", "python-multipart", "huggingface_hub")


def _python_for(service: str) -> str:
    """tts 必须用它自己的 venv 解释器（torch 版本由 uv.lock 决定）。"""
    if service == "tts":
        cand = os.path.join(INDEX_REPO, ".venv", "bin", "python")
        if os.path.exists(cand):
            return cand
    return sys.executable


def install(service: str) -> None:
    print(f"[1/5] 安装 {service} 依赖…", flush=True)
    pip("fastapi", "uvicorn", "python-multipart", "httpx", "numpy", "soundfile")
    if service == "sep":
        pip("demucs", "scipy")
    elif service == "diar":
        pip("torch", "torchaudio")
        pip("pyannote.audio")
        # DiariZen 走 pip 源安装
        pip("git+https://github.com/BUTSpeechFIT/DiariZen.git")
    elif service == "tts":
        _install_indextts()
    elif service == "voxcpm":
        pip("voxcpm", "scipy")


# ---------------------------------------------------------------- 模型准备
def prepare(service: str) -> dict:
    print(f"[2/5] 准备 {service} 模型…", flush=True)
    env: dict[str, str] = {}
    if service == "diar":
        env["DIARIZEN_MODEL"] = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"
    if service == "tts":
        weights = "/tmp/indextts-weights"
        if not os.path.exists(os.path.join(weights, "config.yaml")):
            from huggingface_hub import snapshot_download

            snapshot_download("IndexTeam/IndexTTS-2", local_dir=weights)
        env["TTS_WEIGHTS"] = weights
        env["TTS_FAMILY"] = "2"
    return env


# ---------------------------------------------------------------- 隧道
def start_cloudflared(port: int) -> tuple[str, subprocess.Popen]:
    """下载并启动 cloudflared 快速隧道，返回公网地址。"""
    print("[4/5] 启动 cloudflared 隧道…", flush=True)
    binary = "/tmp/cloudflared"
    if not os.path.exists(binary):
        url = ("https://github.com/cloudflare/cloudflared/releases/latest/download/"
               "cloudflared-linux-amd64")
        urllib.request.urlretrieve(url, binary)
        os.chmod(binary, 0o755)
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    public = ""
    assert proc.stdout is not None
    deadline = time.time() + 90
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        m = re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", line)
        if m:
            public = m.group(0)
            break
    if not public:
        raise RuntimeError("未能获取 cloudflared 公网地址（检查出站网络）")
    # 后台继续消费输出，避免管道阻塞
    threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
    return public, proc


# ---------------------------------------------------------------- 注册
def register(control: str, service: str, url: str, token: str, gpu: str) -> None:
    if not control:
        print("[5/5] 未配置 CONTROL_URL，跳过自动注册；请手动把下面的地址填进面板")
        return
    print(f"[5/5] 回填地址到 {control} …", flush=True)
    payload = json.dumps({"service": service, "url": url, "token": token,
                          "gpu": gpu, "ts": int(time.time())}).encode()
    req = urllib.request.Request(f"{control.rstrip('/')}/api/workers/register",
                                 data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            print("     注册结果:", r.read().decode()[:200])
    except Exception as exc:
        print(f"     注册失败（不影响本地使用）：{exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", required=True, choices=["sep", "diar", "tts"])
    ap.add_argument("--token", default=os.environ.get("WORKER_TOKEN", "changeme"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--control", default=DEFAULT_CONTROL,
                    help="你的服务器地址，如 https://video-dubbing-tool-media.pig520.cn")
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    if not args.skip_install:
        install(args.service)
    env = prepare(args.service)
    os.environ.update(env)

    print(f"[3/5] 启动 worker :{args.port} …", flush=True)
    worker_env = dict(os.environ)
    worker_env.update({"WORKER_SERVICE": args.service, "WORKER_TOKEN": args.token,
                       "WORKER_DIR": "/tmp/worker-data", "PYTHONUNBUFFERED": "1"})
    pyexe = _python_for(args.service)
    extra_path = os.path.dirname(os.path.dirname(pyexe))
    worker_env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.service == "tts":
        worker_env["PYTHONPATH"] = worker_env["PYTHONPATH"] + os.pathsep + INDEX_REPO
    print(f"     python: {pyexe}")
    proc = subprocess.Popen([pyexe, "-m", "uvicorn",
                             f"workers.{args.service}:app", "--host", "127.0.0.1",
                             "--port", str(args.port)], env=worker_env)
    time.sleep(8)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=20) as r:
            health = json.loads(r.read().decode())
        print("     health:", json.dumps(health, ensure_ascii=False)[:200])
    except Exception as exc:
        proc.terminate()
        raise RuntimeError(f"worker 启动失败：{exc}")

    public, tunnel = start_cloudflared(args.port)
    print("\n" + "=" * 62)
    print(f"  服务      : {args.service}")
    print(f"  本地地址  : http://127.0.0.1:{args.port}")
    print(f"  公网地址  : {public}")
    print(f"  访问令牌  : {args.token}")
    print("=" * 62 + "\n")

    register(args.control, args.service, public, args.token, health.get("device", "cpu"))

    print("Worker 运行中，保持此单元格运行。中断(Ctrl-C)即关闭服务。")
    try:
        while proc.poll() is None:
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        tunnel.terminate()


if __name__ == "__main__":
    main()
