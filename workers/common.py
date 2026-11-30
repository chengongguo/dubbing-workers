"""远程 Worker 公共框架：统一契约 + 异步任务 + 鉴权 + 文件分发。

所有 worker（人声分离 / 语音克隆 / 说话人识别）共用这一层，保证
本地项目只需要实现一套客户端。

契约
----
GET  /health                      → {ok, service, version, gpu, device}
POST /v1/<kind>                   → {id}          （异步，立即返回）
GET  /v1/jobs/{id}                → {status, progress, result, error}
GET  /v1/files/{id}/{name}        → 文件本体
POST /v1/jobs/{id}/cancel         → {ok}
GET  /v1/models                   → 该 worker 支持的模型/选项

WS   /ws                          → 进度流 + 心跳（长连接，避免轮询/误判断联）

调度模型：**单消费者 FIFO 队列**。无论上游同时发来多少任务，本进程内
永远只有一个任务在跑，其余排队——GPU 显存有限的机器不会被并发请求打爆。

鉴权：设置了 WORKER_TOKEN 时，除 /health 外都需要 Bearer Token。
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Callable

from fastapi import (FastAPI, File, Form, Header, HTTPException, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.responses import FileResponse, JSONResponse

SERVICE = os.environ.get("WORKER_SERVICE", "worker")
VERSION = os.environ.get("WORKER_VERSION", "1.0")
TOKEN = os.environ.get("WORKER_TOKEN", "").strip()
WORK_ROOT = Path(os.environ.get("WORKER_DIR", "/data"))
MAX_UPLOAD_MB = int(os.environ.get("WORKER_MAX_UPLOAD_MB", "512"))
JOB_TTL = int(os.environ.get("WORKER_JOB_TTL_S", str(6 * 3600)))

KINDS = ("separate", "tts", "diarize")

_jobs: dict[str, dict] = {}
_lock = threading.Lock()

# 单消费者队列：串行执行，先来先做
_job_queue: "queue.Queue[tuple]" = queue.Queue()
_consumer_started = False

# WebSocket 订阅者集合（广播进度用）
_subs: set = set()
_subs_lock = threading.Lock()


# ---------------------------------------------------------------- 工具
def gpu_info() -> tuple[bool, str]:
    try:
        import torch

        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
        return False, "cpu"
    except Exception:
        return False, "cpu"


def trim_wav(path: Path, ratio: float = 0.06, min_thresh: float = 0.02,
             margin_ms: float = 25.0) -> float:
    """裁掉合成音频首尾低于响度阈值的静音，返回裁后时长。

    TTS 输出常带 0.2~0.9 秒首尾静音，若直接按文件长度计时长会虚高 20~30%。
    Worker 侧裁一次，调用方拿到的时长与文件就都是"真实发声"的。
    """
    try:
        import numpy as np
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(audio, "ndim", 1) > 1:
            audio = audio[:, 0]
        if audio.size == 0:
            return 0.0
        peak = float(np.abs(audio).max())
        if peak <= 1e-6:
            return 0.0
        thr = max(min_thresh, peak * ratio)
        idx = np.where(np.abs(audio) > thr)[0]
        if idx.size == 0:
            return float(audio.size) / sr
        margin = int(margin_ms / 1000.0 * sr)
        start = max(0, int(idx[0]) - margin)
        end = min(audio.size, int(idx[-1]) + margin + 1)
        clipped = audio[start:end]
        sf.write(str(path), clipped, sr, subtype="PCM_16")
        return len(clipped) / sr
    except Exception:
        return wav_duration(path)


def wav_duration(path: Path) -> float:
    """用 ffprobe 读时长，避免额外依赖。"""
    import subprocess

    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return round(float((out.stdout or "0").strip() or 0), 3)
    except Exception:
        return 0.0


def _auth(authorization: str | None) -> None:
    if not TOKEN:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    if authorization.split(" ", 1)[1].strip() != TOKEN:
        raise HTTPException(status_code=403, detail="bad token")


def _broadcast(payload: dict) -> None:
    """把进度推给所有已连接的 WebSocket。"""
    dead = []
    with _subs_lock:
        subs = list(_subs)
    for ws in subs:
        try:
            import anyio

            anyio.from_thread.run(ws.send_json, payload)
        except Exception:
            dead.append(ws)
    if dead:
        with _subs_lock:
            for ws in dead:
                _subs.discard(ws)


def _purge() -> None:
    """清理过期任务目录，避免 Colab/Kaggle 磁盘被撑爆。"""
    now = time.time()
    for jid, job in list(_jobs.items()):
        if job["status"] in ("done", "error", "cancelled") and now - job["finished"] > JOB_TTL:
            with _lock:
                _jobs.pop(jid, None)
            shutil.rmtree(job["dir"], ignore_errors=True)


# ---------------------------------------------------------------- 任务执行
def _run_job(job: dict, handler: Callable, files: dict[str, Path], meta: dict) -> None:
    job["status"] = "running"
    job["started"] = time.time()

    def progress(value: float, text: str = "") -> None:
        job["progress"] = max(0.0, min(1.0, float(value)))
        if text:
            job["message"] = text
        _broadcast({"type": "progress", "id": job["id"], "status": job["status"],
                    "progress": job["progress"], "message": job["message"]})

    try:
        result = handler(Path(job["dir"]), files, meta, progress) or {}
        if job.get("cancel"):
            job["status"] = "cancelled"
        else:
            job["status"] = "done"
            job["progress"] = 1.0
            job["result"] = result
    except Exception as exc:  # 记录完整栈，方便远程排查
        job["status"] = "error"
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["traceback"] = traceback.format_exc()[-4000:]
    finally:
        job["finished"] = time.time()
        _broadcast({"type": "done", "id": job["id"], "status": job["status"],
                    "progress": job["progress"], "result": job.get("result"),
                    "error": job.get("error")})


# ---------------------------------------------------------------- 应用工厂
def _consume() -> None:
    """单线程消费：保证同一时刻只跑一个任务（GPU 不被并发打爆）。"""
    while True:
        item = _job_queue.get()
        if item is None:
            continue
        job, handler, files, meta = item
        try:
            _run_job(job, handler, files, meta)
        except Exception:
            pass
        finally:
            _job_queue.task_done()


def _ensure_consumer() -> None:
    global _consumer_started
    with _lock:
        if _consumer_started:
            return
        _consumer_started = True
    threading.Thread(target=_consume, daemon=True, name="job-consumer").start()


def create_app(handlers: dict[str, Callable], models: dict | None = None) -> FastAPI:
    app = FastAPI(title=f"dubbing-worker:{SERVICE}", version=VERSION)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    def _submit(kind: str, files: dict[str, Path], meta: dict) -> dict:
        handler = handlers.get(kind)
        if handler is None:
            raise HTTPException(status_code=404, detail=f"service {SERVICE} 不支持 {kind}")
        _purge()
        jid = uuid.uuid4().hex[:12]
        jdir = WORK_ROOT / "jobs" / jid
        jdir.mkdir(parents=True, exist_ok=True)
        # 把上传文件挪进任务目录
        moved: dict[str, Path] = {}
        for name, path in files.items():
            dst = jdir / Path(path).name
            try:
                if Path(path) != dst:
                    shutil.move(str(path), str(dst))
            except Exception:
                dst = Path(path)
            moved[name] = dst
        job = {"id": jid, "kind": kind, "status": "queued", "progress": 0.0,
               "message": "", "result": None, "error": None, "dir": str(jdir),
               "created": time.time(), "finished": 0.0, "cancel": False,
               "meta": meta}
        with _lock:
            _jobs[jid] = job
        _ensure_consumer()
        _job_queue.put((job, handler, moved, meta))
        _broadcast({"type": "queued", "id": jid, "status": "queued",
                    "position": _job_queue.qsize()})
        return {"id": jid}

    async def _save(upload: UploadFile, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with dest.open("wb") as fh:
            while True:
                chunk = await upload.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="file too large")
                fh.write(chunk)
        return dest

    @app.get("/health")
    def health() -> dict:
        gpu, device = gpu_info()
        with _lock:
            active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "running"))
        return {"ok": True, "service": SERVICE, "version": VERSION,
                "gpu": gpu, "device": device, "kinds": sorted(handlers),
                "models": models or {}, "active_jobs": active}

    @app.get("/v1/models")
    def list_models() -> dict:
        return {"service": SERVICE, "version": VERSION, "models": models or {}}

    @app.post("/v1/separate")
    async def separate(file: UploadFile = File(...), meta: str = Form("{}"),
                       authorization: str | None = Header(default=None)) -> dict:
        _auth(authorization)
        tmp = WORK_ROOT / "upload" / f"{uuid.uuid4().hex}_{Path(file.filename or 'a.wav').name}"
        path = await _save(file, tmp)
        return _submit("separate", {"file": path}, json.loads(meta or "{}"))

    @app.post("/v1/diarize")
    async def diarize(file: UploadFile = File(...), meta: str = Form("{}"),
                      authorization: str | None = Header(default=None)) -> dict:
        _auth(authorization)
        tmp = WORK_ROOT / "upload" / f"{uuid.uuid4().hex}_{Path(file.filename or 'a.wav').name}"
        path = await _save(file, tmp)
        return _submit("diarize", {"file": path}, json.loads(meta or "{}"))

    @app.post("/v1/tts")
    async def tts(meta: str = Form(...), authorization: str | None = Header(default=None),
                  files: list[UploadFile] = File(default=[])) -> dict:
        """meta: {lang, items:[{idx,text}], refs:{"S1":"ref_S1.wav"}}；files 字段带参考音。"""
        _auth(authorization)
        payload = json.loads(meta or "{}")
        saved: dict[str, Path] = {}
        for up in files:
            name = Path(up.filename or "ref").name
            dest = WORK_ROOT / "upload" / f"{uuid.uuid4().hex}_{name}"
            saved[name] = await _save(up, dest)
        return _submit("tts", saved, payload)

    @app.get("/v1/jobs/{jid}")
    def job_status(jid: str, authorization: str | None = Header(default=None)) -> dict:
        _auth(authorization)
        job = _jobs.get(jid)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        return {"id": jid, "kind": job["kind"], "status": job["status"],
                "progress": job["progress"], "message": job["message"],
                "result": job["result"], "error": job["error"],
                "traceback": job.get("traceback"),
                "elapsed": round((job["finished"] or time.time()) - job["created"], 1)}

    @app.post("/v1/jobs/{jid}/cancel")
    def job_cancel(jid: str, authorization: str | None = Header(default=None)) -> dict:
        _auth(authorization)
        job = _jobs.get(jid)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        job["cancel"] = True
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        """长连接：实时推送进度 + 心跳，调用方据此判断 worker 是否存活。"""
        await ws.accept()
        with _subs_lock:
            _subs.add(ws)
        try:
            await ws.send_json({"type": "hello", "service": SERVICE, "version": VERSION,
                                "queue": _job_queue.qsize(),
                                "active": [j["id"] for j in _jobs.values()
                                           if j["status"] == "running"][:3]})
            while True:
                # 收到任何客户端消息（含 ping）都回心跳；同时定期主动发心跳
                try:
                    msg = await asyncio.wait_for(ws.receive_text(), timeout=15)
                    await ws.send_json({"type": "pong", "queue": _job_queue.qsize()})
                except asyncio.TimeoutError:
                    await ws.send_json({"type": "heartbeat", "queue": _job_queue.qsize(),
                                        "running": any(j["status"] == "running"
                                                       for j in _jobs.values())})
                except WebSocketDisconnect:
                    break
        except Exception:
            pass
        finally:
            with _subs_lock:
                _subs.discard(ws)

    @app.get("/v1/files/{jid}/{name}")
    def job_file(jid: str, name: str, authorization: str | None = Header(default=None)):
        _auth(authorization)
        job = _jobs.get(jid)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        target = (Path(job["dir"]) / Path(name).name)
        if not target.exists():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(str(target), filename=target.name)

    return app
