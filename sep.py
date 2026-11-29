"""dub-sep：人声 / 伴奏分离 Worker（Demucs）。

POST /v1/separate   meta: {"model": "htdemucs", "device": "auto"}
结果: {"vocals": "vocals.wav", "instrumental": "instrumental.wav", "duration": 123.4}
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from . import common

MODELS = {
    "htdemucs": "通用混合音源（推荐）",
    "htdemucs_ft": "微调版，质量更好但慢约 4 倍",
    "mdx_extra": "MDX 系，人声更干净",
}


def _device(pref: str) -> str:
    if pref and pref != "auto":
        return pref
    gpu, _ = common.gpu_info()
    return "cuda" if gpu else "cpu"


_PROG_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)")
_PCT_RE = re.compile(r"([0-9]+)%")


def _run(cmd: list[str], progress, lo: float, hi: float) -> None:
    """解析 demucs(tqdm) 进度。tqdm 用 \r 刷新，且没有 % 号，
    所以按 \r 和 \n 双分隔切块，再匹配 "当前/总数" 或 "NN%"。
    """
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            bufsize=0)
    assert proc.stdout is not None
    buf = b""
    while True:
        chunk = proc.stdout.read(4096)
        if not chunk:
            break
        buf += chunk.replace(b"\r", b"\n")
        lines = buf.split(b"\n")
        buf = lines[-1][-200:]
        for raw in lines[:-1]:
            text = raw.decode("utf-8", "ignore").strip()
            if not text:
                continue
            frac = None
            m = _PROG_RE.search(text)
            if m:
                done, total = float(m.group(1)), float(m.group(2))
                if total > 0:
                    frac = done / total
            if frac is None:
                m2 = _PCT_RE.search(text)
                if m2:
                    frac = float(m2.group(1)) / 100.0
            if frac is not None:
                progress(lo + (hi - lo) * max(0.0, min(1.0, frac)), text[-60:])
    if proc.wait() != 0:
        raise RuntimeError(f"demucs 失败（退出码 {proc.returncode}）")
    if proc.wait() != 0:
        raise RuntimeError(f"demucs 失败（退出码 {proc.returncode}）")


def handle(job_dir: Path, files: dict[str, Path], meta: dict, progress) -> dict:
    src = files.get("file")
    if not src or not Path(src).exists():
        raise RuntimeError("缺少音频文件")

    model = str(meta.get("model") or "htdemucs")
    if model not in MODELS:
        model = "htdemucs"
    device = _device(str(meta.get("device") or "auto"))

    # 统一转 44.1kHz 立体声，Demucs 对输入格式较敏感
    wav = job_dir / "input.wav"
    progress(0.05, "转换音频格式")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                    "-ac", "2", "-ar", "44100", str(wav)], check=True)

    duration = common.wav_duration(wav)
    work = job_dir / "_demucs"
    work.mkdir(exist_ok=True)
    progress(0.12, f"Demucs {model}（{device}）")
    _run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", model,
          "-d", device, "-j", "1", "-o", str(work), str(wav)], progress, 0.12, 0.9)

    sub = work / model / "input"
    vocals_src = sub / "vocals.wav"
    inst_src = sub / "no_vocals.wav"
    if not vocals_src.exists() or not inst_src.exists():
        raise RuntimeError("Demucs 未产出预期文件")

    vocals = job_dir / "vocals.wav"
    inst = job_dir / "instrumental.wav"
    vocals_src.replace(vocals)
    inst_src.replace(inst)
    progress(0.95, "整理输出")

    import shutil
    shutil.rmtree(work, ignore_errors=True)
    try:
        wav.unlink()
    except Exception:
        pass
    progress(1.0, "完成")
    return {"vocals": vocals.name, "instrumental": inst.name,
            "duration": duration, "model": model, "device": device}


app = common.create_app({"separate": handle}, models=MODELS)
