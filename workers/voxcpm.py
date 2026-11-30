"""dub-voxcpm：VoxCPM2 声音克隆 Worker（OpenBMB）。

与 dub-tts 同契约，方便项目端无差别调用：
POST /v1/tts  payload {"items":[{"idx","text","spk"}],"refs":{"S1":"ref_S1.wav"}}
结果 {"clips":[{"idx","file","duration","speaker"}],"failed":[...]}

环境变量
  VOXCPM_MODEL      默认 openbmb/VoxCPM2
  VOXCPM_CFG        默认 2.0
  VOXCPM_STEPS      默认 10（越大越慢越稳）
  VOXCPM_LOAD_DENOISER  默认 false（省显存）
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import common

MODEL_ID = os.environ.get("VOXCPM_MODEL", "openbmb/VoxCPM2")
CFG = float(os.environ.get("VOXCPM_CFG", "2.0"))
STEPS = int(os.environ.get("VOXCPM_STEPS", "10"))
DENOISER = os.environ.get("VOXCPM_LOAD_DENOISER", "false").lower() in ("1", "true", "yes")

MODELS = {"voxcpm2": "VoxCPM2 多语种零样本克隆（OpenBMB）"}

_engine = None
_engine_key = ""


def _load():
    global _engine, _engine_key
    key = MODEL_ID
    if _engine is not None and _engine_key == key:
        return _engine
    from voxcpm import VoxCPM

    _engine = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=DENOISER)
    _engine_key = key
    return _engine


def _to_ref(src: Path, dst: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                    "-ac", "1", "-ar", "16000", str(dst)], check=True)
    return dst


def handle(job_dir: Path, files: dict[str, Path], meta: dict, progress) -> dict:
    import soundfile as sf

    items = meta.get("items") or []
    refs: dict[str, str] = meta.get("refs") or {}
    if not items:
        raise RuntimeError("items 为空")
    if not refs:
        raise RuntimeError("refs 为空：VoxCPM 克隆必须提供参考音频")

    ref_paths: dict[str, Path] = {}
    for spk, fname in refs.items():
        src = files.get(Path(fname).name)
        if src and Path(src).exists():
            ref_paths[spk] = _to_ref(Path(src), job_dir / f"ref_{spk}.wav")
    if not ref_paths:
        raise RuntimeError("参考音频文件缺失")
    default_spk = sorted(ref_paths)[0]

    progress(0.05, f"加载 {MODEL_ID}")
    model = _load()
    sr = getattr(model.tts_model, "sample_rate", 16000)

    clips: list[dict] = []
    failed: list[dict] = []
    total = len(items)
    for i, item in enumerate(items):
        idx = int(item.get("idx"))
        text = str(item.get("text") or "").strip()
        out = job_dir / f"{idx:04d}.wav"
        if not text:
            failed.append({"idx": idx, "error": "empty text"})
            continue
        ref = ref_paths.get(str(item.get("spk") or ""), ref_paths[default_spk])
        try:
            wav = model.generate(text=text, reference_wav_path=str(ref),
                                 cfg_value=CFG, inference_timesteps=STEPS)
            sf.write(str(out), wav, sr)
            if not out.exists() or out.stat().st_size == 0:
                raise RuntimeError("输出为空")
            # 先裁首尾静音，再上报真实发声时长
            real_dur = common.trim_wav(out)
            clips.append({"idx": idx, "file": out.name,
                          "duration": round(real_dur, 3),
                          "speaker": str(item.get("spk") or default_spk)})
        except Exception as exc:
            failed.append({"idx": idx, "error": f"{type(exc).__name__}: {exc}"[:240]})
        progress(0.1 + 0.85 * (i + 1) / total, f"合成 {i + 1}/{total}")

    for p in ref_paths.values():
        try:
            p.unlink()
        except Exception:
            pass
    progress(1.0, "完成")
    return {"clips": clips, "failed": failed, "model": MODEL_ID,
            "sample_rate": sr, "speakers": sorted(ref_paths)}


app = common.create_app({"tts": handle}, models=MODELS)
