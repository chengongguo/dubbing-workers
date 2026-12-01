"""dub-tts：IndexTTS2 语音克隆 Worker。

POST /v1/tts
  payload(form): {"lang":"zh","family":"2",
                  "items":[{"idx":0,"text":"...","spk":"S1"}],
                  "refs":{"S1":"ref_S1.wav","S2":"ref_S2.wav"}}
  files: 参考音频，文件名与 refs 中的值一致
结果: {"clips":[{"idx":0,"file":"0000.wav","duration":3.2}],
       "failed":[{"idx":1,"error":"..."}]}

环境变量
  TTS_WEIGHTS  权重目录（含 config.yaml），默认 /models/indextts
  TTS_FAMILY   2 或 2.5，默认 2
  TTS_PRECISION fp16|bf16|fp32，默认按显卡自动
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from . import common

WEIGHTS = Path(os.environ.get("TTS_WEIGHTS", "/models/indextts"))
FAMILY = os.environ.get("TTS_FAMILY", "2")
PRECISION = os.environ.get("TTS_PRECISION", "auto")

MODELS = {"indextts2": "IndexTTS2 零样本声音克隆（参考音频驱动）"}

_engine = None
_engine_key = ""


# IndexTTS2 声码器帧率（22050Hz / hop 256），用于把目标秒数换成 mel token 上限
MEL_FPS = float(os.environ.get("TTS_MEL_FPS", "86.13"))


def _max_mel_tokens(target_sec: float, headroom: float = 2.2,
                    lo: int = 200, hi: int = 4000) -> int:
    """仅作"防失控"的宽松保险，**不是**时长控制手段。

    max_mel_tokens 是硬截断上限，设紧了会把句子说一半就切掉。开源版 IndexTTS2
    并未开放"目标 token 数"（论文里的 W_num 时长嵌入不在发布权重中），
    所以时长对齐由服务端的「时间窗 + 伸缩 + 重写」完成。这里放 2.2 倍余量，
    只防止模型陷入循环生成几十秒。
    """
    if target_sec <= 0:
        return int(os.environ.get("TTS_MAX_MEL_TOKENS", "1500"))
    return int(max(lo, min(hi, round(target_sec * MEL_FPS * headroom))))


def _precision() -> str:
    if PRECISION != "auto":
        return PRECISION
    try:
        import torch

        if not torch.cuda.is_available():
            return "fp32"
        name = torch.cuda.get_device_name(0).upper()
        # T4/P100 等不支持 BF16
        if any(x in name for x in ("T4", "P100", "V100", "K80")):
            return "fp16"
        return "bf16"
    except Exception:
        return "fp32"


def _load_engine():
    """进程内缓存，避免每条任务重复加载 6GB 权重。"""
    global _engine, _engine_key
    key = f"{FAMILY}:{_precision()}:{WEIGHTS}"
    if _engine is not None and _engine_key == key:
        return _engine
    if not (WEIGHTS / "config.yaml").exists():
        raise RuntimeError(f"权重缺失：{WEIGHTS}/config.yaml 不存在")
    prec = _precision()
    if FAMILY.startswith("2.5"):
        from indextts.infer_v2_5 import IndexTTS2 as Engine

        _engine = Engine(cfg_path=str(WEIGHTS / "config.yaml"),
                         model_dir=str(WEIGHTS), use_bf16=(prec == "bf16"))
    else:
        from indextts.infer_v2 import IndexTTS2 as Engine

        _engine = Engine(cfg_path=str(WEIGHTS / "config.yaml"),
                         model_dir=str(WEIGHTS), use_fp16=(prec == "fp16"))
    _engine_key = key
    return _engine


def _norm_ref(src: Path, dst: Path) -> Path:
    """参考音统一 16k 单声道 FLAC：IndexTTS 对格式敏感，且体积小。"""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                    "-ac", "1", "-ar", "16000", "-c:a", "flac", str(dst)], check=True)
    return dst


def handle(job_dir: Path, files: dict[str, Path], meta: dict, progress) -> dict:
    items = meta.get("items") or []
    if not items:
        raise RuntimeError("items 为空")
    refs: dict[str, str] = meta.get("refs") or {}
    lang = str(meta.get("lang") or "")

    if not refs:
        raise RuntimeError("refs 为空：必须提供参考音频才能克隆")

    # 归一化参考音频
    ref_paths: dict[str, Path] = {}
    for spk, fname in refs.items():
        src = files.get(Path(fname).name)
        if not src or not Path(src).exists():
            continue
        ref_paths[spk] = _norm_ref(Path(src), job_dir / f"ref_{spk}.flac")
    if not ref_paths:
        raise RuntimeError("参考音频文件缺失")
    default_spk = sorted(ref_paths)[0]

    progress(0.05, f"加载 IndexTTS{FAMILY}（{_precision()}）")
    engine = _load_engine()
    progress(0.15, "开始合成")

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
        # 情绪参考音：用原片里这句话本身，保证语气与原句一致
        emo_name = str(item.get("emo") or "")
        emo_path = files.get(Path(emo_name).name) if emo_name else None
        kw = {}
        if emo_path and Path(emo_path).exists():
            kw["emo_audio_prompt"] = str(emo_path)
            kw["emo_alpha"] = float(item.get("emo_alpha") or 1.0)
        # 受控时长：按原句目标时长算 mel token 上限，从生成阶段就压住长度
        max_dur = float(item.get("max_dur") or 0) or 0.0
        gen = dict(kw)
        gen["max_mel_tokens"] = _max_mel_tokens(max_dur)
        try:
            if FAMILY.startswith("2.5") and lang:
                engine.infer(spk_audio_prompt=str(ref), text=text, lang=lang,
                             output_path=str(out), **gen)
            else:
                engine.infer(spk_audio_prompt=str(ref), text=text,
                             output_path=str(out), **gen)
            if not out.exists() or out.stat().st_size == 0:
                raise RuntimeError("输出为空")
            # 先裁首尾静音，再上报真实发声时长
            real_dur = common.trim_wav(out)
            clips.append({"idx": idx, "file": out.name,
                          "duration": round(real_dur, 3),
                          "speaker": str(item.get("spk") or default_spk)})
        except Exception as exc:
            failed.append({"idx": idx, "error": f"{type(exc).__name__}: {exc}"[:240]})
        progress(0.15 + 0.8 * (i + 1) / total, f"合成 {i + 1}/{total}")

    # 清掉中间参考音，只留成品
    for p in ref_paths.values():
        try:
            p.unlink()
        except Exception:
            pass
    progress(1.0, "完成")
    return {"clips": clips, "failed": failed, "family": FAMILY,
            "precision": _precision(), "speakers": sorted(ref_paths)}


app = common.create_app({"tts": handle}, models=MODELS)
