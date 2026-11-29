"""dub-diar：说话人识别 Worker。

后端
----
diarizen     DiariZen（WavLM-large，开源，2–4 人场景最准；模型无需门禁）  ← 默认
community-1  pyannote community-1（需在 HF 网页同意条款并配置 HF_TOKEN）

POST /v1/diarize  meta: {"model": "diarizen", "num_speakers": 3}
结果: {"num_speakers": 3, "turns": [{"start":0.5,"end":2.1,"speaker":0}, ...]}
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import common

DIARIZEN_MODEL = os.environ.get("DIARIZEN_MODEL", "BUT-FIT/diarizen-wavlm-large-s80-md-v2")
PYANNOTE_MODEL = os.environ.get("PYANNOTE_MODEL", "pyannote/speaker-diarization-community-1")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

MODELS = {
    "diarizen": "DiariZen WavLM-large（2–4 人最准，开源）",
    "community-1": "pyannote community-1（需 HF 授权）",
}


def _to_wav16k(src: Path, dst: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                    "-ac", "1", "-ar", "16000", str(dst)], check=True)
    return dst


def _digits(label: str) -> int:
    """把 SPEAKER_00 / spk_1 之类的标签映射成稳定整数。"""
    tail = "".join(ch for ch in str(label) if ch.isdigit())
    return int(tail) if tail else 0


def _run_diarizen(wav: Path, num_speakers: int, progress) -> list[dict]:
    from diarizen.pipelines.inference import DiariZenPipeline

    progress(0.3, f"加载 DiariZen：{DIARIZEN_MODEL}")
    pipeline = DiariZenPipeline.from_pretrained(DIARIZEN_MODEL)
    progress(0.6, "推理中")
    kwargs = {"num_speakers": int(num_speakers)} if num_speakers > 0 else {}
    try:
        annotation = pipeline(str(wav), **kwargs)
    except TypeError:
        annotation = pipeline(str(wav))
    turns: list[dict] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({"start": round(float(turn.start), 3),
                      "end": round(float(turn.end), 3),
                      "speaker": _digits(speaker)})
    return turns


def _run_pyannote(wav: Path, num_speakers: int, progress) -> list[dict]:
    from pyannote.audio import Pipeline

    if not HF_TOKEN:
        raise RuntimeError("community-1 需要 HF_TOKEN（并在 HF 网页同意条款）")
    progress(0.3, f"加载 pyannote：{PYANNOTE_MODEL}")
    pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, token=HF_TOKEN)
    try:
        import torch

        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass
    progress(0.6, "推理中")
    kwargs = {"num_speakers": int(num_speakers)} if num_speakers > 0 else {}
    annotation = pipeline(str(wav), **kwargs)
    turns: list[dict] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({"start": round(float(turn.start), 3),
                      "end": round(float(turn.end), 3),
                      "speaker": _digits(speaker)})
    return turns


def handle(job_dir: Path, files: dict[str, Path], meta: dict, progress) -> dict:
    src = files.get("file")
    if not src or not Path(src).exists():
        raise RuntimeError("缺少音频文件")
    model = str(meta.get("model") or "diarizen").lower()
    if model not in MODELS:
        model = "diarizen"
    num_speakers = int(meta.get("num_speakers") or 0)

    wav = _to_wav16k(Path(src), job_dir / "input16k.wav")
    duration = common.wav_duration(wav)
    progress(0.15, f"{model} 分析中（{duration:.0f}s）")

    if model == "diarizen":
        turns = _run_diarizen(wav, num_speakers, progress)
    else:
        turns = _run_pyannote(wav, num_speakers, progress)

    if not turns:
        raise RuntimeError("未检测到任何说话人片段")

    # 按累计时长重排编号：说得最多的记为 0
    total: dict[int, float] = {}
    for t in turns:
        total[t["speaker"]] = total.get(t["speaker"], 0.0) + (t["end"] - t["start"])
    order = [spk for spk, _ in sorted(total.items(), key=lambda kv: -kv[1])]
    mapping = {spk: i for i, spk in enumerate(order)}
    for t in turns:
        t["speaker"] = mapping[t["speaker"]]
    turns.sort(key=lambda t: t["start"])

    progress(1.0, "完成")
    return {"num_speakers": len(mapping), "turns": turns,
            "duration": duration, "model": model,
            "speaker_seconds": {f"S{k}": round(v, 1) for k, v in
                                zip([mapping[s] for s in order],
                                    [total[s] for s in order])}}


app = common.create_app({"diarize": handle}, models=MODELS)
