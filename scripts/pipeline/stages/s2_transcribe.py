"""阶段 s2: faster-whisper 转写。

输入: work/<video>/audio.wav (或 vocals.wav)
输出: work/<video>/transcript.json  [{start, end, text}, ...]
"""

from __future__ import annotations

import logging
from pathlib import Path

from faster_whisper import WhisperModel

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s2")

_model: WhisperModel | None = None


def get_model(config: dict, root: Path) -> WhisperModel:
    global _model
    if _model is None:
        model_dir = root / config["paths"]["whisper_model"]
        if not model_dir.exists():
            raise FileNotFoundError(f"whisper 模型目录不存在: {model_dir}")
        logger.info(f"加载 whisper {model_dir.name} ({config['asr']['device']}) ...")
        _model = WhisperModel(
            str(model_dir),
            device=config["asr"]["device"],
            compute_type=config["asr"]["compute_type"],
        )
        logger.info("模型加载完成")
    return _model


class S2Whisper(Stage):
    name = "s2"
    description = "Whisper 转写 (旧, fallback)"
    produces = ["transcript.json"]
    requires = ["audio.wav"]

    def _get_audio(self, ctx: PipelineContext) -> Path:
        """选择音频源: vocals.wav 优先(去伴奏后), 否则 audio.wav。"""
        vocals = ctx.vdir / "vocals.wav"
        if vocals.exists():
            return vocals
        return ctx.vdir / "audio.wav"

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import write_json

        model = get_model(ctx.config, ctx.root)
        audio_wav = self._get_audio(ctx)
        language = ctx.config["asr"]["language"]

        segments, info = model.transcribe(
            str(audio_wav), language=language,
            vad_filter=True, beam_size=5,
        )
        result = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                result.append({
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "text": text,
                })

        out_json = ctx.vdir / "transcript.json"
        write_json(out_json, result)
        return StageResult(
            ok=True, artifacts=[out_json],
            message=f"{len(result)} 段",
        )
