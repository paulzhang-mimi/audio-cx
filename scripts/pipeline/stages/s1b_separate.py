"""阶段 s1b: Demucs 人声分离(去伴奏/BGM)。

输入: work/<video>/audio.wav
输出: work/<video>/vocals.wav  (纯人声,16kHz 单声道)
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torchaudio

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s1b")

_model = None


def get_model():
    """加载 htdemucs 模型(进程级单例)。"""
    global _model
    if _model is None:
        from demucs.pretrained import get_model as _get_model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"加载 htdemucs ({device}) ...")
        _model = _get_model("htdemucs")
        _model.to(torch.device(device))
        logger.info("htdemucs 加载完成")
    return _model


class S1bSeparate(Stage):
    name = "s1b"
    order: float = 1.5
    description = "Demucs 去伴奏"
    produces = ["vocals.wav"]
    requires = ["audio.wav"]

    def skip_if(self, ctx: PipelineContext) -> bool:
        # demucs.enabled=false 时跳过(关闭则 s2/s3 用原始 audio.wav)
        return not ctx.config.get("demucs", {}).get("enabled", False)

    def run(self, ctx: PipelineContext) -> StageResult:
        from demucs.apply import apply_model

        cfg = ctx.config.get("demucs", {})
        model = get_model()
        device = next(model.parameters()).device
        target_sr = ctx.config["audio"]["sample_rate"]

        audio_wav = ctx.vdir / "audio.wav"
        wav, sr = torchaudio.load(str(audio_wav))
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        if sr != 44100:
            wav = torchaudio.functional.resample(wav, sr, 44100)
            sr = 44100
        wav = wav.unsqueeze(0).to(device)

        shifts = cfg.get("shifts", 1)
        overlap = cfg.get("overlap", 0.25)
        logger.info(f"分离中 (shifts={shifts}, overlap={overlap}) ...")
        with torch.no_grad():
            sources = apply_model(model, wav, shifts=shifts, split=True,
                                  overlap=overlap, progress=True)
        del wav
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        vocals = sources[0, 3].cpu()
        del sources

        if vocals.shape[0] == 2:
            vocals = vocals.mean(dim=0, keepdim=True)
        if sr != target_sr:
            vocals = torchaudio.functional.resample(vocals, sr, target_sr)

        out_wav = ctx.vdir / "vocals.wav"
        torchaudio.save(str(out_wav), vocals, target_sr)
        return StageResult(ok=True, artifacts=[out_wav], message=f"完成")
