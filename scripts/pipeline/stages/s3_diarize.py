"""阶段 s3: pyannote.audio 说话人分离(community-1,离线,GPU)。

输入: work/<video>/audio.wav (或 vocals.wav)
输出: work/<video>/diarization.json  [{start, end, speaker}, ...]
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s3")

warnings.filterwarnings("ignore", message=".*torchcodec.*")

_pipeline = None


def get_pipeline(config: dict, root: Path):
    global _pipeline
    if _pipeline is None:
        import torch
        from pyannote.audio import Pipeline
        config_path = root / config["paths"]["diarization_config"]
        if not config_path.exists():
            raise FileNotFoundError(f"diarization config 不存在: {config_path}")
        logger.info(f"加载 pipeline {config_path.parent.name} ...")
        _pipeline = Pipeline.from_pretrained(str(config_path))
        if config["diarization"]["device"] == "cuda" and torch.cuda.is_available():
            _pipeline.to(torch.device("cuda"))
            logger.info(f"pipeline on GPU: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("警告: 使用 CPU")
        logger.info("pipeline 加载完成")
    return _pipeline


class S3Diarize(Stage):
    name = "s3"
    description = "说话人分离"
    produces = ["diarization.json"]
    requires = ["audio.wav"]

    def _get_audio(self, ctx: PipelineContext) -> Path:
        vocals = ctx.vdir / "vocals.wav"
        if vocals.exists():
            return vocals
        return ctx.vdir / "audio.wav"

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import load_audio_as_dict, write_json

        pipeline = get_pipeline(ctx.config, ctx.root)
        audio_wav = self._get_audio(ctx)
        audio_dict = load_audio_as_dict(audio_wav)

        kwargs = {}
        dia_cfg = ctx.config["diarization"]
        if dia_cfg["min_speakers"] is not None:
            kwargs["min_speakers"] = dia_cfg["min_speakers"]
        if dia_cfg["max_speakers"] is not None:
            kwargs["max_speakers"] = dia_cfg["max_speakers"]

        out = pipeline(audio_dict, **kwargs)
        annotation = out.speaker_diarization

        result = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            result.append({
                "start": round(turn.start, 3),
                "end": round(turn.end, 3),
                "speaker": speaker,
            })

        out_json = ctx.vdir / "diarization.json"
        write_json(out_json, result)
        speakers = sorted({s["speaker"] for s in result})
        return StageResult(
            ok=True, artifacts=[out_json],
            message=f"{len(result)} 段, 说话人 {speakers}",
        )
