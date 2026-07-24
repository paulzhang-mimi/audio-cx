"""Pipeline 引擎: 阶段调度、断点续传、失败处理。

用法:
    engine = PipelineEngine(stages, config, root)
    ctx = PipelineContext(video_name="01", vdir=..., out_dir=..., config=config, root=root)
    results = engine.run(ctx)
    status = engine.status(ctx)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .stage import Stage, StageResult

logger = logging.getLogger("engine")


@dataclass
class PipelineContext:
    """流水线上下文 — 封装一个视频所需的所有路径和配置。"""
    video_name: str
    vdir: Path          # work/<video>/
    out_dir: Path       # output/<video>/
    config: dict
    root: Path
    force_stage: float | None = None


class PipelineEngine:
    """流水线引擎。

    负责:
      - 阶段调度(按 stage_number 排序)
      - 断点续传(已完成阶段跳过)
      - 强制重跑(--force-stage)
      - 人工审核卡点(检测 review.done)
      - 失败隔离(单阶段失败不阻塞其他视频)
    """

    def __init__(self, stages: list[Stage], config: dict, root: Path):
        self.stages = sorted(stages, key=lambda s: s.stage_number)
        self.config = config
        self.root = root

    def _stage_done(self, stage: Stage, ctx: PipelineContext) -> bool:
        """检查阶段是否完成(考虑 force_stage)。"""
        if ctx.force_stage is not None and stage.stage_number >= ctx.force_stage:
            return False
        return stage.is_done(ctx)

    def _check_review_block(self, stage: Stage, ctx: PipelineContext) -> StageResult | None:
        """检查人工审核卡点(s5 需要审核通过后才运行)。s6/s7/s8 不检查。"""
        if stage.name != "s5":  # 只有 s5 需要审核通过
            return None
        # 检查是否有审核文件但没有 review.done
        review_done = ctx.vdir / "review.done"
        review_csv = ctx.vdir / "review.csv"
        audacity_labels = ctx.vdir / "review_audacity.txt"
        has_review = review_csv.exists() or audacity_labels.exists()
        if has_review and not review_done.exists():
            fmt = self.config.get("review", {}).get("format", "wav_csv")
            lines = [f"s4b 已导出审核文件,等待人工审核:"]
            if fmt == "audacity" and audacity_labels.exists():
                lines.append(f"  1. Audacity 打开 {ctx.vdir / 'review_full.wav'}")
                lines.append(f"  2. 导入标签 {audacity_labels},编辑后导出覆盖")
            else:
                lines.append(f"  1. 听 {ctx.vdir / 'review.wav'}")
                lines.append(f"  2. 编辑 {review_csv}(keep=false 剔除 / 改 text 修正)")
            lines.append(f"  3. 完成后创建标记: {review_done}")
            lines.append(f"  4. 重跑 pipeline 继续")
            return StageResult(ok=False, message="\n".join(lines), needs_review=True)
        return None

    def run(self, ctx: PipelineContext) -> list[StageResult]:
        """执行流水线,返回各阶段执行结果列表。"""
        results: list[StageResult] = []

        for stage in self.stages:
            # 检查是否要跳过
            skip_reason = None

            # 1. demucs 开关
            if stage.name == "s1b" and not self.config.get("demucs", {}).get("enabled", False):
                skip_reason = "demucs.enabled=false"
            # 2. denoise 开关
            if stage.name == "s1c" and not self.config.get("denoise", {}).get("enabled", True):
                skip_reason = "denoise.enabled=false"
            # 3. loudness 开关
            if stage.name == "s6" and not self.config.get("loudness", {}).get("enabled", True):
                skip_reason = "loudness.enabled=false"
            # 4. validate 开关
            if stage.name == "s8" and not self.config.get("validate", {}).get("enabled", True):
                skip_reason = "validate.enabled=false"

            if skip_reason:
                logger.info("[%s] %s 跳过: %s", ctx.video_name, stage.name, skip_reason)
                results.append(StageResult(ok=True, message=f"跳过: {skip_reason}"))
                continue

            # 5. 人工审核卡点
            block = self._check_review_block(stage, ctx)
            if block is not None:
                results.append(block)
                break

            # 6. 断点续传
            if self._stage_done(stage, ctx):
                results.append(StageResult(ok=True, message=f"已完成,跳过"))
                continue

            # 7. 检查前置依赖
            missing = stage.check_prerequisites(ctx)
            if missing:
                results.append(StageResult(
                    ok=False,
                    message=f"缺少前置产物: {missing}",
                ))
                break

            # 8. 执行
            logger.info("[%s] 运行 %s (%s) ...", ctx.video_name, stage.name, stage.description)
            try:
                result = stage.run(ctx)
                results.append(result)
                if not result.ok:
                    logger.error("[%s] %s 失败: %s", ctx.video_name, stage.name, result.message)
                    break
            except Exception as e:
                # logger.exception 保留完整 traceback(原代码只存 str(e) 丢失 traceback,
                # 本次踩过 slice 静默失败的坑——异常信息被吞)。message 仍存 str(e) 给 status 用。
                logger.exception("[%s] %s 异常", ctx.video_name, stage.name)
                results.append(StageResult(ok=False, message=str(e)))
                break

        return results

    def status(self, ctx: PipelineContext) -> dict[str, Any]:
        """返回各阶段完成状态(用于 status 子命令)。"""
        stages_status = {}
        for stage in self.stages:
            done = stage.is_done(ctx)
            stages_status[stage.name] = {
                "description": stage.description,
                "done": done,
                "produces": [str(ctx.vdir / p) for p in stage.produces],
            }
        review_done = (ctx.vdir / "review.done").exists()
        return {
            "video": ctx.video_name,
            "stages": stages_status,
            "review_done": review_done,
        }


def build_default_engine(config: dict, root: Path) -> PipelineEngine:
    """公共工厂: 按 config 装配默认的 11 阶段流水线引擎。

    cli.py 和 pipeline.py 共用此工厂, 消除两处重复的 stage import + 装配。
    ASR 引擎按 config.asr.engine 选择 sensevoice(默认) / whisper。
    """
    # 导入所有阶段(lazy, 避免引擎模块加载即拖入重依赖)
    from pipeline.stages.s1_extract import S1Extract
    from pipeline.stages.s1b_separate import S1bSeparate
    from pipeline.stages.s1c_denoise import S1cDenoise
    from pipeline.stages.s2_sensevoice import S2SenseVoice
    from pipeline.stages.s2_transcribe import S2Whisper
    from pipeline.stages.s3_diarize import S3Diarize
    from pipeline.stages.s4_match import S4Match
    from pipeline.stages.s4b_review import S4bReview
    from pipeline.stages.s5_slice import S5Slice
    from pipeline.stages.s6_loudness import S6Loudness
    from pipeline.stages.s7_export import S7Export
    from pipeline.stages.s8_validate import S8Validate

    # 按配置选择 ASR 引擎
    asr_engine = config.get("asr", {}).get("engine", "sensevoice")
    asr_stage = S2Whisper() if asr_engine == "whisper" else S2SenseVoice()

    stages = [
        S1Extract(), S1bSeparate(), S1cDenoise(),
        asr_stage, S3Diarize(), S4Match(),
        S4bReview(), S5Slice(), S6Loudness(),
        S7Export(), S8Validate(),
    ]
    return PipelineEngine(stages, config, root)
