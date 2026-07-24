"""阶段 s6: 音频响度匹配(归一化)。

输入: output/<video>/clips/*.wav
输出: 原地覆盖(每个 clip 归一化到统一响度), loudness_done.flag
"""

from __future__ import annotations

import logging
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s6")


class S6Loudness(Stage):
    name = "s6"
    order: float = 6.0
    description = "响度匹配"
    produces = []  # 动态: loudness_done.flag 在 out_dir
    requires = []  # clips 目录, 非单一文件

    def skip_if(self, ctx: PipelineContext) -> bool:
        # loudness.enabled=false 时跳过
        return not ctx.config.get("loudness", {}).get("enabled", True)

    def is_done(self, ctx: PipelineContext) -> bool:
        return (ctx.out_dir / "loudness_done.flag").exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        import pyloudnorm as pyln

        target_lufs = ctx.config.get("loudness", {}).get("target_lufs", -18.0)
        clips_dir = ctx.out_dir / "clips"
        if not clips_dir.exists():
            return StageResult(ok=False, message=f"无 clips/ 目录: {clips_dir}")

        clips = sorted(clips_dir.glob("*.wav"))
        if not clips:
            return StageResult(ok=True, message="无片段")

        logger.info(f"{ctx.video_name}: 归一化 {len(clips)} 个片段到 {target_lufs} LUFS ...")
        done, skipped_short, failed = 0, 0, 0
        failed_clips: list[str] = []
        loudness_before = []

        for clip in clips:
            try:
                data, sr = sf.read(str(clip))
                audio = data
                meter = pyln.Meter(sr)
                try:
                    original_lufs = meter.integrated_loudness(audio)
                except Exception:
                    # pyloudnorm 块大小 0.4s, 短片段测不出响度 — 正常跳过, 非错误
                    skipped_short += 1
                    continue

                if np.isnan(original_lufs) or np.isinf(original_lufs):
                    skipped_short += 1
                    continue

                audio_norm = pyln.normalize.loudness(audio, original_lufs, target_lufs)
                current_peak_db = 20 * np.log10(np.max(np.abs(audio_norm)) + 1e-10)
                if current_peak_db > -1.0:
                    audio_norm = pyln.normalize.peak(audio_norm, -1.0)

                sf.write(str(clip), audio_norm, sr)
                done += 1
                loudness_before.append(original_lufs)
            except Exception as e:
                # 真实处理失败(IO/格式/编码异常)— 记录, 不写 done flag
                logger.error(f"{clip.name} 处理失败: {e}")
                failed += 1
                failed_clips.append(clip.name)

        # 质量门: 有真实失败时, 不写 loudness_done.flag, 让流程在此卡住暴露问题
        # (否则 is_done 报完成, 下游 s7 会用未归一化的 clip 产出不一致响度的训练数据)
        if failed > 0:
            avg = statistics.mean(loudness_before) if loudness_before else float("nan")
            return StageResult(
                ok=False,
                message=(f"{failed} 个 clip 响度处理失败(已成功 {done}, "
                         f"短跳过 {skipped_short}, 原平均 {avg:.1f} LUFS)。"
                         f"失败: {failed_clips[:10]}"
                         f"{'...' if len(failed_clips) > 10 else ''}"),
            )

        (ctx.out_dir / "loudness_done.flag").write_text(
            f"target={target_lufs} done={done} "
            f"skipped_short={skipped_short} failed={failed}")
        avg = statistics.mean(loudness_before) if loudness_before else float("nan")
        return StageResult(
            ok=True,
            artifacts=[ctx.out_dir / "loudness_done.flag"],
            message=f"完成 {done} 短跳过 {skipped_short} (原平均 {avg:.1f} LUFS -> {target_lufs})",
        )
