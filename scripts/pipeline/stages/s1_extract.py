"""阶段 s1: ffmpeg 抽音轨 → 16kHz 单声道 WAV。

输入: 视频文件或裸音频
输出: work/<video>/audio.wav
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext


class S1Extract(Stage):
    name = "s1"
    order: float = 1.0
    description = "抽音轨"
    produces = ["audio.wav"]
    requires = []  # 视频文件通过 ctx 传入,不在此检查

    def run(self, ctx: PipelineContext) -> StageResult:
        # video_path 从 ctx 推断
        video_exts = ctx.config["paths"]["video_extensions"]
        videos_dir = ctx.root / ctx.config["paths"]["videos_dir"]
        video_path = None
        for ext in video_exts:
            candidate = videos_dir / f"{ctx.video_name}{ext}"
            if candidate.exists():
                video_path = candidate
                break
        # 也检查 ctx.vdir 直接存不存在同名视频
        if video_path is None:
            # 从 work 恢复: ctx.vdir/audio.wav 已存在(由 is_done 跳过)
            raise RuntimeError(
                f"s1 需要视频文件但找不到 {ctx.video_name} 在 {videos_dir}"
            )

        out_wav = ctx.vdir / "audio.wav"
        sr = ctx.config["audio"]["sample_rate"]
        ch = ctx.config["audio"]["channels"]
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-ac", str(ch), "-ar", str(sr),
            "-c:a", "pcm_s16le", str(out_wav),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        if result.returncode != 0:
            return StageResult(
                ok=False,
                message=f"ffmpeg 抽音轨失败: {result.stderr[-300:] if result.stderr else 'no stderr'}",
            )
        return StageResult(ok=True, artifacts=[out_wav], message="完成")
