"""Qwen3-TTS 导出器: 24kHz, manifest.jsonl 格式。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from exporters.base import BaseExporter, ExportResult


class QwenExporter(BaseExporter):
    model_name = "qwen"
    target_sr = 24000
    label = "Qwen3-TTS"

    def export(self, clips_dir: Path, manifest: Path, out_dir: Path,
               **kwargs) -> ExportResult:
        out_clips = out_dir / "clips"
        out_clips.mkdir(parents=True, exist_ok=True)
        count = 0
        for clip in sorted(clips_dir.glob("*.wav")):
            _resample_copy(clip, out_clips / clip.name, self.target_sr)
            count += 1
        if manifest.exists():
            shutil.copy2(manifest, out_dir / "manifest.jsonl")
        return ExportResult(
            model=self.model_name, count=count,
            sample_rate=self.target_sr, output_dir=out_dir,
        )


def _resample_copy(src: Path, dst: Path, target_sr: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s16le",
        str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"重采样失败 {src.name}: {r.stderr[-300:]}")
