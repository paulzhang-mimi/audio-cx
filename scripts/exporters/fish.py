"""Fish-Speech 导出器: 44.1kHz, SPK1/ 目录, wav + .lab 格式。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from exporters.base import BaseExporter, ExportResult


class FishExporter(BaseExporter):
    model_name = "fish"
    target_sr = 44100
    label = "Fish-Speech"

    def export(self, clips_dir: Path, manifest: Path, out_dir: Path,
               speaker: str = "SPK1", **kwargs) -> ExportResult:
        spk_dir = out_dir / speaker
        spk_dir.mkdir(parents=True, exist_ok=True)

        # 读 manifest 拿 text
        items = []
        if manifest.exists():
            with open(manifest, "r", encoding="utf-8") as f:
                for line in f:
                    items.append(json.loads(line))

        count = 0
        for idx, clip in enumerate(sorted(clips_dir.glob("*.wav"))):
            text = items[idx]["text"] if idx < len(items) else ""
            stem = f"{idx:04d}"
            _resample_copy(clip, spk_dir / f"{stem}.wav", self.target_sr)
            with open(spk_dir / f"{stem}.lab", "w", encoding="utf-8") as f:
                f.write(text)
            count += 1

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
