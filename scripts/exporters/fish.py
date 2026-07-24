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
               speaker: str = "SPK1", target_sr: int | None = None, **kwargs) -> ExportResult:
        # target_sr 由 s7 按配置传入; 不再改 self.target_sr(避免污染导出器单例)
        sr = target_sr if target_sr is not None else self.target_sr
        spk_dir = out_dir / speaker
        spk_dir.mkdir(parents=True, exist_ok=True)

        # 读 manifest, 按 clip 文件名建索引(稳定主键, 不依赖行顺序)
        items_by_clip: dict[str, dict] = {}
        if manifest.exists():
            with open(manifest, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    clip_name = item.get("clip")
                    if clip_name:
                        items_by_clip[clip_name] = item

        count = 0
        missing = 0
        for clip in sorted(clips_dir.glob("*.wav")):
            item = items_by_clip.get(clip.name)
            if item is None:
                # manifest 找不到该 clip: 跳过(不写空 .lab, 避免音文错位脏数据)
                missing += 1
                print(f"[fish] 跳过 {clip.name}: manifest 中无对应记录")
                continue
            text = item.get("text", "")
            # 保留原 clip 名作主键, 不再按下标重编号(消除下标错位隐患)
            stem = clip.stem
            _resample_copy(clip, spk_dir / f"{stem}.wav", sr)
            with open(spk_dir / f"{stem}.lab", "w", encoding="utf-8") as f:
                f.write(text)
            count += 1

        if missing:
            print(f"[fish] 共 {missing} 个 clip 因 manifest 缺失被跳过")
        return ExportResult(
            model=self.model_name, count=count,
            sample_rate=sr, output_dir=out_dir,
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
