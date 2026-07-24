"""阶段 s4b: 导出人工审核文件。

输入: work/<video>/target_segments.json + vocals.wav
输出: review.wav + review.csv (wav_csv 模式) 或 review_full.wav + review_audacity.txt (audacity 模式)
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

GAP_SECONDS = 0.5


class S4bReview(Stage):
    name = "s4b"
    description = "导出审核文件"
    produces = ["review.csv"]  # wav_csv 模式; audacity 模式检查 review_audacity.txt
    requires = ["target_segments.json"]

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import read_json

        fmt = ctx.config.get("review", {}).get("format", "wav_csv")
        ts_path = ctx.vdir / "target_segments.json"
        if not ts_path.exists():
            return StageResult(ok=False, message="无 target_segments.json")

        ts = read_json(ts_path)
        if not ts.get("target_speaker"):
            return StageResult(ok=True, message="无目标角色,跳过审核导出")

        if fmt == "audacity":
            result_info = self._export_audacity(ctx, ts)
        else:
            result_info = self._export_wav_csv(ctx, ts)

        return StageResult(
            ok=True,
            artifacts=[ctx.vdir / (result_info.get("marker", "review.csv"))],
            message=f"{result_info.get('segments', 0)}段, {result_info.get('speech_seconds', 0)}s [{fmt}]",
        )

    def _get_audio_source(self, ctx: PipelineContext) -> Path:
        vocals = ctx.vdir / "vocals.wav"
        if vocals.exists():
            return vocals
        return ctx.vdir / "audio.wav"

    def _export_wav_csv(self, ctx: PipelineContext, ts: dict) -> dict:
        from utils import trim_silence

        segments = ts["segments"]
        audio_src = self._get_audio_source(ctx)
        sr = ctx.config["audio"]["sample_rate"]
        nonverbal_tag = ctx.config["output"].get("nonverbal_tag", "[non-verbal]")

        review_wav = ctx.vdir / "review.wav"
        review_csv = ctx.vdir / "review.csv"

        # 1. 生成 review.csv
        with open(review_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "start", "end", "duration", "text", "keep"])
            for idx, seg in enumerate(segments):
                dur = round(seg["end"] - seg["start"], 2)
                text = seg.get("text", "").strip()
                if not text:
                    text = nonverbal_tag
                writer.writerow([idx, seg["start"], seg["end"], dur, text, "true"])

        # 2. 生成 review.wav 拼接试听
        tmp_dir = Path(tempfile.mkdtemp(prefix="review_"))
        seg_files = []
        try:
            for idx, seg in enumerate(segments):
                seg_wav = tmp_dir / f"seg_{idx:04d}.wav"
                r = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(audio_src),
                     "-ss", str(seg["start"]), "-to", str(seg["end"]),
                     "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(seg_wav)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                )
                if r.returncode != 0 or not seg_wav.exists():
                    continue
                trim_silence(seg_wav)
                seg_files.append(seg_wav)

            if seg_files:
                silence = tmp_dir / "silence.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-i",
                     f"anullsrc=channel_layout=mono:sample_rate={sr}",
                     "-t", str(GAP_SECONDS), "-ar", str(sr), "-ac", "1",
                     "-c:a", "pcm_s16le", str(silence)],
                    capture_output=True,
                )
                list_file = tmp_dir / "filelist.txt"
                with open(list_file, "w", encoding="utf-8") as f:
                    for i, sf in enumerate(seg_files):
                        if i > 0:
                            f.write(f"file '{silence.as_posix()}'\n")
                        f.write(f"file '{sf.as_posix()}'\n")
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                     "-i", str(list_file), "-c:a", "pcm_s16le", str(review_wav)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                )
        finally:
            for f in tmp_dir.glob("*"):
                f.unlink()
            tmp_dir.rmdir()

        total_dur = sum(s["end"] - s["start"] for s in segments)
        return {"segments": len(segments), "speech_seconds": round(total_dur, 1), "marker": "review.csv"}

    def _export_audacity(self, ctx: PipelineContext, ts: dict) -> dict:
        segments = ts["segments"]
        audio_src = self._get_audio_source(ctx)
        nonverbal_tag = ctx.config["output"].get("nonverbal_tag", "[non-verbal]")

        review_full = ctx.vdir / "review_full.wav"
        labels_file = ctx.vdir / "review_audacity.txt"

        if not review_full.exists():
            shutil.copy2(audio_src, review_full)

        with open(labels_file, "w", encoding="utf-8") as f:
            for seg in segments:
                text = seg.get("text", "").strip()
                if not text:
                    text = nonverbal_tag
                f.write(f"{seg['start']:.3f}\t{seg['end']:.3f}\t{text}\n")

        total_dur = sum(s["end"] - s["start"] for s in segments)
        return {"segments": len(segments), "speech_seconds": round(total_dur, 1), "marker": "review_audacity.txt"}
