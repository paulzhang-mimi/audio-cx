"""阶段 s5: 切片输出。

TTS 模式: 切单句小文件 + 生成 JSONL 清单(训练用)
输入: work/<video>/vocals.wav(或 audio.wav) + target_segments.json
输出: output/<video>/clips/<video>_NNNN.wav + manifest.jsonl
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext


def _run_ffmpeg(cmd: list[str], err_ctx: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{err_ctx}: {r.stderr[-300:]}")


class S5Slice(Stage):
    name = "s5"
    description = "切片输出"
    produces = []  # 动态: manifest.jsonl 在 out_dir 下,不走 vdir
    requires = ["target_segments.json"]

    def is_done(self, ctx: PipelineContext) -> bool:
        manifest = ctx.out_dir / "manifest.jsonl"
        return manifest.exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import ensure_dir, read_json, trim_silence

        # 选切片源: vocals 优先(与训练数据同源,无 BGM),回退 audio.wav
        source = ctx.config["output"].get("source", "vocals")
        if source == "vocals":
            audio_src = ctx.vdir / "vocals.wav"
            if not audio_src.exists():
                audio_src = ctx.vdir / "audio.wav"
        else:
            audio_src = ctx.vdir / "audio.wav"
        if not audio_src.exists():
            return StageResult(ok=False, message=f"切片源不存在: {audio_src}")

        ts_data = read_json(ctx.vdir / "target_segments.json")
        segments, review_source = self._get_segments(ctx, ts_data)

        out_dir = ensure_dir(ctx.out_dir)
        clips_dir = ensure_dir(out_dir / "clips")

        min_dur = ctx.config["output"]["min_duration"]
        max_dur = ctx.config["output"]["max_duration"]
        nonverbal_tag = ctx.config["output"].get("nonverbal_tag", "[non-verbal]")
        do_trim = ctx.config["output"].get("trim_silence", True)
        name = ctx.video_name

        manifest = []
        total, kept, skipped_short, skipped_long = 0, 0, 0, 0
        n_speech, n_nonverbal = 0, 0

        for seg in segments:
            total += 1
            dur = seg["end"] - seg["start"]
            text = seg.get("text", "").strip()
            if dur < min_dur:
                skipped_short += 1
                continue
            if dur > max_dur:
                skipped_long += 1
                continue

            is_nonverbal = not text
            if is_nonverbal:
                text = nonverbal_tag
                n_nonverbal += 1
            else:
                n_speech += 1

            idx = f"{kept:04d}"
            clip_name = f"{name}_{idx}.wav"
            clip_path = clips_dir / clip_name

            _run_ffmpeg(
                ["ffmpeg", "-y", "-i", str(audio_src),
                 "-ss", str(seg["start"]), "-to", str(seg["end"]),
                 "-c:a", "pcm_s16le", str(clip_path)],
                f"切片失败 {clip_name}",
            )
            actual_dur = trim_silence(clip_path) if do_trim else dur

            manifest.append({
                "audio": f"clips/{clip_name}",
                "clip": clip_name,          # 稳定主键: 下游 fish/s8 按文件名 join, 不再依赖下标顺序
                "text": text,
                "duration": round(actual_dur, 2),
                "type": "nonverbal" if is_nonverbal else "speech",
            })
            kept += 1

        manifest_path = out_dir / "manifest.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as f:
            for item in manifest:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        return StageResult(
            ok=True, artifacts=[manifest_path],
            message=(f"保留 {kept}/{total} 段 (语音{n_speech} 情绪声{n_nonverbal} "
                     f"| 短{skipped_short} 长{skipped_long}), 来自 {review_source}"),
        )

    def _get_segments(self, ctx: PipelineContext, ts_data: dict) -> tuple[list[dict], str]:
        """决定切片来源: 审核文件优先。"""
        fmt = ctx.config.get("review", {}).get("format", "wav_csv")
        # 优先按格式
        if fmt == "audacity":
            labels = ctx.vdir / "review_audacity.txt"
            if labels.exists():
                return load_audacity_labels(labels), "review_audacity.txt"
        else:
            review_csv = ctx.vdir / "review.csv"
            if review_csv.exists():
                return load_review_segments(review_csv), "review.csv"
        # 回退: 尝试任一审核文件
        review_csv = ctx.vdir / "review.csv"
        labels = ctx.vdir / "review_audacity.txt"
        if review_csv.exists():
            return load_review_segments(review_csv), "review.csv"
        if labels.exists():
            return load_audacity_labels(labels), "review_audacity.txt"
        return ts_data["segments"], "target_segments.json"


def load_review_segments(review_csv: Path, config: dict | None = None) -> list[dict]:
    segments = []
    with open(review_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            keep = row["keep"].strip().lower()
            if keep not in ("true", "1", "yes"):
                continue
            segments.append({
                "start": float(row["start"]),
                "end": float(row["end"]),
                "text": row["text"].strip(),
            })
    return segments


def load_audacity_labels(labels_file: Path) -> list[dict]:
    segments = []
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                try:
                    segments.append({
                        "start": float(parts[0]),
                        "end": float(parts[1]),
                        "text": "\t".join(parts[2:]).strip(),
                    })
                except ValueError:
                    continue
    return segments
