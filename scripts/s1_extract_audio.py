"""阶段1: ffmpeg 把视频音轨抽成 16kHz 单声道 WAV。

输入: 视频
输出: work/<video_stem>/audio.wav
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from utils import ensure_dir, get_project_root, load_config, work_dir_for


class StageError(Exception):
    pass


def extract_audio(video_path: Path, config: dict, root: Path) -> Path:
    out_dir = work_dir_for(root, config, video_path)
    ensure_dir(out_dir)
    out_wav = out_dir / "audio.wav"

    sr = config["audio"]["sample_rate"]
    ch = config["audio"]["channels"]
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", str(ch), "-ar", str(sr),
        "-c:a", "pcm_s16le", str(out_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise StageError(
            f"ffmpeg 抽音轨失败 (code={result.returncode}): "
            f"{result.stderr[-500:] if result.stderr else 'no stderr'}"
        )
    return out_wav


def main():
    parser = argparse.ArgumentParser(description="阶段1: 抽音轨")
    parser.add_argument("--video", help="只处理指定视频名(不含扩展名),如 01")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)

    video_exts = config["paths"]["video_extensions"]
    videos_dir = root / config["paths"]["videos_dir"]
    videos = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in video_exts
    )
    if args.video:
        videos = [v for v in videos if v.stem == args.video]
    if not videos:
        print(f"[s1] 未找到视频于 {videos_dir}")
        return
    for v in videos:
        out = extract_audio(v, config, root)
        print(f"[s1] {v.name} -> {out}")


if __name__ == "__main__":
    main()
