"""阶段2: faster-whisper 转写,输出带时间戳的 transcript.json。

输入: work/<video_stem>/audio.wav
输出: work/<video_stem>/transcript.json  [{start, end, text}, ...]
GPU 加速(WSL cuda + float16)。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from faster_whisper import WhisperModel

from utils import get_project_root, load_config, write_json


class StageError(Exception):
    pass

_model: WhisperModel | None = None


def get_model(config: dict, root: Path) -> WhisperModel:
    global _model
    if _model is None:
        model_dir = root / config["paths"]["whisper_model"]
        if not model_dir.exists():
            raise StageError(f"whisper 模型目录不存在: {model_dir}")
        print(f"[s2] 加载 whisper {model_dir.name} ({config['asr']['device']}) ...")
        _model = WhisperModel(
            str(model_dir),
            device=config["asr"]["device"],
            compute_type=config["asr"]["compute_type"],
        )
        print("[s2] 模型加载完成")
    return _model


def transcribe(audio_wav: Path, config: dict, root: Path) -> list[dict]:
    model = get_model(config, root)
    language = config["asr"]["language"]
    segments, info = model.transcribe(
        str(audio_wav), language=language,
        vad_filter=True, beam_size=5,
    )
    result = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            result.append({
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": text,
            })
    return result


def main():
    parser = argparse.ArgumentParser(description="阶段2: 转写")
    parser.add_argument("--video", help="只处理指定视频名")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    work_root = root / config["paths"]["work_dir"]
    targets = sorted(work_root.iterdir()) if work_root.exists() else []
    if args.video:
        targets = [t for t in targets if t.name == args.video]

    for vdir in targets:
        from utils import get_processing_audio
        audio_wav = get_processing_audio(vdir, config)
        if not audio_wav.exists():
            print(f"[s2] 跳过 {vdir.name}: 无 {audio_wav.name}")
            continue
        out_json = vdir / "transcript.json"
        if out_json.exists():
            print(f"[s2] 跳过 {vdir.name}: transcript.json 已存在")
            continue
        print(f"[s2] 转写 {vdir.name} ...")
        segments = transcribe(audio_wav, config, root)
        write_json(out_json, segments)
        print(f"[s2] {vdir.name}: {len(segments)} 段 -> transcript.json")


if __name__ == "__main__":
    main()
