"""阶段3: pyannote.audio 说话人分离(community-1,离线,GPU)。

输入: work/<video_stem>/audio.wav
输出: work/<video_stem>/diarization.json  [{start, end, speaker}, ...]

关键(实测确定):
  - 用 load_audio_as_dict 把 WAV 预加载成 waveform dict
  - pipeline 返回 DiarizeOutput,用 .speaker_diarization 取 Annotation
  - HF_HUB_OFFLINE=1 阻止联网(utils.py 顶部已设)
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

from utils import (
    get_processing_audio, get_project_root, load_audio_as_dict, load_config, write_json,
)

warnings.filterwarnings("ignore", message=".*torchcodec.*")


class StageError(Exception):
    pass

_pipeline = None


def get_pipeline(config: dict, root: Path):
    global _pipeline
    if _pipeline is None:
        import torch
        from pyannote.audio import Pipeline
        config_path = root / config["paths"]["diarization_config"]
        if not config_path.exists():
            raise StageError(f"diarization config 不存在: {config_path}")
        print(f"[s3] 加载 pipeline {config_path.parent.name} ...")
        _pipeline = Pipeline.from_pretrained(str(config_path))
        if config["diarization"]["device"] == "cuda" and torch.cuda.is_available():
            _pipeline.to(torch.device("cuda"))
            print(f"[s3] pipeline on GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("[s3] 警告: 使用 CPU")
        print("[s3] pipeline 加载完成")
    return _pipeline


def diarize(audio_wav: Path, config: dict, root: Path) -> list[dict]:
    pipeline = get_pipeline(config, root)
    audio_dict = load_audio_as_dict(audio_wav)

    kwargs = {}
    if config["diarization"]["min_speakers"] is not None:
        kwargs["min_speakers"] = config["diarization"]["min_speakers"]
    if config["diarization"]["max_speakers"] is not None:
        kwargs["max_speakers"] = config["diarization"]["max_speakers"]

    out = pipeline(audio_dict, **kwargs)
    annotation = out.speaker_diarization  # DiarizeOutput -> Annotation

    result = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        result.append({
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": speaker,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description="阶段3: 说话人分离")
    parser.add_argument("--video", help="只处理指定视频名")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    work_root = root / config["paths"]["work_dir"]
    targets = sorted(work_root.iterdir()) if work_root.exists() else []
    if args.video:
        targets = [t for t in targets if t.name == args.video]

    for vdir in targets:
        audio_wav = get_processing_audio(vdir, config)
        if not audio_wav.exists():
            print(f"[s3] 跳过 {vdir.name}: 无 {audio_wav.name}")
            continue
        out_json = vdir / "diarization.json"
        if out_json.exists():
            print(f"[s3] 跳过 {vdir.name}: diarization.json 已存在")
            continue
        print(f"[s3] 分离 {vdir.name} ...")
        segments = diarize(audio_wav, config, root)
        write_json(out_json, segments)
        speakers = sorted({s["speaker"] for s in segments})
        print(f"[s3] {vdir.name}: {len(segments)} 段, 说话人 {speakers}")


if __name__ == "__main__":
    main()
