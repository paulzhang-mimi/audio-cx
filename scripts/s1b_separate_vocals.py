"""阶段1.5: Demucs 人声分离(去伴奏/BGM)。

输入: work/<video_stem>/audio.wav
输出: work/<video_stem>/vocals.wav  (纯人声,16kHz 单声道)

原理: 用 htdemucs 模型把音频拆成 drums/bass/other/vocals 四轨,只保留 vocals。
默认在 config 中可开关(demucs.enabled)。处理后的 vocals.wav 供后续 s2/s3 使用,
替代原始 audio.wav(更干净 → 转写/分离更准)。

GPU 加速。模型首次运行会从网络下载 htdemucs(约 80MB)。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchaudio

from utils import get_project_root, load_config, work_dir_for


class StageError(Exception):
    pass

_model = None


def get_model():
    """加载 htdemucs 模型(进程级单例)。"""
    global _model
    if _model is None:
        from demucs.pretrained import get_model as _get_model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[s1b] 加载 htdemucs ({device}) ...")
        _model = _get_model("htdemucs")
        _model.to(torch.device(device))
        print(f"[s1b] htdemucs 加载完成")
    return _model


def separate_vocals(audio_wav: Path, config: dict, root: Path) -> Path:
    """分离人声,输出 vocals.wav。"""
    from demucs.apply import apply_model

    model = get_model()
    device = next(model.parameters()).device
    target_sr = config["audio"]["sample_rate"]

    # 读音频(demucs 需要立体声 44.1kHz)
    wav, sr = torchaudio.load(str(audio_wav))  # (channels, time)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)  # 单声道→立体声
    # demucs htdemucs 训练于 44.1kHz,需要重采样
    if sr != 44100:
        wav = torchaudio.functional.resample(wav, sr, 44100)
        sr = 44100
    wav = wav.unsqueeze(0).to(device)  # (1, 2, time)

    shifts = config.get("demucs", {}).get("shifts", 1)
    overlap = config.get("demucs", {}).get("overlap", 0.25)
    print(f"[s1b] 分离中 (shifts={shifts}, overlap={overlap}) ...")
    with torch.no_grad():
        sources = apply_model(model, wav, shifts=shifts, split=True,
                              overlap=overlap, progress=True)
    # sources: (1, 4, 2, time)  顺序: drums, bass, other, vocals
    del wav
    torch.cuda.empty_cache()

    vocals = sources[0, 3].cpu()  # (2, time)
    del sources

    # 转回单声道 + 目标采样率
    if vocals.shape[0] == 2:
        vocals = vocals.mean(dim=0, keepdim=True)  # 立体声→单声道
    if sr != target_sr:
        vocals = torchaudio.functional.resample(vocals, sr, target_sr)

    # audio_wav 在 work/<video>/audio.wav,vocals 输出到同目录
    out_wav = audio_wav.parent / "vocals.wav"
    torchaudio.save(str(out_wav), vocals, target_sr)
    return out_wav


def main():
    parser = argparse.ArgumentParser(description="阶段1.5: Demucs 人声分离")
    parser.add_argument("--video", help="只处理指定视频名")
    args = parser.parse_args()

    config = load_config()
    # 检查是否启用
    if not config.get("demucs", {}).get("enabled", False):
        print("[s1b] demucs 未启用(config: demucs.enabled=false),跳过")
        return

    root = get_project_root(config)
    work_root = root / config["paths"]["work_dir"]
    targets = sorted(work_root.iterdir()) if work_root.exists() else []
    if args.video:
        targets = [t for t in targets if t.name == args.video]

    for vdir in targets:
        audio_wav = vdir / "audio.wav"
        if not audio_wav.exists():
            print(f"[s1b] 跳过 {vdir.name}: 无 audio.wav")
            continue
        out_wav = vdir / "vocals.wav"
        if out_wav.exists():
            print(f"[s1b] 跳过 {vdir.name}: vocals.wav 已存在")
            continue
        try:
            result = separate_vocals(audio_wav, config, root)
            print(f"[s1b] {vdir.name} -> {result}")
        except Exception as e:
            print(f"[s1b] {vdir.name} 失败: {e}")
            raise


if __name__ == "__main__":
    main()
