"""阶段6: 音频响度匹配(归一化)。

输入: output/<video>/clips/*.wav  (s5 切好的片段)
输出: 原地覆盖(每个 clip 归一化到统一响度)

原理: 用 pyloudnorm 实现 ITU-R BS.1770-4 响度标准。
  1. 先峰值归一化到 -1 dBTP(防削波)
  2. 再响度归一化到目标 LUFS(如 -18,语音标准)

为什么需要:TTS 训练要求所有样本响度一致,否则模型学到混乱的音量模式。
参考: FishAudio/audio-preprocess 同款算法。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


class StageError(Exception):
    pass


def loudness_normalize(wav_path: Path, target_lufs: float) -> tuple[bool, float, float]:
    """对单个 wav 做响度归一化。原地覆盖。
    返回 (是否处理, 原响度LUFS, 新响度LUFS)。
    """
    import pyloudnorm as pyln

    data, sr = sf.read(str(wav_path))
    # soundfile 返回 (samples,) 单声道或 (samples, channels) 多声道
    # pyloudnorm 期望的正是 (samples, channels),直接用,不要 reshape
    audio = data

    # 测量原始响度
    meter = pyln.Meter(sr)
    try:
        original_lufs = meter.integrated_loudness(audio)
    except Exception:
        # 极短或静音片段无法测响度,跳过
        return False, float("nan"), float("nan")

    if np.isnan(original_lufs) or np.isinf(original_lufs):
        return False, float("nan"), float("nan")

    # 先响度归一化到目标,再限制峰值防削波
    # (顺序很重要:短 clip 若先 peak 放大会导致响度归一化时 peak 过冲)
    audio_norm = pyln.normalize.loudness(audio, original_lufs, target_lufs)
    # 如果归一化后 peak 超过 -1 dBTP,压回去防削波
    current_peak_db = 20 * np.log10(np.max(np.abs(audio_norm)) + 1e-10)
    if current_peak_db > -1.0:
        audio_norm = pyln.normalize.peak(audio_norm, -1.0)

    # 写回(保持原声道布局)
    sf.write(str(wav_path), audio_norm, sr)
    return True, original_lufs, target_lufs


def main():
    parser = argparse.ArgumentParser(description="阶段6: 响度匹配")
    parser.add_argument("--video", help="只处理指定视频名")
    parser.add_argument("--force", action="store_true", help="强制重做(忽略标记)")
    args = parser.parse_args()

    from utils import get_project_root, load_config

    config = load_config()
    root = get_project_root(config)
    target_lufs = config.get("loudness", {}).get("target_lufs", -18.0)
    enabled = config.get("loudness", {}).get("enabled", True)

    if not enabled:
        print("[s6] loudness.enabled=false,跳过")
        return

    output_root = root / config["paths"]["output_dir"]
    if not output_root.exists():
        print(f"[s6] 输出目录不存在: {output_root}")
        return

    video_dirs = sorted(d for d in output_root.iterdir() if d.is_dir())
    if args.video:
        video_dirs = [d for d in video_dirs if d.name == args.video]

    for vdir in video_dirs:
        clips_dir = vdir / "clips"
        marker = vdir / "loudness_done.flag"
        if marker.exists() and not args.force:
            print(f"[s6] 跳过 {vdir.name}: 已完成")
            continue
        if not clips_dir.exists():
            print(f"[s6] 跳过 {vdir.name}: 无 clips/")
            continue

        clips = sorted(clips_dir.glob("*.wav"))
        print(f"[s6] {vdir.name}: 归一化 {len(clips)} 个片段到 {target_lufs} LUFS ...")
        done, skipped = 0, 0
        loudness_before = []
        for clip in clips:
            try:
                processed, orig, new = loudness_normalize(clip, target_lufs)
                if processed:
                    done += 1
                    loudness_before.append(orig)
                else:
                    skipped += 1
            except Exception as e:
                print(f"[s6]   {clip.name} 失败: {e}")
                skipped += 1

        marker.write_text(f"target={target_lufs} done={done} skipped={skipped}")
        if loudness_before:
            import statistics
            avg = statistics.mean(loudness_before)
            print(f"[s6] {vdir.name}: 完成 {done} 跳过 {skipped} "
                  f"(原平均响度 {avg:.1f} LUFS → {target_lufs})")


if __name__ == "__main__":
    main()
