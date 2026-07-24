"""阶段7: 导出训练集(支持多模型格式 + 按模型重采样)。

从 s5 切好、s6 响度匹配过的 clips(16kHz),导出不同 TTS 模型的训练集格式。
每个模型按其原生采样率重采样(config: export.sample_rates)。

支持的格式(config: export.models,列表):
  - qwen:  Qwen3-TTS(24kHz)— manifest.jsonl(每行 {audio, text, ...})
  - fish:  Fish-Speech(44.1kHz)— 每句一个 .wav + 同名 .lab,按说话人分 SPK1/ 目录

输出结构:
  output/<video>/
    clips/                  ← s5 切的原始片段(16kHz,s6 已做响度)
    manifest.jsonl          ← 通用清单(16kHz,s5 生成)
    datasets/
      qwen/                 ← 24kHz(Qwen3-TTS 原生)
        clips/
        manifest.jsonl
      fish/                 ← 44.1kHz(Fish-Speech 原生)
        SPK1/
          0000.wav
          0000.lab
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from utils import get_project_root, load_config, read_json


class StageError(Exception):
    pass


def _resample_copy(src: Path, dst: Path, target_sr: int) -> None:
    """用 ffmpeg 把音频重采样到 target_sr 并复制到 dst。
    保持单声道 pcm_s16le。"""
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s16le",
        str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise StageError(f"重采样失败 {src.name}: {r.stderr[-300:]}")


def export_qwen(src_clips_dir: Path, manifest_src: Path, out_dir: Path,
                target_sr: int = 24000) -> int:
    """导出 Qwen3-TTS 格式: 重采样 clips(24kHz) + 复制 manifest.jsonl。"""
    out_clips = out_dir / "clips"
    out_clips.mkdir(parents=True, exist_ok=True)
    count = 0
    for clip in sorted(src_clips_dir.glob("*.wav")):
        _resample_copy(clip, out_clips / clip.name, target_sr)
        count += 1
    # 复制清单(s5 生成的 manifest.jsonl 已是 qwen 格式,音频路径不变)
    if manifest_src.exists():
        import shutil
        shutil.copy2(manifest_src, out_dir / "manifest.jsonl")
    return count


def export_fish(src_clips_dir: Path, manifest_src: Path,
                out_dir: Path, speaker: str = "SPK1",
                target_sr: int = 44100) -> int:
    """导出 Fish-Speech 格式: 重采样 wav(44.1kHz) + 同名 .lab,放 SPK1/ 目录。"""
    spk_dir = out_dir / speaker
    spk_dir.mkdir(parents=True, exist_ok=True)

    # 读 manifest 拿 text
    items = []
    if manifest_src.exists():
        with open(manifest_src, "r", encoding="utf-8") as f:
            for line in f:
                items.append(json.loads(line))

    count = 0
    for idx, clip in enumerate(sorted(src_clips_dir.glob("*.wav"))):
        text = items[idx]["text"] if idx < len(items) else ""
        stem = f"{idx:04d}"
        # 重采样 wav
        _resample_copy(clip, spk_dir / f"{stem}.wav", target_sr)
        # 写 .lab(纯文本一行,UTF-8)
        with open(spk_dir / f"{stem}.lab", "w", encoding="utf-8") as f:
            f.write(text)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="阶段7: 导出训练集")
    parser.add_argument("--video", help="只处理指定视频名")
    parser.add_argument("--force", action="store_true", help="强制重新生成")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    models = config.get("export", {}).get("models", ["qwen"])
    output_root = root / config["paths"]["output_dir"]
    if not output_root.exists():
        print(f"[s7] 输出目录不存在: {output_root}")
        return

    video_dirs = sorted(d for d in output_root.iterdir() if d.is_dir())
    if args.video:
        video_dirs = [d for d in video_dirs if d.name == args.video]

    for vdir in video_dirs:
        clips_dir = vdir / "clips"
        manifest = vdir / "manifest.jsonl"
        datasets_dir = vdir / "datasets"
        marker = vdir / "export_done.flag"

        if marker.exists() and not args.force:
            print(f"[s7] 跳过 {vdir.name}: 已导出(用 --force 重做)")
            continue
        if not clips_dir.exists() or not manifest.exists():
            print(f"[s7] 跳过 {vdir.name}: 无 clips/ 或 manifest.jsonl")
            continue

        sample_rates = config.get("export", {}).get("sample_rates", {})
        print(f"[s7] {vdir.name}: 导出 {models} ...")
        results = {}
        for model in models:
            out_dir = datasets_dir / model
            if out_dir.exists() and not args.force:
                continue
            target_sr = sample_rates.get(model)
            if model == "qwen":
                n = export_qwen(clips_dir, manifest, out_dir, target_sr or 24000)
                sr_label = f"{target_sr or 24000}Hz"
            elif model == "fish":
                n = export_fish(clips_dir, manifest, out_dir,
                                speaker=config.get("export", {}).get("fish_speaker", "SPK1"),
                                target_sr=target_sr or 44100)
                sr_label = f"{target_sr or 44100}Hz"
            else:
                print(f"[s7] 未知模型格式: {model}")
                continue
            results[model] = n
            print(f"[s7]   {model}: {n} 个样本 ({sr_label}) -> datasets/{model}/")

        marker.write_text(f"models={','.join(models)} " + " ".join(f"{k}={v}" for k, v in results.items()))


if __name__ == "__main__":
    main()
