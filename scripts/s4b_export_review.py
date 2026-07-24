"""阶段4b: 导出人工审核文件。

输入: work/<video>/target_segments.json + audio.wav
输出:
  - work/<video>/review.wav   目标片段按顺序拼接(段间0.5s静音),便于试听
  - work/<video>/review.csv   清单(idx,start,end,duration,text,keep)

人工流程:
  1. 听 review.wav,对照 review.csv 第几段
  2. 误判的片段: keep 改 false(不是目标角色)
  3. 转写错的文本: 直接改 text 字段
  4. 保存 review.csv
  5. 继续跑 s5(会读 review.csv,只切 keep=true 的段)
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

from utils import ensure_dir, get_project_root, load_config, read_json, trim_silence, work_dir_for


class StageError(Exception):
    pass

# 段间静音秒数(便于试听时分清边界)
GAP_SECONDS = 0.5


def export_review(vdir: Path, config: dict, root: Path) -> dict:
    ts_path = vdir / "target_segments.json"
    if not ts_path.exists():
        raise StageError(f"无 target_segments.json: {ts_path}")
    ts = read_json(ts_path)
    if not ts.get("target_speaker"):
        raise StageError(f"无目标角色,跳过审核导出")

    segments = ts["segments"]
    # 审核试听用去伴奏后的 vocals.wav(与最终训练数据一致,无 BGM 干扰)
    # 无 vocals.wav 时回退 audio.wav
    audio_src = vdir / "vocals.wav"
    if not audio_src.exists():
        audio_src = vdir / "audio.wav"
        print(f"[s4b] 注意: 无 vocals.wav,用 audio.wav(含 BGM)")
    if not audio_src.exists():
        raise StageError(f"无 audio.wav/vocals.wav: {vdir}")

    name = vdir.name
    review_wav = vdir / "review.wav"
    review_csv = vdir / "review.csv"

    # === 1. 生成 review.csv 清单 ===
    with open(review_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "start", "end", "duration", "text", "keep"])
        for idx, seg in enumerate(segments):
            dur = round(seg["end"] - seg["start"], 2)
            text = seg.get("text", "")
            # 无文本片段标记(与 s5 的 nonverbal 占位一致)
            if not text.strip():
                text = config["output"].get("nonverbal_tag", "[non-verbal]")
            writer.writerow([idx, seg["start"], seg["end"], dur, text, "true"])

    # === 2. 生成 review.wav 拼接试听(段间0.5s静音)===
    sr = config["audio"]["sample_rate"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="review_"))
    seg_files = []
    try:
        # 切每段(全部统一规格: 16kHz 单声道 pcm_s16le)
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
            # 裁掉首尾静音(与 s5 同逻辑,让审核听到的与训练数据一致)
            trim_silence(seg_wav)
            seg_files.append(seg_wav)

        if not seg_files:
            raise StageError("无有效片段可拼接")

        # 用 adelay+concat filter 方式: 先在每段尾部加 GAP_SECONDS 静音,再 concat
        # 构造 filter_complex: [0:a]apad=pad_dur=0.5[a0]; [1:a]apad=pad_dur=0.5[a1]; ... ; a0+a1+... via concat
        # 简化: 用 concat demuxer + 统一规格(已统一),插入静音文件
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
        r = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(list_file), "-c:a", "pcm_s16le", str(review_wav)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode != 0:
            raise StageError(f"拼接 review.wav 失败: {r.stderr[-300:]}")
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        tmp_dir.rmdir()

    total_dur = sum(s["end"] - s["start"] for s in segments)
    return {
        "video": name, "segments": len(segments),
        "speech_seconds": round(total_dur, 1),
        "review_wav": str(review_wav.relative_to(root)),
        "review_csv": str(review_csv.relative_to(root)),
    }


def export_review_audacity(vdir: Path, config: dict, root: Path) -> dict:
    """Audacity 模式: 复制完整 vocals.wav + 导出标签文件(原时间轴)。

    产出:
      - review_full.wav: 完整去伴奏人声(原时间轴,供 Audacity 打开)
      - review_audacity.txt: Audacity 标签(每行 start\tend\ttext)
    工作流: Audacity 打开 review_full.wav → 导入标签 → 编辑 → 导出标签覆盖
    """
    import shutil
    ts_path = vdir / "target_segments.json"
    if not ts_path.exists():
        raise StageError(f"无 target_segments.json: {ts_path}")
    ts = read_json(ts_path)
    if not ts.get("target_speaker"):
        raise StageError(f"无目标角色,跳过审核导出")

    segments = ts["segments"]
    # 完整音频源(去伴奏人声,原时间轴)
    full_src = vdir / "vocals.wav"
    if not full_src.exists():
        full_src = vdir / "audio.wav"
        print(f"[s4b] 注意: 无 vocals.wav,用 audio.wav(含 BGM)")
    if not full_src.exists():
        raise StageError(f"无 audio.wav/vocals.wav: {vdir}")

    name = vdir.name
    review_full = vdir / "review_full.wav"
    labels_file = vdir / "review_audacity.txt"

    # 复制完整音频(Audacity 打开它)
    if not review_full.exists():
        shutil.copy2(full_src, review_full)

    # 导出 Audacity 标签(原时间轴,带文本)
    nonverbal_tag = config["output"].get("nonverbal_tag", "[non-verbal]")
    with open(labels_file, "w", encoding="utf-8") as f:
        for seg in segments:
            text = seg.get("text", "").strip()
            if not text:
                text = nonverbal_tag
            # Audacity 标签格式: start \t end \t text (秒,小数)
            f.write(f"{seg['start']:.3f}\t{seg['end']:.3f}\t{text}\n")

    total_dur = sum(s["end"] - s["start"] for s in segments)
    return {
        "video": name, "segments": len(segments),
        "speech_seconds": round(total_dur, 1),
        "review_full": str(review_full.relative_to(root)),
        "labels": str(labels_file.relative_to(root)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="阶段4b: 导出人工审核文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
格式选择 (--format):
  wav_csv    拼接试听 wav + csv 清单(默认)。听 review.wav,编辑 review.csv 的 keep/text。
  audacity   完整音频 + Audacity 标签。打开 review_full.wav,导入标签编辑,导出覆盖。
""",
    )
    parser.add_argument("--video", help="只处理指定视频名")
    parser.add_argument("--format", choices=["wav_csv", "audacity"],
                        help="审核文件格式(默认读 config review.format)")
    parser.add_argument("--force", action="store_true", help="强制重新生成(忽略已有产物)")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    # 格式优先级: 命令行 > config > 默认 wav_csv
    fmt = args.format or config.get("review", {}).get("format", "wav_csv")
    work_root = root / config["paths"]["work_dir"]
    targets = sorted(work_root.iterdir()) if work_root.exists() else []
    if args.video:
        targets = [t for t in targets if t.name == args.video]

    for vdir in targets:
        # 各格式的标记文件
        if fmt == "audacity":
            marker = vdir / "review_audacity.txt"
        else:
            marker = vdir / "review.csv"
        if marker.exists() and not args.force:
            print(f"[s4b] 跳过 {vdir.name}: {marker.name} 已存在(用 --force 重做)")
            continue
        try:
            if fmt == "audacity":
                stat = export_review_audacity(vdir, config, root)
                print(f"[s4b] {stat['video']}: {stat['segments']}段, {stat['speech_seconds']}s [audacity]")
                print(f"      音频: {stat['review_full']}")
                print(f"      标签: {stat['labels']}")
                print(f"      → Audacity 打开 review_full.wav,导入标签,编辑后导出覆盖,")
                print(f"        完成后创建 review.done 继续跑 s5。")
            else:
                stat = export_review(vdir, config, root)
                print(f"[s4b] {stat['video']}: {stat['segments']}段, {stat['speech_seconds']}s [wav_csv]")
                print(f"      试听: {stat['review_wav']}")
                print(f"      清单: {stat['review_csv']}")
                print(f"      → 听 review.wav,在 review.csv 标记 keep=false 或改正 text,")
                print(f"        完成后继续跑 s5。")
        except StageError as e:
            print(f"[s4b] {vdir.name}: {e}")


if __name__ == "__main__":
    main()
