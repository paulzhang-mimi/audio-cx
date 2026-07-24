"""阶段5: 输出。

两种模式(config: output.mode):
  - tts:    切成单句小文件 + 生成 JSONL 训练清单(TTS 训练用)
            切片源默认 vocals.wav(去伴奏人声),可配 audio.wav
            按 min/max_duration 过滤片段长度
  - concat: 按 target_segments 拼接成单个大文件(试听/验证用)

输入:
  tts:    work/<video>/vocals.wav(或 audio.wav) + target_segments.json
  concat: work/<video>/audio.wav + target_segments.json
输出:
  tts:    output/<video>/clips/<video>_NNNN.wav + output/<video>/manifest.jsonl
  concat: output/<video>_target.wav
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

from utils import ensure_dir, get_project_root, load_config, read_json, trim_silence


class StageError(Exception):
    pass


def load_review_segments(review_csv: Path, config: dict) -> list[dict]:
    """读取人工审核过的 review.csv。
    只返回 keep=true 的段;text 以人工修正为准。
    """
    segments = []
    with open(review_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            keep = row["keep"].strip().lower()
            if keep not in ("true", "1", "yes"):
                continue
            text = row["text"].strip()
            segments.append({
                "start": float(row["start"]),
                "end": float(row["end"]),
                "text": text,
            })
    return segments


def load_audacity_labels(labels_file: Path) -> list[dict]:
    """读取 Audacity 导出的标签文件(每行 start\tend\ttext)。
    Audacity 编辑后的标签:删除的段直接没了,保留的段边界/文本已修正。
    所有标签都视为 keep(Audacity 里删掉的就是直接删行)。
    """
    segments = []
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                start, end, text = parts[0], parts[1], "\t".join(parts[2:])
                try:
                    segments.append({
                        "start": float(start),
                        "end": float(end),
                        "text": text.strip(),
                    })
                except ValueError:
                    continue
    return segments


def get_reviewed_segments(vdir: Path, ts_data: dict, config: dict) -> tuple[list[dict], str]:
    """决定 s5 用哪些段 + 来源。
    按 config review.format 选对应审核文件;都没有则用 target_segments.json。
    返回 (segments, source_label)。
    """
    fmt = config.get("review", {}).get("format", "wav_csv")
    if fmt == "audacity":
        labels = vdir / "review_audacity.txt"
        if labels.exists():
            return load_audacity_labels(labels), "review_audacity.txt"
    else:
        review_csv = vdir / "review.csv"
        if review_csv.exists():
            return load_review_segments(review_csv, config), "review.csv"
    # 回退:尝试任一存在的审核文件
    review_csv = vdir / "review.csv"
    labels = vdir / "review_audacity.txt"
    if review_csv.exists():
        return load_review_segments(review_csv, config), "review.csv"
    if labels.exists():
        return load_audacity_labels(labels), "review_audacity.txt"
    return ts_data["segments"], "target_segments.json"


def _run_ffmpeg(cmd: list[str], err_ctx: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise StageError(f"{err_ctx}: {r.stderr[-300:]}")


def cut_tts(vdir: Path, ts_data: dict, config: dict, root: Path) -> dict:
    """TTS 模式: 逐段切小文件 + 生成 JSONL。返回统计。"""
    # 选切片源
    source = config["output"].get("source", "vocals")
    if source == "vocals":
        audio_src = vdir / "vocals.wav"
        if not audio_src.exists():  # 回退 audio.wav
            audio_src = vdir / "audio.wav"
    else:
        audio_src = vdir / "audio.wav"
    if not audio_src.exists():
        raise StageError(f"切片源不存在: {audio_src}")

    name = vdir.name
    out_dir = ensure_dir(root / config["paths"]["output_dir"] / name)
    clips_dir = ensure_dir(out_dir / "clips")

    # 若存在人工审核文件(review.csv 或 audacity 标签),优先用;否则用 target_segments
    segments, review_source = get_reviewed_segments(vdir, ts_data, config)
    min_dur = config["output"]["min_duration"]
    max_dur = config["output"]["max_duration"]
    nonverbal_tag = config["output"].get("nonverbal_tag", "[non-verbal]")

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

        # 无文本片段(whisper 漏转的情绪声等)打占位标签,保留供人工标注
        is_nonverbal = not text
        if is_nonverbal:
            text = nonverbal_tag
            n_nonverbal += 1
        else:
            n_speech += 1

        idx = f"{kept:04d}"
        clip_name = f"{name}_{idx}.wav"
        clip_path = clips_dir / clip_name
        do_trim = config["output"].get("trim_silence", True)
        # 先用 ffmpeg 切出原始片段
        _run_ffmpeg(
            ["ffmpeg", "-y", "-i", str(audio_src),
             "-ss", str(seg["start"]), "-to", str(seg["end"]),
             "-c:a", "pcm_s16le", str(clip_path)],
            f"切片失败 {clip_name}",
        )
        if do_trim:
            # 裁掉首尾静音(whisper 时间戳常含大段静音)
            # 用 utils.trim_silence,与 s4b 审核拼接共用同一逻辑
            actual_dur = trim_silence(clip_path)
        else:
            actual_dur = dur
        manifest.append({
            "audio": f"clips/{clip_name}",
            "text": text,
            "duration": round(actual_dur, 2),
            "type": "nonverbal" if is_nonverbal else "speech",
        })
        kept += 1

    # 写 JSONL 清单
    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "mode": "tts", "video": name, "source": audio_src.name,
        "review_source": review_source,
        "total": total, "kept": kept,
        "n_speech": n_speech, "n_nonverbal": n_nonverbal,
        "skipped_short": skipped_short, "skipped_long": skipped_long,
        "manifest": str(manifest_path.relative_to(root)),
    }


def cut_concat(audio_wav: Path, target_segments: list[dict],
               out_wav: Path) -> None:
    """concat 模式: 切片 + 拼接成大文件。"""
    if not target_segments:
        print(f"[s5] 无目标片段,跳过 {out_wav.name}")
        return
    ensure_dir(out_wav.parent)
    tmp_dir = Path(tempfile.mkdtemp(prefix="concat_"))
    seg_files = []
    try:
        for idx, seg in enumerate(target_segments):
            seg_wav = tmp_dir / f"seg_{idx:04d}.wav"
            _run_ffmpeg(
                ["ffmpeg", "-y", "-i", str(audio_wav),
                 "-ss", str(seg["start"]), "-to", str(seg["end"]),
                 "-c:a", "pcm_s16le", str(seg_wav)],
                f"切片失败 seg_{idx}",
            )
            seg_files.append(seg_wav)
        list_file = tmp_dir / "filelist.txt"
        with open(list_file, "w", encoding="utf-8") as f:
            for sf in seg_files:
                f.write(f"file '{sf.as_posix()}'\n")
        _run_ffmpeg(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(list_file), "-c:a", "pcm_s16le", str(out_wav)],
            "拼接失败",
        )
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        tmp_dir.rmdir()


def main():
    parser = argparse.ArgumentParser(description="阶段5: 输出")
    parser.add_argument("--video", help="只处理指定视频名")
    parser.add_argument("--force", action="store_true", help="强制重新生成(忽略已有产物)")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    mode = config["output"].get("mode", "tts")
    work_root = root / config["paths"]["work_dir"]
    targets = sorted(work_root.iterdir()) if work_root.exists() else []
    if args.video:
        targets = [t for t in targets if t.name == args.video]

    for vdir in targets:
        ts_json = vdir / "target_segments.json"
        if not ts_json.exists():
            print(f"[s5] 跳过 {vdir.name}: 无 target_segments.json")
            continue
        ts_data = read_json(ts_json)
        if not ts_data.get("target_speaker"):
            print(f"[s5] 跳过 {vdir.name}: 无目标角色")
            continue

        if mode == "tts":
            # 标记文件: manifest.jsonl 存在则跳过
            manifest = root / config["paths"]["output_dir"] / vdir.name / "manifest.jsonl"
            if manifest.exists() and not args.force:
                print(f"[s5] 跳过 {vdir.name}: manifest.jsonl 已存在")
                continue
            print(f"[s5] {vdir.name}: TTS 切片中 ...")
            stat = cut_tts(vdir, ts_data, config, root)
            print(f"[s5] {vdir.name}: 保留 {stat['kept']}/{stat['total']} 段 "
                  f"(语音{stat['n_speech']} 情绪声{stat['n_nonverbal']} "
                  f"| 过滤 短{stat['skipped_short']} 长{stat['skipped_long']}) "
                  f"-> {stat['manifest']}")
        else:  # concat
            audio_wav = vdir / "audio.wav"
            if not audio_wav.exists():
                print(f"[s5] 跳过 {vdir.name}: 无 audio.wav")
                continue
            out_wav = root / config["paths"]["output_dir"] / f"{vdir.name}_target.wav"
            if out_wav.exists():
                print(f"[s5] 跳过 {vdir.name}: {out_wav.name} 已存在")
                continue
            segments = ts_data["segments"]
            total = sum(s["end"] - s["start"] for s in segments)
            print(f"[s5] {vdir.name}: {len(segments)} 段, 总 {total:.1f}s -> 拼接")
            cut_concat(audio_wav, segments, out_wav)
            print(f"[s5] {vdir.name} -> {out_wav}")


if __name__ == "__main__":
    main()
