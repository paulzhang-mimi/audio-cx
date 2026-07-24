"""阶段4: Resemblyzer 声纹比对锁定目标角色。

输入: work/<video>/diarization.json + reference_voice.wav
输出: work/<video>/target_segments.json
    {target_speaker, similarity, all_sims, segments: [{start, end, text}]}

逻辑:
  1. 从 reference 提取 embedding(缓存到 work/reference_embedding.npy)
  2. 对每个 SPEAKER_xx 取最长 N 段算代表 embedding
  3. 余弦相似度最高者 = 目标;低于阈值则该视频无目标
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

from utils import (
    cosine_similarity, ensure_dir, get_project_root, load_config,
    overlap_seconds, read_json, write_json,
)


class StageError(Exception):
    pass

_encoder: VoiceEncoder | None = None


def get_encoder() -> VoiceEncoder:
    global _encoder
    if _encoder is None:
        print("[s4] 加载 VoiceEncoder ...")
        _encoder = VoiceEncoder()
    return _encoder


def embed_wav_file(wav_path: Path, segment_seconds: float) -> np.ndarray:
    """对一个音频文件提取 embedding,长音频切窗取平均。"""
    encoder = get_encoder()
    wav = preprocess_wav(Path(wav_path))
    sr = 16000
    win = int(segment_seconds * sr)
    if len(wav) <= win:
        return encoder.embed_utterance(wav)
    embeds = [encoder.embed_utterance(wav[i:i + win])
              for i in range(0, len(wav) - win + 1, win)]
    return np.mean(embeds, axis=0)


def get_reference_embedding(config: dict, root: Path) -> np.ndarray:
    cache = root / config["paths"]["work_dir"] / "reference_embedding.npy"
    if cache.exists():
        return np.load(cache)
    ref_path = root / config["paths"]["reference_voice"]
    if not ref_path.exists():
        raise StageError(f"参考音频不存在: {ref_path}")
    ensure_dir(cache.parent)
    print(f"[s4] 提取参考声纹 {ref_path.name} ...")
    emb = embed_wav_file(ref_path, config["matching"]["ref_segment_seconds"])
    np.save(cache, emb)
    print(f"[s4] 参考声纹已缓存 -> {cache.name}")
    return emb


def speaker_representative_embedding(
    diarization: list[dict], speaker: str,
    audio_wav: Path, config: dict,
) -> np.ndarray:
    """对某说话人取最长 N 段切片分别 embedding 后平均。"""
    encoder = get_encoder()
    top_n = config["matching"]["top_n_speaker_segments"]
    seg_sec = config["matching"]["ref_segment_seconds"]

    segs = [s for s in diarization if s["speaker"] == speaker]
    segs.sort(key=lambda s: s["end"] - s["start"], reverse=True)
    segs = segs[:top_n]

    tmp_dir = Path(tempfile.mkdtemp(prefix="spk_"))
    embeds = []
    try:
        for idx, s in enumerate(segs):
            tmp_wav = tmp_dir / f"seg_{idx}.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(audio_wav),
                 "-ss", str(s["start"]), "-to", str(s["end"]),
                 "-c:a", "pcm_s16le", str(tmp_wav)],
                capture_output=True,
            )
            if not tmp_wav.exists() or tmp_wav.stat().st_size == 0:
                continue
            wav = preprocess_wav(Path(tmp_wav))
            if len(wav) < int(seg_sec * 16000 * 0.5):
                continue
            embeds.append(encoder.embed_utterance(wav))
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        tmp_dir.rmdir()

    if not embeds:
        return embed_wav_file(audio_wav, seg_sec)
    return np.mean(embeds, axis=0)


def match_target(diarization, audio_wav, config, root) -> dict:
    ref_emb = get_reference_embedding(config, root)
    speakers = sorted({s["speaker"] for s in diarization})
    if not speakers:
        return {"target_speaker": None, "similarity": 0.0,
                "segments": [], "reason": "无说话人"}

    print(f"[s4] 对 {len(speakers)} 个说话人计算相似度 ...")
    sims = {}
    for spk in speakers:
        emb = speaker_representative_embedding(diarization, spk, audio_wav, config)
        sim = cosine_similarity(ref_emb, emb)
        sims[spk] = sim
        print(f"[s4]   {spk}: similarity={sim:.4f}")

    best_spk = max(sims, key=sims.get)
    best_sim = sims[best_spk]
    threshold = config["matching"]["min_similarity"]

    if best_sim < threshold:
        print(f"[s4] 最高 {best_sim:.4f} < 阈值 {threshold},判定无目标")
        return {"target_speaker": None, "similarity": best_sim,
                "segments": [], "reason": f"最高 {best_sim:.4f} < {threshold}",
                "all_sims": {k: round(v, 4) for k, v in sims.items()}}

    print(f"[s4] 锁定目标: {best_spk} (sim={best_sim:.4f})")

    # 保护: 目标说话人总时长占比过低,可能是 pyannote 误分 + 声纹锁定到错误的小段
    total_dur = sum(d["end"] - d["start"] for d in diarization)
    target_dur = sum(d["end"] - d["start"] for d in diarization if d["speaker"] == best_spk)
    dur_ratio = target_dur / total_dur if total_dur > 0 else 0
    min_ratio = config.get("matching", {}).get("min_target_duration_ratio", 0.05)
    if dur_ratio < min_ratio:
        print(f"[s4] 警告: 目标 {best_spk} 时长仅 {target_dur:.1f}s (占比 {dur_ratio:.1%}),")
        print(f"       可能是 pyannote 误分导致锁定到错误的小段。建议检查 diarization 或调阈值。")

    return {
        "target_speaker": best_spk,
        "similarity": round(best_sim, 4),
        "all_sims": {k: round(v, 4) for k, v in sims.items()},
        "target_duration": round(target_dur, 1),
        "target_duration_ratio": round(dur_ratio, 3),
        "segments": [],  # 由 select_target_sentences 填充(基于 whisper 句子)
    }


def attach_transcript(target_segs, transcript) -> list[dict]:
    """[已废弃/保留兼容] 把 transcript 文本按重叠最大原则挂到 target_segments。"""
    result = []
    for ts in target_segs:
        best_text = ""
        best_ov = 0.0
        for t in transcript:
            ov = overlap_seconds(ts["start"], ts["end"], t["start"], t["end"])
            if ov > best_ov:
                best_ov = ov
                best_text = t["text"]
        result.append({"start": ts["start"], "end": ts["end"], "text": best_text})
    return result


def select_target_sentences(transcript: list[dict], diarization: list[dict],
                            target_speaker: str, min_overlap_ratio: float = 0.5,
                            min_sentence_duration: float = 0.3) -> list[dict]:
    """以 whisper 句子为单位,筛选目标角色说的句子。

    对每个 whisper 句子,判断它的时间段落在哪个说话人身上(按重叠最长)。
    若与目标说话人的重叠占比 >= min_overlap_ratio,则该句是目标说的。
    这样每段 = 一句完整的 whisper 句子,文本与音频天然对应,无对齐错误。

    过滤极短句(< min_sentence_duration):whisper 在句末静音处会产生
    0.04s 左右的重复幻觉段,这些段无实际音频内容,必须剔除(否则合并时重复文本)。

    返回 [{start, end, text}],其中 start/end/text 都直接来自 whisper。
    """
    target_segs = [d for d in diarization if d["speaker"] == target_speaker]
    result = []
    for sent in transcript:
        sent_dur = sent["end"] - sent["start"]
        # 过滤极短句(whisper 幻觉重复段,通常 0.04s,无实际内容)
        if sent_dur < min_sentence_duration:
            continue
        # 计算该句与目标说话人的重叠总时长
        target_overlap = sum(
            overlap_seconds(sent["start"], sent["end"], d["start"], d["end"])
            for d in target_segs
        )
        # 该句与所有说话人的重叠总时长(用于判断占比)
        all_overlap = sum(
            overlap_seconds(sent["start"], sent["end"], d["start"], d["end"])
            for d in diarization
        )
        if all_overlap <= 0:
            continue
        # 目标重叠占比 >= 阈值 → 这是目标角色说的句子
        if target_overlap / all_overlap >= min_overlap_ratio:
            result.append({
                "start": sent["start"],
                "end": sent["end"],
                "text": sent["text"],
                "overlap_ratio": round(target_overlap / all_overlap, 2),
            })
    return result


def merge_adjacent_segments(segments: list[dict], max_gap: float = 0.5,
                            max_merged_duration: float = 15.0,
                            diarization: list[dict] | None = None) -> list[dict]:
    """合并相邻同人短句(whisper 把连续独白切成多句的问题)。

    合并条件:
      - 相邻两句时间间隔 <= max_gap(默认0.5s,gap=0 必合并)
      - 合并后总时长 <= max_merged_duration(防止单样本过长)
      - 若提供 diarization:相邻两句的"主导说话人"必须相同(防跨说话人合并)
    合并后: start=第一句start, end=最后一句end, text=各句拼接(空格分隔)

    注: 输入 segments 已按时间排序(来自 select_target_sentences)。
    """
    if not segments:
        return []

    def dominant_speaker(start, end):
        """返回该时间段内重叠最多的说话人(用于判断两句是否同人)。"""
        if not diarization:
            return None
        from collections import defaultdict
        spk_dur = defaultdict(float)
        for d in diarization:
            ov = overlap_seconds(start, end, d["start"], d["end"])
            if ov > 0:
                spk_dur[d["speaker"]] += ov
        if not spk_dur:
            return None
        return max(spk_dur, key=spk_dur.get)

    merged = [dict(segments[0])]
    prev_spk = dominant_speaker(segments[0]["start"], segments[0]["end"])
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg["start"] - prev["end"]
        merged_dur = seg["end"] - prev["start"]
        # 检查说话人一致性(若 diarization 可用)
        cur_spk = dominant_speaker(seg["start"], seg["end"])
        same_speaker = (diarization is None) or (prev_spk == cur_spk)
        if gap <= max_gap and merged_dur <= max_merged_duration and same_speaker:
            # 合并到上一句
            prev["end"] = seg["end"]
            prev["text"] = prev["text"] + " " + seg["text"]
        else:
            merged.append(dict(seg))
            prev_spk = cur_spk
    return merged


def main():
    parser = argparse.ArgumentParser(description="阶段4: 声纹比对锁定目标")
    parser.add_argument("--video", help="只处理指定视频名")
    parser.add_argument("--force", action="store_true", help="强制重做(忽略已有产物)")
    parser.add_argument("--show-sims", action="store_true",
                        help="只打印相似度分布,用于校准阈值")
    args = parser.parse_args()

    config = load_config()
    root = get_project_root(config)
    work_root = root / config["paths"]["work_dir"]
    targets = sorted(work_root.iterdir()) if work_root.exists() else []
    if args.video:
        targets = [t for t in targets if t.name == args.video]

    for vdir in targets:
        dia_json = vdir / "diarization.json"
        audio_wav = vdir / "audio.wav"
        if not dia_json.exists() or not audio_wav.exists():
            print(f"[s4] 跳过 {vdir.name}: 缺 diarization.json 或 audio.wav")
            continue
        out_json = vdir / "target_segments.json"
        if out_json.exists() and not args.show_sims and not args.force:
            print(f"[s4] 跳过 {vdir.name}: target_segments.json 已存在(用 --force 重做)")
            continue

        diarization = read_json(dia_json)
        result = match_target(diarization, audio_wav, config, root)

        if args.show_sims:
            print(f"[s4] {vdir.name} 相似度: {result.get('all_sims', {})}")
            continue

        transcript_json = vdir / "transcript.json"
        if transcript_json.exists() and result["target_speaker"]:
            transcript = read_json(transcript_json)
            diarization = read_json(dia_json)
            # 以 whisper 句子为单位筛选目标角色句子(文本与音频天然对应)
            sentences = select_target_sentences(
                transcript, diarization, result["target_speaker"]
            )
            # 合并相邻同人短句(whisper 把连续独白切碎的问题)
            merge_cfg = config.get("matching", {})
            if merge_cfg.get("merge_adjacent", True):
                max_gap = merge_cfg.get("merge_max_gap", 0.5)
                max_dur = merge_cfg.get("merge_max_duration", 15.0)
                before = len(sentences)
                sentences = merge_adjacent_segments(sentences, max_gap, max_dur, diarization)
                result["merge_info"] = {
                    "before": before, "after": len(sentences),
                    "max_gap": max_gap, "max_duration": max_dur,
                }
            result["segments"] = sentences

        write_json(out_json, result)
        print(f"[s4] {vdir.name}: target={result['target_speaker']}, "
              f"{len(result['segments'])} 段 -> target_segments.json")


if __name__ == "__main__":
    main()
