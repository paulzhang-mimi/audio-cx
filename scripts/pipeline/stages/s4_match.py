"""阶段 s4: Resemblyzer 声纹比对锁定目标角色。

输入: work/<video>/diarization.json + reference_voice.wav
输出: work/<video>/target_segments.json
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

_encoder: VoiceEncoder | None = None


def get_encoder() -> VoiceEncoder:
    global _encoder
    if _encoder is None:
        print("[s4] 加载 VoiceEncoder ...")
        _encoder = VoiceEncoder()
    return _encoder


class S4Match(Stage):
    name = "s4"
    description = "声纹比对锁定目标"
    produces = ["target_segments.json"]
    requires = ["diarization.json", "audio.wav"]

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import (
            cosine_similarity, ensure_dir, overlap_seconds,
            read_json, write_json,
        )

        diarization = read_json(ctx.vdir / "diarization.json")
        audio_wav = ctx.vdir / "audio.wav"
        cfg_match = ctx.config["matching"]

        # 1. 参考声纹
        ref_emb = self._get_ref_embedding(ctx)

        # 2. 每个说话人计算相似度
        speakers = sorted({s["speaker"] for s in diarization})
        if not speakers:
            result = {"target_speaker": None, "similarity": 0.0, "segments": [], "reason": "无说话人"}
            write_json(ctx.vdir / "target_segments.json", result)
            return StageResult(ok=True, message="无说话人")

        print(f"[s4] 对 {len(speakers)} 个说话人计算相似度 ...")
        sims = {}
        for spk in speakers:
            emb = self._speaker_embedding(diarization, spk, audio_wav, ctx)
            sim = cosine_similarity(ref_emb, emb)
            sims[spk] = sim
            print(f"[s4]   {spk}: similarity={sim:.4f}")

        best_spk = max(sims, key=sims.get)
        best_sim = sims[best_spk]
        threshold = cfg_match["min_similarity"]

        if best_sim < threshold:
            result = {
                "target_speaker": None, "similarity": best_sim, "segments": [],
                "reason": f"最高 {best_sim:.4f} < {threshold}",
                "all_sims": {k: round(v, 4) for k, v in sims.items()},
            }
        else:
            print(f"[s4] 锁定目标: {best_spk} (sim={best_sim:.4f})")

            # 保护: 时长占比过低警告
            total_dur = sum(d["end"] - d["start"] for d in diarization)
            target_dur = sum(d["end"] - d["start"] for d in diarization if d["speaker"] == best_spk)
            dur_ratio = target_dur / total_dur if total_dur > 0 else 0
            min_ratio = cfg_match.get("min_target_duration_ratio", 0.05)
            if dur_ratio < min_ratio:
                print(f"[s4] 警告: 目标 {best_spk} 时长仅 {target_dur:.1f}s (占比 {dur_ratio:.1%})")

            result = {
                "target_speaker": best_spk,
                "similarity": round(best_sim, 4),
                "all_sims": {k: round(v, 4) for k, v in sims.items()},
                "target_duration": round(target_dur, 1),
                "target_duration_ratio": round(dur_ratio, 3),
                "segments": [],
            }

            # 3. whisper 句子筛选 + 合并
            transcript_json = ctx.vdir / "transcript.json"
            if transcript_json.exists():
                transcript = read_json(transcript_json)
                sentences = select_target_sentences(
                    transcript, diarization, best_spk)
                merge_cfg = ctx.config.get("matching", {})
                if merge_cfg.get("merge_adjacent", True):
                    before = len(sentences)
                    sentences = merge_adjacent_segments(
                        sentences,
                        merge_cfg.get("merge_max_gap", 0.5),
                        merge_cfg.get("merge_max_duration", 15.0),
                        diarization,
                    )
                    result["merge_info"] = {"before": before, "after": len(sentences)}
                result["segments"] = sentences

        out_json = ctx.vdir / "target_segments.json"
        write_json(out_json, result)
        return StageResult(
            ok=True, artifacts=[out_json],
            message=f"target={result['target_speaker']}, {len(result['segments'])} 段",
        )

    def _get_ref_embedding(self, ctx: PipelineContext) -> np.ndarray:
        cache = ctx.root / ctx.config["paths"]["work_dir"] / "reference_embedding.npy"
        if cache.exists():
            return np.load(cache)
        ref_path = ctx.root / ctx.config["paths"]["reference_voice"]
        if not ref_path.exists():
            raise FileNotFoundError(f"参考音频不存在: {ref_path}")
        from utils import ensure_dir
        ensure_dir(cache.parent)
        print(f"[s4] 提取参考声纹 {ref_path.name} ...")
        emb = embed_wav_file(ref_path, ctx.config["matching"]["ref_segment_seconds"])
        np.save(cache, emb)
        print(f"[s4] 参考声纹已缓存 -> {cache.name}")
        return emb

    def _speaker_embedding(self, diarization, speaker, audio_wav, ctx):
        encoder = get_encoder()
        cfg = ctx.config["matching"]
        top_n = cfg["top_n_speaker_segments"]
        seg_sec = cfg["ref_segment_seconds"]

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


# ---- 从 s4_match_target.py 复制的核心逻辑 ----

def embed_wav_file(wav_path: Path, segment_seconds: float) -> np.ndarray:
    encoder = get_encoder()
    wav = preprocess_wav(Path(wav_path))
    sr = 16000
    win = int(segment_seconds * sr)
    if len(wav) <= win:
        return encoder.embed_utterance(wav)
    embeds = [encoder.embed_utterance(wav[i:i + win])
              for i in range(0, len(wav) - win + 1, win)]
    return np.mean(embeds, axis=0)


def select_target_sentences(transcript, diarization, target_speaker,
                            min_overlap_ratio=0.5, min_sentence_duration=0.3):
    from utils import overlap_seconds
    target_segs = [d for d in diarization if d["speaker"] == target_speaker]
    result = []
    for sent in transcript:
        sent_dur = sent["end"] - sent["start"]
        if sent_dur < min_sentence_duration:
            continue
        target_overlap = sum(
            overlap_seconds(sent["start"], sent["end"], d["start"], d["end"])
            for d in target_segs)
        all_overlap = sum(
            overlap_seconds(sent["start"], sent["end"], d["start"], d["end"])
            for d in diarization)
        if all_overlap <= 0:
            continue
        if target_overlap / all_overlap >= min_overlap_ratio:
            result.append({
                "start": sent["start"], "end": sent["end"],
                "text": sent["text"],
                "overlap_ratio": round(target_overlap / all_overlap, 2),
            })
    return result


def merge_adjacent_segments(segments, max_gap=0.5, max_merged_duration=15.0,
                            diarization=None):
    if not segments:
        return []

    from collections import defaultdict
    from utils import overlap_seconds

    def dominant_speaker(start, end):
        if not diarization:
            return None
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
        cur_spk = dominant_speaker(seg["start"], seg["end"])
        same_speaker = (diarization is None) or (prev_spk == cur_spk)
        if gap <= max_gap and merged_dur <= max_merged_duration and same_speaker:
            prev["end"] = seg["end"]
            prev["text"] = prev["text"] + " " + seg["text"]
        else:
            merged.append(dict(seg))
            prev_spk = cur_spk
    return merged
