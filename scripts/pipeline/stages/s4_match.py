"""阶段 s4: Resemblyzer 声纹比对锁定目标角色。

输入: work/<video>/diarization.json + reference_voice.wav
输出: work/<video>/target_segments.json
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s4")

_encoder: VoiceEncoder | None = None


def get_encoder() -> VoiceEncoder:
    global _encoder
    if _encoder is None:
        logger.info("加载 VoiceEncoder ...")
        _encoder = VoiceEncoder()
    return _encoder


class S4Match(Stage):
    name = "s4"
    order: float = 4.0
    description = "声纹比对锁定目标"
    produces = ["target_segments.json"]
    requires = ["diarization.json", "audio.wav"]

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import (
            cosine_similarity, ensure_dir, overlap_seconds,
            read_json, write_json,
        )

        diarization = read_json(ctx.vdir / "diarization.json")
        # 转写用 vocals.wav(去伴奏去噪, 比 audio.wav 干净); 声纹比对仍可用 audio.wav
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

        logger.info(f"对 {len(speakers)} 个说话人计算相似度 ...")
        sims = {}
        skipped_speakers = []
        for spk in speakers:
            emb = self._speaker_embedding(diarization, spk, audio_wav, ctx)
            if emb is None:
                # 该说话人没有足够长的有效片段可提取嵌入,跳过(不用混合音频凑)
                skipped_speakers.append(spk)
                logger.warning(f"{spk}: 跳过(无有效片段可提取嵌入)")
                continue
            sim = cosine_similarity(ref_emb, emb)
            sims[spk] = sim
            logger.info(f"{spk}: similarity={sim:.4f}")

        if not sims:
            # 所有说话人都没提取到嵌入(极端情况),明确报错而非悄悄退化
            result = {
                "target_speaker": None, "similarity": 0.0, "segments": [],
                "reason": f"全部 {len(speakers)} 个说话人无有效片段",
                "skipped_speakers": skipped_speakers,
            }
            write_json(ctx.vdir / "target_segments.json", result)
            return StageResult(
                ok=False,
                message=f"无说话人可比对(全部 {len(skipped_speakers)} 个被跳过)",
            )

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
            logger.info(f"锁定目标: {best_spk} (sim={best_sim:.4f})")

            # 保护: 时长占比过低警告
            total_dur = sum(d["end"] - d["start"] for d in diarization)
            target_dur = sum(d["end"] - d["start"] for d in diarization if d["speaker"] == best_spk)
            dur_ratio = target_dur / total_dur if total_dur > 0 else 0
            min_ratio = cfg_match.get("min_target_duration_ratio", 0.05)
            if dur_ratio < min_ratio:
                logger.warning(f"警告: 目标 {best_spk} 时长仅 {target_dur:.1f}s (占比 {dur_ratio:.1%})")

            result = {
                "target_speaker": best_spk,
                "similarity": round(best_sim, 4),
                "all_sims": {k: round(v, 4) for k, v in sims.items()},
                "target_duration": round(target_dur, 1),
                "target_duration_ratio": round(dur_ratio, 3),
                "segments": [],
            }

            # 3. 选段 + 合并(边界来自 diarization), 再逐段单独转写回填文本。
            # 不再用 s2 的 transcript(120s 块级, 文本和音频对不上 + 大量重复)。
            sentences = select_target_sentences(
                [], diarization, best_spk)  # 传空 transcript: 只取 diarization 边界, 文本留空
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
            # 4. 逐段单独转写(短段 SenseVoice, 准确 + 不重复)
            sentences = self._transcribe_segments(sentences, ctx)
            result["segments"] = sentences

        out_json = ctx.vdir / "target_segments.json"
        write_json(out_json, result)
        return StageResult(
            ok=True, artifacts=[out_json],
            message=f"target={result['target_speaker']}, {len(result['segments'])} 段",
        )

    def _get_ref_embedding(self, ctx: PipelineContext) -> np.ndarray:
        import json as _json
        cache = ctx.root / ctx.config["paths"]["work_dir"] / "reference_embedding.npy"
        meta_path = cache.with_suffix(".meta.json")
        ref_path = ctx.root / ctx.config["paths"]["reference_voice"]
        if not ref_path.exists():
            raise FileNotFoundError(f"参考音频不存在: {ref_path}")

        # 缓存失效判定: 比对参考音频的 mtime + size。
        # 若用户换了 reference_voice.wav, 旧缓存会污染相似度比对 → 误锁定角色。
        ref_stat = ref_path.stat()
        cur_meta = {"source": ref_path.name, "mtime": ref_stat.st_mtime,
                    "size": ref_stat.st_size}
        cache_valid = False
        if cache.exists() and meta_path.exists():
            try:
                saved = _json.loads(meta_path.read_text(encoding="utf-8"))
                cache_valid = (saved.get("source") == cur_meta["source"]
                               and saved.get("mtime") == cur_meta["mtime"]
                               and saved.get("size") == cur_meta["size"])
            except Exception:
                cache_valid = False
        # 兼容旧缓存(只有 .npy 无 .meta.json): 不信任, 重算
        if cache_valid:
            logger.info(f"参考声纹缓存有效 -> {cache.name}")
            return np.load(cache)

        from utils import ensure_dir
        ensure_dir(cache.parent)
        if cache.exists():
            logger.info(f"参考音频已变更, 重新提取声纹 {ref_path.name} ...")
        else:
            logger.info(f"提取参考声纹 {ref_path.name} ...")
        emb = embed_wav_file(ref_path, ctx.config["matching"]["ref_segment_seconds"])
        np.save(cache, emb)
        meta_path.write_text(_json.dumps(cur_meta, ensure_ascii=False), encoding="utf-8")
        logger.info(f"参考声纹已缓存 -> {cache.name}")
        return emb

    def _speaker_embedding(self, diarization, speaker, audio_wav, ctx):
        encoder = get_encoder()
        cfg = ctx.config["matching"]
        top_n = cfg["top_n_speaker_segments"]
        seg_sec = cfg["ref_segment_seconds"]

        segs = [s for s in diarization if s["speaker"] == speaker]
        segs.sort(key=lambda s: s["end"] - s["start"], reverse=True)
        segs = segs[:top_n]

        embeds = []
        # TemporaryDirectory 自动清理(含异常路径), 替代 mkdtemp + 手动 finally
        with tempfile.TemporaryDirectory(prefix="spk_") as _tmp:
            tmp_dir = Path(_tmp)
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

        if not embeds:
            # 不回退到整段音频: 混合人声嵌入会污染相似度比对,导致误锁定说话人。
            # 返回 None,让调用方跳过该说话人。
            return None
        return np.mean(embeds, axis=0)

    def _transcribe_segments(self, segments, ctx: PipelineContext):
        """对每个 segment 切短音频, 用 SenseVoice 单独转写, 回填 text。

        s2 的 transcript 是 120s 块级(漏识+无句子边界), 直接用会导致:
          1) 文本和音频对不上(块级时间戳);
          2) 同一块内多个 segment 拿到同一句 → 大量重复。
        这里按 segment 边界切短段单独转写, 文本准确且不重复(对比脚本已验证)。
        复用 s2 的 SenseVoice 模型单例(进程级, s2 已加载)。
        """
        import re
        import tempfile
        import subprocess
        from pipeline.stages.s2_sensevoice import get_model, parse_sensevoice_text

        # 转写用 vocals.wav(去伴奏去噪, 比 audio.wav 干净)
        vocals = ctx.vdir / "vocals.wav"
        audio_src = vocals if vocals.exists() else (ctx.vdir / "audio.wav")
        if not audio_src.exists():
            logger.warning("无音频源可转写, 文本留空")
            return segments

        model = get_model(ctx.config, ctx.root)
        hotword = ctx.config.get("asr", {}).get("hotword_zh", "") or None
        language = ctx.config.get("asr", {}).get("language", "zh")
        sr = 16000

        logger.info(f"对 {len(segments)} 段单独 SenseVoice 转写(短段, 准确) ...")
        with tempfile.TemporaryDirectory(prefix="s4_tr_") as _tmp:
            from pathlib import Path as _P
            tmp_dir = _P(_tmp)
            for i, seg in enumerate(segments):
                clip = tmp_dir / f"seg_{i:04d}.wav"
                r = subprocess.run(
                    ["ffmpeg", "-y", "-ss", str(seg["start"]), "-to", str(seg["end"]),
                     "-i", str(audio_src), "-ar", str(sr), "-ac", "1",
                     "-c:a", "pcm_s16le", str(clip)],
                    capture_output=True,
                )
                if r.returncode != 0 or not clip.exists():
                    seg["text"] = ""
                    continue
                res = model.generate(input=str(clip), language=language,
                                     use_itn=True, hotword=hotword)
                raw = res[0].get("text", "") if res else ""
                seg["text"] = re.sub(r"<\|[^|]+\|>", "", raw).strip()
                if (i + 1) % 30 == 0:
                    logger.info(f"  转写 {i+1}/{len(segments)}")
        logger.info(f"转写完成 {len(segments)} 段")
        return segments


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
                            min_overlap_ratio=0.5, min_segment_duration=0.3):
    """选目标说话人的片段。

    边界取自 diarization 中该说话人的 segment(pyannote 细粒度, 不混入它人),
    而非 transcript 句子边界——后者在 SenseVoice 下是 120s 粗块, 会把同块里
    其他说话人整段带入(曾导致 review.wav 含非目标人声)。

    text 仅作参考: 从 transcript 里取与该 segment 重叠最大的句子的文本
    (不会污染音频边界; 转写文本本身是块级的, 可能不全/跨段, 供人工审核修正)。
    """
    from utils import overlap_seconds

    target_segs = [d for d in diarization if d["speaker"] == target_speaker]
    target_segs.sort(key=lambda d: d["start"])
    result = []
    for d in target_segs:
        dur = d["end"] - d["start"]
        if dur < min_segment_duration:
            continue
        # 从 transcript 找重叠最大的句子取文本(仅参考)
        best_text = ""
        best_ov = 0.0
        for sent in transcript:
            ov = overlap_seconds(d["start"], d["end"], sent["start"], sent["end"])
            if ov > best_ov:
                best_ov = ov
                best_text = sent.get("text", "")
        result.append({
            "start": round(d["start"], 3),
            "end": round(d["end"], 3),
            "text": best_text,
            "overlap_ratio": 1.0,  # 边界即目标说话人, 占比恒 1.0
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
