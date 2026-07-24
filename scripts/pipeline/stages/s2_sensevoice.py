"""阶段 s2: FunASR SenseVoiceSmall 转写 (带情感+音频事件检测)。

替换原来的 faster-whisper-large-v3。
长音频自动分块(120s/块) + 按标点切句(句子级粒度)。

输出: work/<video>/transcript.json
每条: {start, end, text, emotion, audio_events, language}
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from pathlib import Path

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s2")

_model = None

_TOKEN_RE = re.compile(r'<\|([^|]+)\|>')
_SENTENCE_SPLIT_RE = re.compile(r'[。！？；\n!?;]+')


def parse_sensevoice_text(raw_text: str) -> dict:
    """解析 SenseVoice 富文本 -> {language, emotion, audio_events, text}"""
    result = {"language": None, "emotion": None, "audio_events": [], "text": ""}
    tokens = _TOKEN_RE.findall(raw_text)
    clean_text = _TOKEN_RE.sub("", raw_text).strip()
    for token in tokens:
        if token in ("zh", "en", "ja", "ko", "yue"):
            result["language"] = token
        elif token.startswith("EMO_"):
            result["emotion"] = token[4:].lower()
        elif token == "withitn":
            pass
        elif token.lower() in ("speech", "laughter", "breath", "cough", "cry",
                               "sneeze", "clap", "applause", "scream", "yawn",
                               "hiccup", "bgm", "noise", "silence", "other",
                               "singing", "music", "ringtone", "alarm"):
            result["audio_events"].append(token.lower())
    result["text"] = clean_text
    return result


def get_model(config: dict, root: Path):
    """加载 SenseVoiceSmall 模型(进程级单例)。"""
    global _model
    if _model is None:
        import os
        from funasr import AutoModel

        funasr_home = root / config.get("paths", {}).get("models_dir", "models") / "funasr"
        os.environ.setdefault("FUNASR_LOCAL_HOME", str(funasr_home))
        os.environ.setdefault("MODELSCOPE_CACHE", str(funasr_home))

        device = config.get("asr", {}).get("device", "cuda")

        # 优先用本地路径(强制离线): 避免 funasr 回去 ModelScope 重下 model.pt(国内常超时)。
        # config.asr.sensevoice_local 指向 models_dir 下的本地模型目录。
        model_arg = "iic/SenseVoiceSmall"
        asr_cfg = config.get("asr", {})
        local_rel = asr_cfg.get("sensevoice_local")
        if local_rel:
            models_dir = config.get("paths", {}).get("models_dir", "models")
            # 兼容两种写法: 绝对/相对 models_dir; 用户实际缓存在 hub/models/iic/SenseVoiceSmall
            candidates = [
                root / models_dir / local_rel,
                root / local_rel,
                root / models_dir / "funasr" / "hub" / "models" / "iic" / "SenseVoiceSmall",
            ]
            for cand in candidates:
                if (cand / "model.pt").exists():
                    model_arg = str(cand)
                    logger.info(f"使用本地模型: {model_arg}")
                    break
            else:
                logger.warning(f"sensevoice_local={local_rel} 未找到 model.pt, 回退 ModelScope id(可能需联网)")
        else:
            logger.warning("未配置 sensevoice_local, 用 ModelScope id(可能需联网)")

        logger.info(f"加载 SenseVoiceSmall ({device}) ...")
        _model = AutoModel(
            model=model_arg,
            disable_pbar=True,
            disable_update=True,
            device=device if device == "cuda" else "cpu",
        )
        logger.info("SenseVoiceSmall 加载完成")
    return _model


class S2SenseVoice(Stage):
    name = "s2"
    description = "SenseVoice 转写+情感检测"
    produces = ["transcript.json"]
    requires = ["audio.wav"]

    def _get_audio(self, ctx: PipelineContext) -> Path:
        vocals = ctx.vdir / "vocals.wav"
        if vocals.exists():
            return vocals
        return ctx.vdir / "audio.wav"

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import write_json
        import soundfile as sf

        model = get_model(ctx.config, ctx.root)
        audio_wav = self._get_audio(ctx)
        language = ctx.config["asr"].get("language", "zh")

        data, sr = sf.read(str(audio_wav))
        total_duration = len(data) / sr
        logger.info(f"转写 {ctx.video_name} ({audio_wav.name}, {total_duration:.0f}s) ...")

        chunk_secs = 120
        all_segments = []

        chunks = list(range(0, int(total_duration), chunk_secs))
        n_chunks = len(chunks)
        for i, chunk_start in enumerate(chunks):
            chunk_end = min(chunk_start + chunk_secs, total_duration)
            chunk_dur = chunk_end - chunk_start
            print(f"chunk {i+1}/{n_chunks} ({chunk_start:.0f}s-{chunk_end:.0f}s) ...", end=" ", flush=True)

            # tempfile.mktemp 已废弃(有竞态), 改 NamedTemporaryFile(delete=False) + finally 清理
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as _tf:
                chunk_wav = Path(_tf.name)
            r = subprocess.run(
                ["ffmpeg", "-y", "-ss", str(chunk_start), "-t", str(chunk_dur),
                 "-i", str(audio_wav),
                 "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(chunk_wav)],
                capture_output=True,
            )
            if r.returncode != 0 or not chunk_wav.exists():
                logger.warning("ffmpeg fail")
                continue

            try:
                result = model.generate(
                    input=str(chunk_wav),
                    language=language,
                    use_itn=True,
                )
            finally:
                chunk_wav.unlink()

            if not result or len(result) == 0:
                logger.warning("no result")
                continue

            raw = result[0]
            parsed = parse_sensevoice_text(raw.get("text", ""))

            text = parsed["text"]
            if not text or text in ("。", "."):
                logger.warning("empty")
                continue

            # 按标点切句, 按字符位置估计时间戳
            sentences = self._split_text_to_sentences(
                text, chunk_start, chunk_end, parsed)
            all_segments.extend(sentences)
            print(f"{len(sentences)}句")  # inline progress (completes line above); keep as print

        # 合并
        merged = self._deduplicate_segments(all_segments)

        out_json = ctx.vdir / "transcript.json"
        write_json(out_json, merged)

        n_emotion = sum(1 for s in merged if s.get("emotion"))
        n_events = sum(1 for s in merged if s.get("audio_events"))
        return StageResult(
            ok=True, artifacts=[out_json],
            message=f"{len(merged)} 段 (情感{n_emotion} 事件{n_events})",
        )

    def _split_text_to_sentences(self, text: str, chunk_start: float,
                                  chunk_end: float, parsed: dict) -> list[dict]:
        """按标点将 chunk 文本切分为句子, 按字符位置比例估算时间戳。"""
        parts = _SENTENCE_SPLIT_RE.split(text)
        sentences = []
        # 累计字符位置用于估算时间
        char_positions = [0]
        for part in parts:
            if part.strip():
                char_positions.append(char_positions[-1] + len(part) + 1)

        total_chars = char_positions[-1] if len(char_positions) > 1 else 1
        chunk_dur = chunk_end - chunk_start

        pos_idx = 0
        for part in parts:
            part = part.strip()
            if not part:
                pos_idx += 1
                continue
            # 估算时间: 按字符位置比例
            ratio_start = char_positions[pos_idx] / total_chars if total_chars > 0 else 0
            ratio_end = char_positions[pos_idx + 1] / total_chars if total_chars > 0 else 1
            start = chunk_start + ratio_start * chunk_dur
            end = chunk_start + ratio_end * chunk_dur
            pos_idx += 1

            sentences.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "text": part,
                "emotion": parsed.get("emotion"),
                "audio_events": parsed.get("audio_events", []),
                "language": parsed.get("language"),
            })
        return sentences

    def _deduplicate_segments(self, segments: list[dict]) -> list[dict]:
        """合并相邻的重复/重叠段。"""
        if len(segments) <= 1:
            return segments
        merged = [segments[0]]
        for seg in segments[1:]:
            prev = merged[-1]
            if seg["text"] == prev["text"] and seg["start"] <= prev["end"] + 1:
                prev["end"] = max(prev["end"], seg["end"])
                for ev in seg.get("audio_events", []):
                    if ev not in prev.get("audio_events", []):
                        prev.setdefault("audio_events", []).append(ev)
                if seg.get("emotion") and not prev.get("emotion"):
                    prev["emotion"] = seg["emotion"]
            else:
                merged.append(seg)
        return merged
