"""阶段 s8: 质量校验。

对已切好+响度匹配过的 clips 做自动质量检查,产出 quality_report.json。

检查项:
  - 静音片段: RMS 低于阈值的无意义样本
  - 削波检测: peak 超过阈值的样本
  - 文本-音频长度异常: 字/秒 比率异常(转写可能错误)
  - 重复片段: 声纹相似度过高的片段对(可能是同一句被切了多次)

输出: output/<video>/quality_report.json + quality.csv
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s8")


class S8Validate(Stage):
    name = "s8"
    order: float = 8.0
    description = "质量校验"
    produces = []  # 动态: quality_report.json 在 out_dir
    requires = []

    def skip_if(self, ctx: PipelineContext) -> bool:
        # validate.enabled=false 时跳过
        return not ctx.config.get("validate", {}).get("enabled", True)

    def is_done(self, ctx: PipelineContext) -> bool:
        return (ctx.out_dir / "quality_report.json").exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        cfg = ctx.config.get("validate", {})
        silence_threshold = cfg.get("silence_threshold_rms", 0.02)
        text_rate_min = cfg.get("text_rate_min", 2)
        text_rate_max = cfg.get("text_rate_max", 30)
        clipping_threshold = cfg.get("clipping_threshold_db", -1.0)
        dup_similarity = cfg.get("duplicate_similarity", 0.95)

        clips_dir = ctx.out_dir / "clips"
        manifest_path = ctx.out_dir / "manifest.jsonl"
        if not clips_dir.exists():
            return StageResult(ok=False, message=f"无 clips/ 目录: {clips_dir}")

        # 读 manifest, 按 clip 文件名建索引(稳定主键, 不依赖行顺序)
        manifest_by_clip: dict[str, dict] = {}
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    clip_name = item.get("clip")
                    if clip_name:
                        manifest_by_clip[clip_name] = item

        issues = []
        issues_csv = []
        clip_embeddings = {}  # clip_name -> embedding (用于重复检测)
        n_manifest_missing = 0

        clips = sorted(clips_dir.glob("*.wav"))
        logger.info(f"{ctx.video_name}: 校验 {len(clips)} 个片段 ...")

        for idx, clip in enumerate(clips):
            try:
                data, sr = sf.read(str(clip))
                mono = data[:, 0] if data.ndim == 2 else data
                duration = len(mono) / sr

                clip_issues = []
                item = manifest_by_clip.get(clip.name)

                # 1. 静音检测
                if len(mono) > 0:
                    win = max(1, int(0.02 * sr))
                    n_windows = len(mono) // win
                    if n_windows > 0:
                        rms = np.array([
                            np.sqrt(np.mean(mono[i*win:(i+1)*win]**2))
                            for i in range(n_windows)])
                        voice_ratio = (rms >= silence_threshold).mean()
                        if voice_ratio < 0.10:  # 少于10%的窗口有声音
                            clip_issues.append("silence")
                            issues_csv.append({"idx": idx, "clip": clip.name,
                                               "issue": "silence",
                                               "detail": f"语音占比 {voice_ratio:.1%}"})

                # 2. 削波检测
                if len(mono) > 0:
                    peak_db = 20 * np.log10(np.max(np.abs(mono)) + 1e-10)
                    if peak_db > clipping_threshold:
                        clip_issues.append("clipping")
                        issues_csv.append({"idx": idx, "clip": clip.name,
                                           "issue": "clipping",
                                           "detail": f"peak={peak_db:.1f}dB"})

                # 3. 文本-音频长度异常(按文件名从 manifest 查文本)
                if item is None:
                    # clip 在 manifest 中缺失: 标记, 无法做文本比率校验
                    n_manifest_missing += 1
                    clip_issues.append("manifest_missing")
                    issues_csv.append({"idx": idx, "clip": clip.name,
                                       "issue": "manifest_missing",
                                       "detail": "manifest.jsonl 中无该 clip 记录(可能切片与清单不同步)"})
                else:
                    text = item.get("text", "")
                    # 去掉 nonverbal 标签
                    nonverbal_tag = ctx.config["output"].get("nonverbal_tag", "[non-verbal]")
                    if text != nonverbal_tag and len(text) > 0:
                        char_rate = len(text) / duration if duration > 0 else 0
                        if char_rate < text_rate_min:
                            clip_issues.append("text_too_slow")
                            issues_csv.append({"idx": idx, "clip": clip.name,
                                               "issue": "text_too_slow",
                                               "detail": f"{char_rate:.1f} 字/秒 (文本\"{text[:30]}\", {duration:.1f}s)"})
                        elif char_rate > text_rate_max:
                            clip_issues.append("text_too_fast")
                            issues_csv.append({"idx": idx, "clip": clip.name,
                                               "issue": "text_too_fast",
                                               "detail": f"{char_rate:.1f} 字/秒 (文本\"{text[:30]}\", {duration:.1f}s)"})

                # 4. 提取声纹 embedding (用于重复检测)
                if clip_issues or dup_similarity < 1.0:
                    # 只对有问题的片段或所有片段提 embedding
                    emb = self._simple_embedding(mono, sr)
                    if emb is not None:
                        clip_embeddings[clip.name] = emb

                if clip_issues:
                    issues.append({"idx": idx, "clip": clip.name,
                                   "issues": clip_issues})

            except Exception as e:
                issues_csv.append({"idx": idx, "clip": clip.name,
                                   "issue": "read_error", "detail": str(e)})

        # 5. 重复片段检测(在所有 embeddings 中)
        if len(clip_embeddings) > 1:
            emb_names = list(clip_embeddings.keys())
            emb_matrix = np.stack([clip_embeddings[n] for n in emb_names])
            # 归一化
            norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1
            emb_normalized = emb_matrix / norms
            sim_matrix = emb_normalized @ emb_normalized.T
            # 只看上三角(排除自相似)
            for i in range(len(emb_names)):
                for j in range(i + 1, len(emb_names)):
                    sim = float(sim_matrix[i, j])
                    if sim > dup_similarity:
                        issues_csv.append({
                            "idx": -1, "clip": emb_names[i],
                            "issue": "duplicate",
                            "detail": f"与 {emb_names[j]} 相似度 {sim:.3f}",
                        })
                        issues.append({
                            "idx": -1, "clip": emb_names[i],
                            "issues": ["duplicate"],
                            "duplicate_of": emb_names[j],
                            "similarity": round(sim, 3),
                        })

        # 写报告
        n_silence = sum(1 for i in issues if "silence" in i.get("issues", []))
        n_clipping = sum(1 for i in issues if "clipping" in i.get("issues", []))
        n_text_slow = sum(1 for i in issues if "text_too_slow" in i.get("issues", []))
        n_text_fast = sum(1 for i in issues if "text_too_fast" in i.get("issues", []))
        n_duplicate = sum(1 for i in issues if "duplicate" in i.get("issues", []))

        report = {
            "video": ctx.video_name,
            "total_clips": len(clips),
            "issues_found": len(issues),
            "summary": {
                "silence": n_silence,
                "clipping": n_clipping,
                "text_too_slow": n_text_slow,
                "text_too_fast": n_text_fast,
                "duplicate": n_duplicate,
                "manifest_missing": n_manifest_missing,
            },
            "issues": issues,
        }

        report_path = ctx.out_dir / "quality_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # 写 CSV(便于 Excel/LibreOffice 筛选)
        csv_path = ctx.out_dir / "quality.csv"
        if issues_csv:
            fieldnames = ["idx", "clip", "issue", "detail"]
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(issues_csv)

        return StageResult(
            ok=True,
            artifacts=[report_path],
            message=(f"总 {len(clips)} 片段, 发现问题 {len(issues)} 个 "
                     f"(静音{n_silence} 削波{n_clipping} "
                     f"文本偏慢{n_text_slow} 文本偏快{n_text_fast} 重复{n_duplicate})"),
        )

    def _simple_embedding(self, audio: np.ndarray, sr: int) -> np.ndarray | None:
        """提取音频节奏特征 embedding(用于重复检测)。

        把音频按固定窗口(0.1s)分帧,取每帧 RMS 能量,组成能量包络向量。
        不同句子的节奏/停顿模式不同,包络曲线也不一样。
        降采样到固定长度用作特征向量。
        """
        if len(audio) < int(0.5 * sr):  # 短于 0.5s 跳过
            return None
        try:
            # 0.1s 窗口的 RMS 能量包络
            frame_len = int(0.1 * sr)
            hop = int(0.05 * sr)  # 50% overlap
            n_frames = (len(audio) - frame_len) // hop + 1
            if n_frames < 5:
                return None
            envelope = np.array([
                np.sqrt(np.mean(audio[i*hop:i*hop+frame_len]**2) + 1e-12)
                for i in range(n_frames)])
            # 归一化能量包络(消除音量影响)
            if envelope.max() > 0:
                envelope = envelope / envelope.max()
            # 均值降采样到固定长度 50(保留整体形状)
            target_len = 50
            if len(envelope) > target_len:
                indices = np.linspace(0, len(envelope) - 1, target_len).astype(int)
                envelope = envelope[indices]
            elif len(envelope) < target_len:
                envelope = np.pad(envelope, (0, target_len - len(envelope)))
            return envelope.astype(np.float32)
        except Exception:
            return None
