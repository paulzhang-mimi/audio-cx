# 静音切片架构重构 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把"先转录整段"改为"先静音切片成短段→逐段批量转录→CAM++切片级筛选",根治转写质量差 + 目标段混入他人语音两大问题;保留 TTS 导出后端(s5-s8),可回退 pyannote。

**Architecture:** 新增 s1d(OpenVPI 静音切片),大改 s2(批量逐段转录)、s4(CAM++ 声纹筛选)、s4b(review 用 utterance concat);s3 pyannote 不装配但保留代码;config 加 `pipeline.mode: slice|diarize` 开关。utterance 文件名作统一主键贯穿 s2/s4/s4b/s5。

**Tech Stack:** Python 3.13 / funasr(SenseVoiceSmall + CAM++) / librosa(静音切片) / 现有 pipeline 框架(Stage 基类、engine、断点续传)。

**设计文档:** `docs/superpowers/specs/2026-07-24-silence-slice-architecture-design.md`

**环境约束(AGENTS.md,不可违背):**
- 不写 pytest——正确性靠真实音频验证(video 01)
- 断点续传(产物落盘即完成,重跑跳过)
- 中文路径必须用 `__file__` 拼接,禁命令行传中文
- 强制离线(HF_HUB_OFFLINE=1),模型从 ModelScope/本地
- `$PY` = `/root/miniconda3/envs/audio_extract/bin/python`,项目根 `/data/github/audio-cx`

**验证方式(替代 pytest):** 每个 Task 末尾在 video 01 真实音频上跑该阶段 + 检查产物。`cd /data/github/audio-cx` 后每条命令带此前缀。

---

## 文件结构

**新增:**
- `scripts/pipeline/stages/s1d_slice.py` — 静音切片阶段(移植 OpenVPI slicer2)
- `scripts/utils/slice_silence.py` — 纯切片工具函数(Slicer 类 + slice_audio 函数),无 Stage 依赖,可单测
- `scripts/pipeline/stages/s4_cam_filter.py` — CAM++ 切片级声纹筛选阶段(slice 模式专用)
- 保留 `s4_match.py`(diarization 版,mode=diarize 时用)

**修改:**
- `scripts/pipeline/stages/s2_sensevoice.py` — 改批量逐 utterance 转录(slice 模式)
- `scripts/pipeline/stages/s4b_review.py` — review 用 passed utterance 文件 concat(slice 模式)
- `scripts/pipeline/stages/s5_slice.py` — 切片源改 passed utterances(slice 模式)
- `scripts/pipeline/engine.py` — `build_default_engine` 按 `pipeline.mode` 装配
- `scripts/pipeline/config_schema.py` — 加 `SliceConfig`、`PipelineConfig`;`MatchingConfig`/`AsrConfig` 加字段
- `scripts/config.yaml` — 加 `slice`/`pipeline` 段,matching/asr 加字段

**不动:** s1/s1b/s1c/s6/s7/s8,exporters,utils(除新增 slice_silence)。

---

## Task 1: 新增 `slice_silence.py` 工具(移植 OpenVPI slicer2)

**Files:**
- Create: `scripts/utils/slice_silence.py`

把 audio-preprocess 的 `slice_audio_v2.py` + 依赖的 `slice_by_max_duration`/`merge_short_chunks` 合并成一个无外部依赖(librosa/numpy/soundfile 已装)的纯工具模块。

- [ ] **Step 1: 创建 `scripts/utils/slice_silence.py`**

```python
"""静音切片工具(移植自 audio-preprocess 的 OpenVPI slicer2)。

按 RMS 能量检测静音,在静音间隔处把长音频切成自然语音段(5~30s)。
用于 s1d: 把 vocals.wav 切成短 utterance, 使后续 s2 转录在短段上做(质量好)。
"""

from __future__ import annotations

import math
from typing import Iterable

import librosa
import numpy as np


def slice_by_max_duration(audio: np.ndarray, max_duration: float, rate: int) -> Iterable[np.ndarray]:
    """超过 max_duration 的段均匀再切。"""
    if len(audio) > max_duration * rate:
        n_chunks = math.ceil(len(audio) / (max_duration * rate))
        chunk_size = math.ceil(len(audio) / n_chunks)
        for i in range(0, len(audio), chunk_size):
            yield audio[i:i + chunk_size]
    else:
        yield audio


def merge_short_chunks(chunks: list[np.ndarray], max_duration: float, rate: int) -> list[np.ndarray]:
    """把过短切片合并, 直到接近 max_duration。"""
    merged: list[np.ndarray] = []
    buffer: list[np.ndarray] = []
    length = 0
    for chunk in chunks:
        if length + len(chunk) > max_duration * rate and buffer:
            merged.append(np.concatenate(buffer))
            buffer, length = [chunk], 0
        else:
            buffer.append(chunk)
            length += len(chunk)
    if buffer:
        merged.append(np.concatenate(buffer))
    return merged


class Slicer:
    """OpenVPI slicer2: RMS 检测静音并标记切点。"""

    def __init__(self, sr: int, threshold: float = -40.0, min_length: int = 5000,
                 min_interval: int = 300, hop_size: int = 10, max_sil_kept: int = 5000):
        if not min_length >= min_interval >= hop_size:
            raise ValueError("需要 min_length >= min_interval >= hop_size")
        if not max_sil_kept >= hop_size:
            raise ValueError("需要 max_sil_kept >= hop_size")
        min_interval = sr * min_interval / 1000
        self.threshold = 10 ** (threshold / 20.0)
        self.hop_size = round(sr * hop_size / 1000)
        self.win_size = min(round(min_interval), 4 * self.hop_size)
        self.min_length = round(sr * min_length / 1000 / self.hop_size)
        self.min_interval = round(min_interval / self.hop_size)
        self.max_sil_kept = round(sr * max_sil_kept / 1000 / self.hop_size)

    def _apply(self, waveform: np.ndarray, begin: int, end: int) -> np.ndarray:
        return waveform[begin * self.hop_size:min(len(waveform), end * self.hop_size)]

    def slice(self, waveform: np.ndarray) -> list[np.ndarray]:
        samples = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
        if len(samples) <= self.min_length * self.hop_size:
            return [waveform]
        rms_list = librosa.feature.rms(
            y=samples, frame_length=self.win_size, hop_length=self.hop_size).squeeze(0)
        sil_tags: list[tuple[int, int]] = []
        silence_start = None
        clip_start = 0
        for i, rms in enumerate(rms_list):
            if rms < self.threshold:
                if silence_start is None:
                    silence_start = i
                continue
            if silence_start is None:
                continue
            is_leading = silence_start == 0 and i > self.max_sil_kept
            need_slice = (i - silence_start >= self.min_interval
                          and i - clip_start >= self.min_length)
            if not is_leading and not need_slice:
                silence_start = None
                continue
            if i - silence_start <= self.max_sil_kept:
                pos = rms_list[silence_start:i + 1].argmin() + silence_start
                sil_tags.append((0, pos) if silence_start == 0 else (pos, pos))
                clip_start = pos
            elif i - silence_start <= self.max_sil_kept * 2:
                pos = rms_list[i - self.max_sil_kept:silence_start + self.max_sil_kept + 1].argmin()
                pos += i - self.max_sil_kept
                pos_l = rms_list[silence_start:silence_start + self.max_sil_kept + 1].argmin() + silence_start
                pos_r = rms_list[i - self.max_sil_kept:i + 1].argmin() + i - self.max_sil_kept
                if silence_start == 0:
                    sil_tags.append((0, pos_r)); clip_start = pos_r
                else:
                    sil_tags.append((min(pos_l, pos), max(pos_r, pos))); clip_start = max(pos_r, pos)
            else:
                pos_l = rms_list[silence_start:silence_start + self.max_sil_kept + 1].argmin() + silence_start
                pos_r = rms_list[i - self.max_sil_kept:i + 1].argmin() + i - self.max_sil_kept
                sil_tags.append((0, pos_r) if silence_start == 0 else (pos_l, pos_r))
                clip_start = pos_r
            silence_start = None
        total = rms_list.shape[0]
        if silence_start is not None and total - silence_start >= self.min_interval:
            end = min(total, silence_start + self.max_sil_kept)
            pos = rms_list[silence_start:end + 1].argmin() + silence_start
            sil_tags.append((pos, total + 1))
        if not sil_tags:
            return [waveform]
        chunks: list[np.ndarray] = []
        if sil_tags[0][0] > 0:
            chunks.append(self._apply(waveform, 0, sil_tags[0][0]))
        for i in range(len(sil_tags) - 1):
            chunks.append(self._apply(waveform, sil_tags[i][1], sil_tags[i + 1][0]))
        if sil_tags[-1][1] < total:
            chunks.append(self._apply(waveform, sil_tags[-1][1], total))
        return chunks


def slice_audio_by_silence(audio: np.ndarray, rate: int, *,
                           min_duration: float = 5.0, max_duration: float = 30.0,
                           min_silence: float = 0.3, top_db: float = -40.0,
                           hop_length: int = 10, max_silence_kept: float = 0.5,
                           merge_short: bool = True) -> list[tuple[np.ndarray, int]]:
    """切音频, 返回 [(chunk, start_sample), ...]。

    start_sample = 该 chunk 在原 audio 中的起始样本偏移(用于算秒级时间戳)。
    """
    # 记录每段在原 audio 的偏移: 先切出片段再反推样本起点
    slicer = Slicer(sr=rate, threshold=top_db, min_length=int(min_duration * 1000),
                    min_interval=int(min_silence * 1000), hop_size=hop_length,
                    max_sil_kept=int(max_silence_kept * 1000))
    raw = slicer.slice(audio)
    # raw 是按 sil_tags 切的连续段, 偏移可累加得到
    results: list[tuple[np.ndarray, int]] = []
    offset = 0
    for seg in raw:
        # 段内若仍超 max_duration 再切(硬切, 不一定在静音处, 但保证上限)
        for sub in slice_by_max_duration(seg, max_duration, rate):
            results.append((sub, offset))
            offset += len(sub)
    if merge_short:
        # 合并过短(不重算偏移; 合并后的 chunk 用第一段的 offset)
        merged: list[tuple[np.ndarray, int]] = []
        buf_audio, buf_off, buf_len = [], None, 0
        for chunk, off in results:
            if buf_len + len(chunk) > max_duration * rate and buf_audio:
                merged.append((np.concatenate(buf_audio), buf_off))
                buf_audio, buf_off, buf_len = [chunk], off, len(chunk)
            else:
                if buf_off is None:
                    buf_off = off
                buf_audio.append(chunk); buf_len += len(chunk)
        if buf_audio:
            merged.append((np.concatenate(buf_audio), buf_off))
        return merged
    return results
```

- [ ] **Step 2: 语法检查**

```bash
$PY -m py_compile scripts/utils/slice_silence.py && echo OK
```

- [ ] **Step 3: 真实音频验证(切 vocals.wav,看段数+时长分布+偏移对齐)**

```bash
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
import soundfile as sf, numpy as np
from utils.slice_silence import slice_audio_by_silence
audio, rate = sf.read("work/01/vocals.wav")
chunks = slice_audio_by_silence(audio, rate)
durs = [len(c)/rate for c, _ in chunks]
print(f"切出 {len(chunks)} 段, 总时长 {sum(durs):.1f}s, 原音频 {len(audio)/rate:.1f}s")
print(f"时长: min {min(durs):.1f} max {max(durs):.1f} 中位 {sorted(durs)[len(durs)//2]:.1f}")
# 验证偏移对齐: chunks 拼回去应覆盖原音频(允许静音间隙)
print("首段偏移:", chunks[0][1], "末段末尾样本:", chunks[-1][1]+len(chunks[-1][0]), "总样本:", len(audio))
PY
```
Expected: 切出 ~100-300 段, 时长 5-30s, 偏移在合理范围。

- [ ] **Step 4: Commit**

```bash
git add scripts/utils/slice_silence.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: 新增 slice_silence 静音切片工具(移植 OpenVPI slicer2)"
```

---

## Task 2: 新增 s1d 切片阶段

**Files:**
- Create: `scripts/pipeline/stages/s1d_slice.py`

- [ ] **Step 1: 创建 `scripts/pipeline/stages/s1d_slice.py`**

```python
"""阶段 s1d: 静音切片(新增, slice 模式专用)。

把去噪后的 vocals.wav 按静音切成 5~30s 短 utterance, 使 s2 在短段上转录(质量好),
s4 在切片级做声纹筛选(不依赖时间戳对齐)。

输入: work/<video>/vocals.wav
输出: work/<video>/utterances/<video>_NNNNNN.wav + utterances.json + utterances_done.flag
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import soundfile as sf

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s1d")


class S1dSlice(Stage):
    name = "s1d"
    order: float = 1.8
    description = "静音切片"
    produces = ["utterances.json"]
    requires = ["vocals.wav"]

    def is_done(self, ctx: PipelineContext) -> bool:
        return (ctx.vdir / "utterances_done.flag").exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils.slice_silence import slice_audio_by_silence

        vocals = ctx.vdir / "vocals.wav"
        if not vocals.exists():
            return StageResult(ok=False, message=f"切片源不存在: {vocals}")

        cfg = ctx.config.get("slice", {})
        audio, rate = sf.read(str(vocals))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # -> mono

        chunks = slice_audio_by_silence(
            audio, rate,
            min_duration=cfg.get("min_duration", 5.0),
            max_duration=cfg.get("max_duration", 30.0),
            min_silence=cfg.get("min_silence", 0.3),
            top_db=cfg.get("top_db", -40.0),
            merge_short=cfg.get("merge_short", True),
        )

        utt_dir = ctx.vdir / "utterances"
        utt_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for idx, (chunk, start_sample) in enumerate(chunks):
            name = f"{ctx.video_name}_{idx:06d}.wav"
            sf.write(str(utt_dir / name), chunk, rate, subtype="PCM_16")
            manifest.append({
                "name": name,
                "start": round(start_sample / rate, 3),
                "end": round((start_sample + len(chunk)) / rate, 3),
                "duration": round(len(chunk) / rate, 3),
            })

        utt_json = ctx.vdir / "utterances.json"
        utt_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (ctx.vdir / "utterances_done.flag").write_text(
            f"utterances={len(manifest)} sr={rate}", encoding="utf-8")

        return StageResult(
            ok=True, artifacts=[utt_json, ctx.vdir / "utterances_done.flag"],
            message=f"切 {len(manifest)} 段 (5-30s, 来自 vocals.wav)",
        )
```

- [ ] **Step 2: 语法检查 + 验证(直接 import 跑, 不经 engine)**

```bash
$PY -m py_compile scripts/pipeline/stages/s1d_slice.py && echo COMPILE_OK
# 真实验证(模拟 ctx 跑 s1d):
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config, get_project_root
from pipeline.engine import PipelineContext
from pipeline.stages.s1d_slice import S1dSlice
config = load_config(); root = get_project_root(config)
ctx = PipelineContext(video_name="01", vdir=root/"work"/"01", out_dir=root/"output"/"01",
                      config=config, root=root)
r = S1dSlice().run(ctx)
print(r.ok, r.message)
import json
m = json.load(open("work/01/utterances.json"))
print("前3段:", [(x["name"], x["start"], x["end"]) for x in m[:3]])
PY
```
Expected: ok True, 切出 N 段, utterances/*.wav + utterances.json 生成。

- [ ] **Step 3: Commit**

```bash
git add scripts/pipeline/stages/s1d_slice.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: 新增 s1d 静音切片阶段"
```

---

## Task 3: config 新增 slice/pipeline 段 + matching/asr 字段 + schema

**Files:**
- Modify: `scripts/config.yaml`
- Modify: `scripts/pipeline/config_schema.py`

- [ ] **Step 1: config.yaml 加 slice/pipeline 段, matching/asr 加字段**

在 `denoise` 段后(`demucs` 前)加 `slice` 段;在文件顶部 `paths` 段后加 `pipeline` 段;`matching` 加 cam 字段;`asr` 加 hotword。

具体编辑 `scripts/config.yaml`:

(a) 在 `paths:` 段最后(whisper_model 那行后)加:
```yaml
pipeline:
  mode: "slice"   # slice=新流水线(静音切片+CAM++); diarize=旧(pyannote, 可回退)
```

(b) 在 denoise 段后、demucs 段前加:
```yaml
# 静音切片(s1d, 移植 OpenVPI slicer2): 把 vocals.wav 切成 5~30s 短段
slice:
  min_duration: 5.0
  max_duration: 30.0
  min_silence: 0.3
  top_db: -40
  merge_short: true
```

(c) `matching:` 段末尾加:
```yaml
  cam_model: "cam++"            # s4 slice 模式: funasr 声纹模型
  cam_threshold: 0.6            # s4 slice 模式: 切片级声纹筛选阈值
```

(d) `asr:` 段末尾加:
```yaml
  hotword_zh: "人间灯火倒映湖中,她的渴望让静水泛起涟漪。若代价只是孤独,那就让这份愿望肆意流淌。"
```

- [ ] **Step 2: config_schema.py 加 SliceConfig/PipelineConfig, MatchingConfig/AsrConfig 加字段**

`scripts/pipeline/config_schema.py`:

(a) 新增 dataclass(放在 `DiarizationConfig` 之后):
```python
@dataclass
class SliceConfig(_DictDataclass):
    min_duration: float = 5.0
    max_duration: float = 30.0
    min_silence: float = 0.3
    top_db: float = -40.0
    merge_short: bool = True


@dataclass
class PipelineConfig(_DictDataclass):
    mode: str = "slice"   # slice | diarize
```

(b) `MatchingConfig` 末尾加:
```python
    cam_model: str = "cam++"
    cam_threshold: float = 0.6
```

(c) `AsrConfig` 末尾加:
```python
    hotword_zh: str = ""
```

(d) `AppConfig` 加字段(在 diarization 后):
```python
    slice: SliceConfig = field(default_factory=SliceConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
```

(e) `_SECTION_TYPES` dict 加:
```python
    "slice": SliceConfig, "pipeline": PipelineConfig,
```

- [ ] **Step 3: 语法检查 + 验证 schema 加载**

```bash
$PY -m py_compile scripts/pipeline/config_schema.py scripts/config.yaml.invalid 2>/dev/null; $PY -c "import yaml; yaml.safe_load(open('scripts/config.yaml'))" && echo YAML_OK
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config
c = load_config()
print("pipeline.mode:", c.pipeline.mode)
print("slice:", c.slice.min_duration, c.slice.max_duration)
print("matching.cam_threshold:", c.matching.cam_threshold)
print("asr.hotword_zh len:", len(c.asr.hotword_zh))
PY
```
Expected: mode=slice, slice 字段正确, cam_threshold=0.6, hotword 非空。

- [ ] **Step 4: Commit**

```bash
git add scripts/config.yaml scripts/pipeline/config_schema.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: config 加 slice/pipeline 段 + matching(cam)/asr(hotword) 字段"
```

---

## Task 4: 大改 s2 为批量逐 utterance 转录(slice 模式)

**Files:**
- Modify: `scripts/pipeline/stages/s2_sensevoice.py`

slice 模式下 s2 读 `utterances.json`,对每个 utterance 批量 `generate`(一次传多个文件),产物 `transcript.json` 每条带 name(utterance 文件名)。diarize 模式保留旧逻辑(120s 硬切)。

- [ ] **Step 1: 改 s2 的 run 方法 + get_model 加 hotword**

`scripts/pipeline/stages/s2_sensevoice.py`:

(a) `get_model` 的 `model.generate` 调用处已有;改 run 方法。在 `run` 方法开头判断 mode:

替换 `run` 方法体(从 `def run` 到方法结束)为:

```python
    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import read_json, write_json
        mode = ctx.config.get("pipeline", {}).get("mode", "slice")
        if mode == "slice":
            return self._run_slice_mode(ctx)
        return self._run_diarize_mode(ctx)

    def _run_slice_mode(self, ctx: PipelineContext) -> StageResult:
        """slice 模式: 逐 utterance 批量转录。"""
        from utils import read_json, write_json
        model = get_model(ctx.config, ctx.root)
        utt_manifest = read_json(ctx.vdir / "utterances.json")  # [{name,start,end,duration}]
        utt_dir = ctx.vdir / "utterances"
        hotword = ctx.config.get("asr", {}).get("hotword_zh", "") or None

        # 按文件名建 name->meta 映射
        by_name = {u["name"]: u for u in utt_manifest}
        wav_files = [str(utt_dir / u["name"]) for u in utt_manifest]

        logger.info(f"[s2] slice 模式: 批量转录 {len(wav_files)} 个 utterance ...")
        # 分批 generate(funasr 一次传多文件, 内部并行; batch_size_s 控每批总秒数)
        all_results = []
        batch_size_s = 300
        for i in range(0, len(wav_files), 24):  # 每批最多 24 个文件(防显存)
            batch = wav_files[i:i + 24]
            res = model.generate(input=batch, batch_size_s=batch_size_s,
                                 language=ctx.config["asr"].get("language", "zh"),
                                 use_itn=True, hotword=hotword)
            all_results.extend(res)
            logger.info(f"[s2]   {min(i+24, len(wav_files))}/{len(wav_files)}")

        segments = []
        for u, raw in zip(utt_manifest, all_results):
            parsed = parse_sensevoice_text(raw.get("text", ""))
            segments.append({
                "name": u["name"],
                "start": u["start"], "end": u["end"], "duration": u["duration"],
                "text": parsed["text"],
                "emotion": parsed.get("emotion"),
                "audio_events": parsed.get("audio_events", []),
                "language": parsed.get("language"),
            })
        out_json = ctx.vdir / "transcript.json"
        write_json(out_json, segments)
        n_em = sum(1 for s in segments if s.get("emotion"))
        return StageResult(ok=True, artifacts=[out_json],
                           message=f"{len(segments)} 段 (slice模式批量转录, 情感{n_em})")

    def _run_diarize_mode(self, ctx: PipelineContext) -> StageResult:
        """diarize 模式: 保留旧 120s 硬切逻辑(可回退)。
        ... (把原 run 方法的完整逻辑移到这里) ...
        """
```

注意:把**原 run 方法体**(从 `model = get_model(...)` 到 `return StageResult(...)`)整体移进 `_run_diarize_mode`,保持不变。

(b) 确认 `parse_sensevoice_text` 仍模块级可用(已是)。

- [ ] **Step 2: 语法检查**

```bash
$PY -m py_compile scripts/pipeline/stages/s2_sensevoice.py && echo OK
```

- [ ] **Step 3: 真实验证(slice 模式跑 s2)**

```bash
# 确保 utterances.json 在(Task 2 已生成)
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config, get_project_root
from pipeline.engine import PipelineContext
from pipeline.stages.s2_sensevoice import S2SenseVoice
config = load_config(); root = get_project_root(config)
ctx = PipelineContext(video_name="01", vdir=root/"work"/"01", out_dir=root/"output"/"01",
                      config=config, root=root)
r = S2SenseVoice().run(ctx)
print(r.ok, r.message)
import json
t = json.load(open("work/01/transcript.json"))
print("前3条:")
for s in t[:3]: print(" ", s["name"], s["text"][:40])
# 对比旧版: 抽样字数应明显增多(120s块38字 vs 短段更多)
print("平均字数:", sum(len(s["text"]) for s in t)/len(t))
PY
```
Expected: ok True, 每条带 name, 文本明显比旧 120s 块完整(平均字数高)。

- [ ] **Step 4: Commit**

```bash
git add scripts/pipeline/stages/s2_sensevoice.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: s2 slice 模式批量逐 utterance 转录(保留 diarize 旧逻辑可回退)"
```

---

## Task 5: 新增 s4_cam_filter(CAM++ 切片级声纹筛选)

**Files:**
- Create: `scripts/pipeline/stages/s4_cam_filter.py`

- [ ] **Step 1: 创建 `scripts/pipeline/stages/s4_cam_filter.py`**

```python
"""阶段 s4 (slice 模式): CAM++ 切片级声纹筛选。

对每个 utterance 提 CAM++ 192维声纹, 与参考音频比 cosine, ≥阈值保留。
替代 diarize 模式的 pyannote + resemblyzer 逻辑(切片级判定, 不依赖时间戳对齐)。

输入: work/<video>/utterances/*.wav + reference_voice.wav
输出: work/<video>/target_segments.json {target_count, threshold, passed:[name], sims:{name:float}}
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s4")

_model = None


def _get_cam_model(ctx: PipelineContext):
    """加载 CAM++ 模型(进程级单例)。"""
    global _model
    if _model is None:
        from funasr import AutoModel
        model_id = ctx.config.get("matching", {}).get("cam_model", "cam++")
        logger.info(f"加载 CAM++ 声纹模型 ({model_id}) ...")
        _model = AutoModel(model=model_id, log_level="ERROR", disable_pbar=True)
        logger.info("CAM++ 加载完成")
    return _model


def _extract_embedding(model, wav_path: Path) -> np.ndarray:
    """提 CAM++ 192维声纹, L2 归一化。"""
    res = model.generate(input=str(wav_path))
    emb = res[0]["spk_embedding"].squeeze(0).float()
    emb = F.normalize(emb, dim=0)
    return emb.cpu().numpy()


def _get_ref_embedding(model, ctx: PipelineContext) -> np.ndarray:
    """参考声纹(缓存 .npy + .meta.json, mtime/size 失效判定, 复用 s4_match 思路)。"""
    cache = ctx.root / ctx.config["paths"]["work_dir"] / "cam_ref_embedding.npy"
    meta_path = cache.with_suffix(".meta.json")
    ref_path = ctx.root / ctx.config["paths"]["reference_voice"]
    if not ref_path.exists():
        raise FileNotFoundError(f"参考音频不存在: {ref_path}")
    ref_stat = ref_path.stat()
    cur_meta = {"source": ref_path.name, "mtime": ref_stat.st_mtime, "size": ref_stat.st_size}
    if cache.exists() and meta_path.exists():
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
            if (saved.get("source") == cur_meta["source"]
                    and saved.get("mtime") == cur_meta["mtime"]
                    and saved.get("size") == cur_meta["size"]):
                logger.info(f"参考声纹缓存有效 -> {cache.name}")
                return np.load(cache)
        except Exception:
            pass
    cache.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"提取参考声纹 {ref_path.name} ...")
    emb = _extract_embedding(model, ref_path)
    np.save(cache, emb)
    meta_path.write_text(json.dumps(cur_meta, ensure_ascii=False), encoding="utf-8")
    return emb


class S4CamFilter(Stage):
    name = "s4"
    order: float = 4.0
    description = "CAM++ 声纹筛选"
    produces = ["target_segments.json"]
    requires = ["utterances.json"]

    def is_done(self, ctx: PipelineContext) -> bool:
        return (ctx.vdir / "target_segments.json").exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import read_json, write_json
        model = _get_cam_model(ctx)
        ref_emb = _get_ref_embedding(model, ctx)
        threshold = ctx.config.get("matching", {}).get("cam_threshold", 0.6)

        utt_manifest = read_json(ctx.vdir / "utterances.json")
        utt_dir = ctx.vdir / "utterances"
        passed, sims = [], {}
        logger.info(f"对 {len(utt_manifest)} 个 utterance 筛选 (阈值 {threshold}) ...")
        for i, u in enumerate(utt_manifest):
            wav = utt_dir / u["name"]
            if not wav.exists():
                continue
            emb = _extract_embedding(model, wav)
            sim = float(np.dot(ref_emb, emb))  # 都已 L2 归一化, 点积即 cosine
            sims[u["name"]] = round(sim, 4)
            if sim >= threshold:
                passed.append(u["name"])
            if (i + 1) % 50 == 0:
                logger.info(f"  {i+1}/{len(utt_manifest)} (通过 {len(passed)})")
        logger.info(f"通过 {len(passed)}/{len(utt_manifest)} (阈值 {threshold})")

        result = {
            "mode": "slice",
            "target_count": len(passed),
            "threshold": threshold,
            "passed": passed,
            "sims": sims,
        }
        out_json = ctx.vdir / "target_segments.json"
        write_json(out_json, result)
        return StageResult(
            ok=True, artifacts=[out_json],
            message=f"通过 {len(passed)}/{len(utt_manifest)} 段 (CAM++ cosine≥{threshold})",
        )
```

- [ ] **Step 2: 语法检查**

```bash
$PY -m py_compile scripts/pipeline/stages/s4_cam_filter.py && echo OK
```

- [ ] **Step 3: 真实验证(可能需先下 cam++ 模型)**

先确认 cam++ 模型能加载(可能需联网下;若失败参考 s2 本地模型修复):
```bash
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config, get_project_root
from pipeline.engine import PipelineContext
from pipeline.stages.s4_cam_filter import S4CamFilter
config = load_config(); root = get_project_root(config)
ctx = PipelineContext(video_name="01", vdir=root/"work"/"01", out_dir=root/"output"/"01",
                      config=config, root=root)
r = S4CamFilter().run(ctx)
print(r.ok, r.message)
import json
d = json.load(open("work/01/target_segments.json"))
print("passed 数:", d["target_count"], "阈值:", d["threshold"])
print("前5个 passed sim:", [(n, d["sims"][n]) for n in d["passed"][:5]])
PY
```
Expected: 模型加载成功(若 cam++ 未缓存会先下), passed 数合理(几十~上百), sim 值 0~1。

- [ ] **Step 4: Commit**

```bash
git add scripts/pipeline/stages/s4_cam_filter.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: 新增 s4_cam_filter CAM++ 切片级声纹筛选(slice 模式)"
```

---

## Task 6: 小改 s4b review 导出(slice 模式用 passed utterance concat)

**Files:**
- Modify: `scripts/pipeline/stages/s4b_review.py`

slice 模式下 review.wav = passed utterance 文件 concat(段间 0.5s 静音), review.csv 列 name/start/end/duration/text/sim/keep。

- [ ] **Step 1: 加 slice 模式分支**

`s4b_review.py` 的 `run` 方法开头判断 mode。加一个 `_export_wav_csv_slice` 方法:

```python
    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import read_json
        ts = read_json(ctx.vdir / "target_segments.json")
        mode = ts.get("mode", "diarize")
        if mode == "slice":
            info = self._export_wav_csv_slice(ctx, ts)
        else:
            # 旧逻辑: audacity 或 wav_csv
            fmt = ctx.config.get("review", {}).get("format", "wav_csv")
            info = self._export_audacity(ctx, ts) if fmt == "audacity" else self._export_wav_csv(ctx, ts)
        return StageResult(ok=True, artifacts=[ctx.vdir / "review.csv", ctx.vdir / "review.wav"],
                           message=f"导出审核文件 ({info.get('segments',0)} 段, {mode}模式)")

    def _export_wav_csv_slice(self, ctx: PipelineContext, ts: dict) -> dict:
        """slice 模式: passed utterance 文件 concat 成 review.wav + csv。"""
        import csv, json, subprocess, tempfile
        from utils import read_json
        utt_meta = {u["name"]: u for u in read_json(ctx.vdir / "utterances.json")}
        transcript = {s["name"]: s for s in read_json(ctx.vdir / "transcript.json")}
        passed = ts.get("passed", [])
        sims = ts.get("sims", {})
        utt_dir = ctx.vdir / "utterances"
        sr = ctx.config["audio"]["sample_rate"]
        nonverbal_tag = ctx.config["output"].get("nonverbal_tag", "[non-verbal]")

        review_csv = ctx.vdir / "review.csv"
        with open(review_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "utterance", "start", "end", "duration", "text", "sim", "keep"])
            for idx, name in enumerate(passed):
                m = utt_meta.get(name, {})
                t = transcript.get(name, {})
                txt = (t.get("text") or "").strip() or nonverbal_tag
                w.writerow([idx, name, m.get("start"), m.get("end"),
                            m.get("duration"), txt, sims.get(name, ""), "true"])

        # review.wav: passed utterance 文件 + 段间 0.5s 静音, ffmpeg concat
        review_wav = ctx.vdir / "review.wav"
        with tempfile.TemporaryDirectory(prefix="review_") as _tmp:
            from pathlib import Path
            tmp = Path(_tmp)
            silence = tmp / "silence.wav"
            subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                            f"anullsrc=channel_layout=mono:sample_rate={sr}",
                            "-t", "0.5", "-ar", str(sr), "-ac", "1",
                            "-c:a", "pcm_s16le", str(silence)], capture_output=True)
            list_file = tmp / "list.txt"
            with open(list_file, "w", encoding="utf-8") as f:
                for i, name in enumerate(passed):
                    if i > 0:
                        f.write(f"file '{silence.as_posix()}'\n")
                    f.write(f"file '{(utt_dir / name).as_posix()}'\n")
            subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                            "-i", str(list_file), "-c:a", "pcm_s16le", str(review_wav)],
                           capture_output=True)
        return {"segments": len(passed)}
```

注意:保留原 `_export_wav_csv` / `_export_audacity` 方法不动(diarize 模式用)。

- [ ] **Step 2: 语法检查 + 验证**

```bash
$PY -m py_compile scripts/pipeline/stages/s4b_review.py && echo OK
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config, get_project_root
from pipeline.engine import PipelineContext
from pipeline.stages.s4b_review import S4bReview
config = load_config(); root = get_project_root(config)
ctx = PipelineContext(video_name="01", vdir=root/"work"/"01", out_dir=root/"output"/"01",
                      config=config, root=root)
r = S4bReview().run(ctx)
print(r.ok, r.message)
PY
head -5 work/01/review.csv
```
Expected: review.csv 列含 utterance/text/sim, review.wav 生成。

- [ ] **Step 3: Commit**

```bash
git add scripts/pipeline/stages/s4b_review.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: s4b slice 模式用 passed utterance concat 生成 review"
```

---

## Task 7: 小改 s5 切片源(slice 模式用 passed utterances)

**Files:**
- Modify: `scripts/pipeline/stages/s5_slice.py`

slice 模式下 s5 不再从 vocals.wav 重切,而是直接复制 passed utterances 到 output clips + 生成 manifest。

- [ ] **Step 1: 加 slice 模式分支**

`s5_slice.py` 的 `run` 开头加判断:

```python
    def run(self, ctx: PipelineContext) -> StageResult:
        from utils import ensure_dir, read_json, write_json
        ts_data = read_json(ctx.vdir / "target_segments.json")
        mode = ts_data.get("mode", "diarize")
        if mode == "slice":
            return self._run_slice_mode(ctx, ts_data)
        # ... 原 run 逻辑(diarize 模式)保持不变 ...
```

加 `_run_slice_mode` 方法:

```python
    def _run_slice_mode(self, ctx: PipelineContext, ts_data: dict) -> StageResult:
        """slice 模式: passed utterances 直接用作 clips + manifest。"""
        import json, shutil
        from utils import ensure_dir, read_json
        passed = ts_data.get("passed", [])
        utt_meta = {u["name"]: u for u in read_json(ctx.vdir / "utterances.json")}
        transcript = {s["name"]: s for s in read_json(ctx.vdir / "transcript.json")}
        utt_dir = ctx.vdir / "utterances"

        out_dir = ensure_dir(ctx.out_dir)
        clips_dir = ensure_dir(out_dir / "clips")
        min_dur = ctx.config["output"]["min_duration"]
        max_dur = ctx.config["output"]["max_duration"]
        nonverbal_tag = ctx.config["output"].get("nonverbal_tag", "[non-verbal]")

        manifest = []
        kept, skip_short, skip_long = 0, 0, 0
        for name in passed:
            m = utt_meta.get(name)
            if not m:
                continue
            dur = m.get("duration", 0)
            if dur < min_dur:
                skip_short += 1; continue
            if dur > max_dur:
                skip_long += 1; continue
            src = utt_dir / name
            if not src.exists():
                continue
            dst = clips_dir / name
            if not dst.exists():
                shutil.copy2(src, dst)
            t = transcript.get(name, {})
            txt = (t.get("text") or "").strip()
            is_nv = not txt
            if is_nv:
                txt = nonverbal_tag
            manifest.append({
                "audio": f"clips/{name}", "clip": name,
                "text": txt, "duration": round(dur, 2),
                "type": "nonverbal" if is_nv else "speech",
            })
            kept += 1

        manifest_path = out_dir / "manifest.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as f:
            for item in manifest:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return StageResult(
            ok=True, artifacts=[manifest_path],
            message=f"保留 {kept}/{len(passed)} utterance (短{skip_short} 长{skip_long}), slice模式",
        )
```

- [ ] **Step 2: 语法检查 + 验证**

```bash
$PY -m py_compile scripts/pipeline/stages/s5_slice.py && echo OK
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config, get_project_root
from pipeline.engine import PipelineContext
from pipeline.stages.s5_slice import S5Slice
config = load_config(); root = get_project_root(config)
ctx = PipelineContext(video_name="01", vdir=root/"work"/"01", out_dir=root/"output"/"01",
                      config=config, root=root)
r = S5Slice().run(ctx)
print(r.ok, r.message)
PY
head -2 output/01/manifest.jsonl
ls output/01/clips | head
```
Expected: manifest.jsonl 生成, clips 复制自 passed utterances, clip 字段=name。

- [ ] **Step 3: Commit**

```bash
git add scripts/pipeline/stages/s5_slice.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: s5 slice 模式用 passed utterances 作 clips"
```

---

## Task 8: engine 按 pipeline.mode 装配

**Files:**
- Modify: `scripts/pipeline/engine.py`

mode=slice: 装配 s1d + 新 s2/s4_cam_filter, 不装配 s3。mode=diarize: 原样(s2/s3/s4_match)。

- [ ] **Step 1: 改 build_default_engine**

`scripts/pipeline/engine.py` 的 `build_default_engine`:

```python
def build_default_engine(config: dict, root: Path) -> PipelineEngine:
    """公共工厂: 按 config.pipeline.mode 装配流水线。

    mode=slice(默认): s1→s1b→s1c→s1d→s2→s4(cam)→s4b→s5→s6→s7→s8
    mode=diarize(回退): s1→s1b→s1c→s2→s3→s4(match)→s4b→s5→s6→s7→s8
    """
    mode = config.get("pipeline", {}).get("mode", "slice")

    from pipeline.stages.s1_extract import S1Extract
    from pipeline.stages.s1b_separate import S1bSeparate
    from pipeline.stages.s1c_denoise import S1cDenoise
    from pipeline.stages.s4b_review import S4bReview
    from pipeline.stages.s5_slice import S5Slice
    from pipeline.stages.s6_loudness import S6Loudness
    from pipeline.stages.s7_export import S7Export
    from pipeline.stages.s8_validate import S8Validate

    common_tail = [S4bReview(), S5Slice(), S6Loudness(), S7Export(), S8Validate()]

    if mode == "diarize":
        from pipeline.stages.s2_sensevoice import S2SenseVoice
        from pipeline.stages.s2_transcribe import S2Whisper
        from pipeline.stages.s3_diarize import S3Diarize
        from pipeline.stages.s4_match import S4Match
        asr_engine = config.get("asr", {}).get("engine", "sensevoice")
        asr_stage = S2Whisper() if asr_engine == "whisper" else S2SenseVoice()
        stages = [S1Extract(), S1bSeparate(), S1cDenoise(),
                  asr_stage, S3Diarize(), S4Match()] + common_tail
    else:  # slice
        from pipeline.stages.s1d_slice import S1dSlice
        from pipeline.stages.s2_sensevoice import S2SenseVoice
        from pipeline.stages.s4_cam_filter import S4CamFilter
        stages = [S1Extract(), S1bSeparate(), S1cDenoise(), S1dSlice(),
                  S2SenseVoice(), S4CamFilter()] + common_tail
    return PipelineEngine(stages, config, root)
```

- [ ] **Step 2: 语法检查 + 验证两模式装配**

```bash
$PY -m py_compile scripts/pipeline/engine.py && echo OK
$PY - <<'PY'
import sys; sys.path.insert(0, "scripts")
from utils import load_config, get_project_root
from pipeline.engine import build_default_engine
config = load_config(); root = get_project_root(config)
for mode in ["slice", "diarize"]:
    config.pipeline.mode = mode
    eng = build_default_engine(config, root)
    print(mode, "->", [s.name for s in eng.stages])
PY
```
Expected: slice 模式含 s1d + s4(无 s3); diarize 模式含 s3 + s4(无 s1d)。

- [ ] **Step 3: Commit**

```bash
git add scripts/pipeline/engine.py
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: engine 按 pipeline.mode 装配(slice/diarize 可切换)"
```

---

## Task 9: 全流程验证 + 文档更新

- [ ] **Step 1: 清产物重跑 slice 模式全流程到审核卡点**

```bash
cd /data/github/audio-cx
# 清 s1d 之后的产物, 保留 vocals.wav(避免重跑 demucs/df)
rm -rf work/01/utterances work/01/utterances.json work/01/utterances_done.flag
rm -f work/01/transcript.json work/01/target_segments.json work/01/review.* work/01/review.done
rm -rf output/01
$PY scripts/cli.py process -v 01
# 预期: s1d→s2→s4→s4b 跑完, 停在 s5 审核(无 review.done)
$PY scripts/cli.py status
```

- [ ] **Step 2: 人工抽检质量**

```bash
# 听 review.wav: 应只含目标说话人(CAM++ 筛过)
# 看 review.csv: text 列应比旧版通顺(短段转录), sim 列有值
head -10 work/01/review.csv
# 对比转写质量: 抽一个 utterance, 听原文 vs csv text
ls work/01/utterances | head -3
```

- [ ] **Step 3: 跑完剩余(s5-s8)验证导出**

```bash
echo "reviewed=$(date -Iseconds)" > work/01/review.done
$PY scripts/cli.py process -v 01
$PY scripts/cli.py status   # 应 11/11(或对应 slice 模式阶段数)
ls output/01/datasets/qwen/clips | head
cat output/01/loudness_done.flag
```

- [ ] **Step 4: 更新 AGENTS.md / OPTIMIZATION_PLAN 记录新架构**

在 `OPTIMIZATION_PLAN.md` 末尾加一节记录 slice 架构 + pipeline.mode 开关 + 可回退说明。更新 AGENTS.md 的流水线图(§0 架构行)。

- [ ] **Step 5: Commit**

```bash
git add -A
git -c user.name=audio-cx-dev -c user.email=dev@local commit -m "feat: 静音切片架构重构完成 + 文档更新

- 新增 s1d(静音切片) + s4_cam_filter(CAM++ 筛选)
- s2 改批量逐 utterance 转录; s4b/s5 适配 slice 模式
- engine 按 pipeline.mode(slice|diarize)装配, 可回退 pyannote
- 验证 video 01: 转写质量提升 + 目标段纯净"
```

---

## 自审记录(plan 写完后自查)

- **Spec 覆盖**: §1动机✓ §2决策✓ §3架构(Task8 engine)✓ §4阶段细节(Task2/4/5/6/7)✓ §5 config(Task3)✓ §6 回退(Task8 mode + 旧代码保留)✓ §7 依赖(Task5 cam++下载)✓ §8 验证(Task9)✓
- **类型一致**: utterance name 作主键(s1d 产 name → s2 transcript name → s4 passed name → s4b/s5 按 name join)✓; target_segments.json 的 `mode` 字段是 s4b/s5 判断 slice 的依据 ✓
- **回退完整**: mode=diarize 时 s2 走 `_run_diarize_mode`(原逻辑), s3 装配, s4 用 s4_match —— 全部旧代码保留 ✓
