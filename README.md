# audio-cx

**Extract a character's voice from video and turn it into TTS training data.**

audio-cx is an open-source pipeline that takes film or TV video, removes accompaniment, denoises the audio, transcribes speech with emotion detection, separates speakers, and locks onto a target character by voiceprint matching. The output is clean, reviewed audio-text pairs in Qwen3-TTS and Fish-Speech training formats, with a human review checkpoint and automatic quality checks for silence, clipping, and text anomalies.

It is built for the open speech ecosystem: Demucs for accompaniment removal, DeepFilterNet3 for denoising, SenseVoiceSmall for transcription and emotion, and pyannote for speaker diarization. Tuning notes and design decisions are documented in `docs/TUNING_NOTES.md`.

Licensed under the MIT License. See `LICENSE`.

---

从影视视频中提取**特定角色**的语音,自动去伴奏、去噪、转写(带情感检测)、分离说话人、声纹比对锁定目标角色,最终产出符合 **Qwen3-TTS** / **Fish-Speech** 训练格式的音文对数据。

> 📌 **调参/踩坑/决策记录见 [`docs/TUNING_NOTES.md`](docs/TUNING_NOTES.md)** —— 改参数前先看它,记录了每个参数为什么取这个值、试过哪些方案。当前版本对应 git tag `v0.1.0`。

## 流程概览

```
[视频]→抽音轨→去伴奏→去噪→转写→分离→锁定目标→[审核导出]→人工审核→切片→响度→导出训练集→质量校验
         s1    s1b    s1c  s2    s3     s4       s4b      (你)    s5    s6      s7        s8
[音频]→转码─→┘(从 s1b 开始)
```

- **输入**:视频文件(`--video`)或裸音频(`--audio`,自动转码,从 s1b 开始)
- **s4b 之后是人工卡点**——pipeline 停下等你审核
- **s7 导出**支持 Qwen3-TTS / Fish-Speech 格式(插件式,可扩展)
- **s8 质量校验**自动检测静音/削波/文本异常/重复片段

**目标角色**通过一段参考音频(`reference_voice.wav`)的声纹自动识别——不需要预先标注谁是谁。

### 关键设计点(详见 TUNING_NOTES)
- **s4 锁定 + 短段转写**:s4 用 pyannote 的 diarization segment 作边界(不混入他人),merge 合并切碎的短句,再对每段单独 SenseVoice 转写(不用 s2 的 120s 块级 transcript,避免文本重复/对不上)。
- **s1c 去噪**:DeepFilterNet3,已处理 torchaudio 2.11 兼容 + 分块 enhance 防 OOM。

## 环境

- **WSL2 Ubuntu** + conda 环境 `audio_extract`(Python 3.13,torch/torchaudio 2.11 CUDA,RTX 4070 12GB GPU)
- ffmpeg(系统已装)
- 模型:SenseVoiceSmall(ASR+情感) + pyannote community-1 + Demucs + DeepFilterNet3(均已下载到 `models/`)
- 可选:faster-whisper-large-v3(转写对比用,默认不用)

> 详细环境说明见 `AGENTS.md`;依赖版本/踩坑见 `docs/TUNING_NOTES.md` 第 2、7 节。

## 目录结构

```
音频项目/
├── input/                    输入视频(01.mp4, 02.mp4, ...)
├── reference_voice.wav       目标角色的参考音频样本
├── models/                   AI 模型(gitignore)
│   ├── funasr/               SenseVoiceSmall (ASR+情感)
│   ├── pyannote/             说话人分离
│   ├── faster-whisper-large-v3/  whisper(可选,对比用)
│   └── DeepFilterNet3_extracted/ DeepFilterNet3 去噪模型
├── scripts/                  全部代码
│   ├── cli.py                Typer CLI 入口(推荐)
│   ├── pipeline.py           旧接口(向后兼容)
│   ├── config.yaml           配置(在这里调参数)
│   ├── pipeline/             流水线架构
│   │   ├── engine.py         引擎 + build_default_engine 工厂
│   │   ├── stage.py          Stage 基类(skip_if/order 钩子)
│   │   ├── config_schema.py  config dataclass 校验
│   │   ├── logging_setup.py  统一 logging
│   │   └── stages/           各阶段实现(s1~s8)
│   ├── exporters/            模型导出器(qwen/fish,插件式)
│   ├── utils.py / slice_silence.py(预留) 等
├── docs/
│   └── TUNING_NOTES.md       ⭐ 调参/踩坑笔记(改参数前必看)
├── work/                     中间产物(每视频一个子目录,gitignore)
└── output/                   最终成品(TTS 训练数据,gitignore)
```

## 使用方法

### 新版 CLI(推荐)

```bash
PY=/root/miniconda3/envs/audio_extract/bin/python

# 查看进度
$PY scripts/cli.py status

# 全流程
$PY scripts/cli.py process -v 01

# 分步操作
$PY scripts/cli.py separate 01     # 抽音轨+去伴奏+去噪
$PY scripts/cli.py transcribe 01   # 转写+情感检测
$PY scripts/cli.py diarize 01      # 说话人分离
$PY scripts/cli.py match 01        # 声纹比对+锁定+短段转写
$PY scripts/cli.py review 01       # 导出审核文件
$PY scripts/cli.py slice 01        # 切片+响度
$PY scripts/cli.py export 01 -m qwen  # 导出训练集
$PY scripts/cli.py validate 01     # 质量校验
$PY scripts/cli.py clean 01 -s 5   # 清理产物
```

### 强制从某阶段重跑

```bash
$PY scripts/cli.py process -v 01 -f 4
# 阶段: 1=抽音轨 1.5=去伴奏 1.7=去噪 2=转写 3=分离 4=比对 4.5=审核导出 5=切片 6=响度 7=导出 8=校验
```

### 人工审核(重要)

pipeline 在 **s4b 导出审核文件后会停下**,等你人工确认。这是为了剔除声纹比对的误判、修正转写。

> **跳过审核**:`config.yaml` 设 `review.required: false`,pipeline 不阻塞,直接跑通 s5-s8(适合批量处理、或信任 s4 锁定结果时)。默认 `true`(需人工审核)。

支持两种审核格式(config: `review.format`,或命令行 `--format`):

#### 格式一:wav_csv(默认)— 拼接试听 + csv 清单

产出 `review.wav`(目标片段拼接,段间 0.5s 静音)+ `review.csv`。

1. **听** `work/<视频>/review.wav`
2. **编辑** `work/<视频>/review.csv`,每行一个片段:
   - 误判(不是目标角色)→ `keep` 列改 `false`
   - 转写错误 → 直接改 `text` 列

#### 格式二:audacity — 完整音频 + 标签文件

产出 `review_full.wav`(完整去伴奏人声,原时间轴)+ `review_audacity.txt`(Audacity 标签)。适合需要看着波形精细调整边界的场景。

#### 完成审核后(两种格式通用)

创建标记告诉 pipeline 审核完毕,然后重跑:
```bash
echo "reviewed=$(date -Iseconds)" > work/01/review.done
$PY scripts/cli.py process -v 01   # 从 s5 继续
```

> 跳过审核(不人工):直接创建 review.done,pipeline 按原始 target_segments 全切。

## 输出(TTS 训练数据)

```
output/01/
├── clips/                          s5 切的单句音频(纯人声,16kHz,已响度匹配)
├── manifest.jsonl                  通用清单(含 clip/text/duration/type 字段)
├── quality_report.json             s8 质量校验报告
├── quality.csv                     问题样本 CSV(可 Excel 筛选)
└── datasets/                       s7 按模型格式导出(自动重采样)
    ├── qwen/                       Qwen3-TTS 格式(24kHz)
    │   ├── clips/
    │   └── manifest.jsonl
    └── fish/                       Fish-Speech 格式(44.1kHz)
        └── SPK1/                   按说话人分目录(.wav + .lab)
```

**采样率:** 上游 s1-s6 统一 16kHz。s7 导出按各模型原生采样率重采样(Qwen 24kHz / Fish 44.1kHz)。

## 常用配置调整(edit `scripts/config.yaml`)

> 完整调参经验(为什么取这些值)见 `docs/TUNING_NOTES.md` 第 1 节。

| 参数 | 作用 | 当前值 | 备注 |
|------|------|------|------|
| `asr.engine` | ASR 引擎(sensevoice/whisper) | `sensevoice` | 短段下 SenseVoice ≈ whisper,且无幻觉,默认用它 |
| `asr.hotword_zh` | 中文热词上下文(提准) | 一段标准中文 | 参考 audio-preprocess |
| `demucs.enabled` | 是否去伴奏 | `true` | 关闭则 s2/s3 用原始 audio.wav |
| `denoise.enabled` | 是否去噪去混响 | `true` | DeepFilterNet3 |
| `matching.min_similarity` | 声纹比对锁定阈值 | `0.7` | 调低易误锁,调高可能找不到 |
| `matching.merge_adjacent` | 合并相邻同人短句 | `true` | pyannote 会切碎连续语音 |
| `matching.merge_max_gap` | 合并的最大间隔(秒) | **`1.5`** | ⭐ 调过:0.5 太严致句子截断;1.5 合并自然句(详见 TUNING_NOTES 1.1) |
| `matching.merge_max_duration` | 合并后总时长上限 | `15.0` | 防样本过长 |
| `output.min_duration` / `max_duration` | 切片时长过滤 | `0.3` / `30.0` | 太短丢情绪声,太长丢独白 |
| `loudness.target_lufs` | 目标响度 | `-18.0` | 语音标准(广播-23/流媒体-14) |
| `export.models` | 导出哪些格式 | `["qwen","fish"]` | |
| `review.required` | 是否需要人工审核 | `true` | `false`=跳过审核直通全流程(批量处理用) |
| `review.format` | 审核文件格式 | `wav_csv` | 或 `audacity` |

## 性能

RTX 4070 GPU 下,单条 48 分钟视频全流程约 **12-15 分钟**(去伴奏 ~3min 最耗时):
抽音轨 ~30s | 去伴奏 ~3min | 去噪 ~1min | 转写 ~3min | 分离 ~5min | 比对+短段转写 ~1min | 切片/响度/导出 ~1min

## 注意事项

- **改完 config 不会自动更新已处理视频**,需 `--force-stage` 或删对应产物重跑(详见 TUNING_NOTES 第 6 节命令速查)。
- **参考声纹缓存** `work/reference_embedding.npy`:换了 `reference_voice.wav` 后会自动失效重算(带 mtime/size 校验)。
- 模型文件(`models/`)、视频、work/output 产物不纳入 git。
- **不写 pytest**:正确性靠真实音频验证(AGENTS.md 铁律)。