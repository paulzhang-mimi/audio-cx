# 视频角色语音提取 → TTS 训练数据

从影视视频中提取**特定角色**的语音,自动去伴奏、去噪、转写(带情感检测)、分离说话人、声纹比对锁定目标角色,最终产出符合 **Qwen3-TTS** / **Fish-Speech** 训练格式的音文对数据。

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

## 环境

- **WSL2 Ubuntu** + conda 环境 `audio_extract`(Python 3.13,torch CUDA,RTX 4070 GPU)
- ffmpeg(系统已装)
- 模型:SenseVoiceSmall(ASR+情感检测) + pyannote community-1 + Demucs(均已下载到 `models/`)
- 可选:DeepFilterNet(去噪去混响,需 `pip install deepfilternet`)

> 详细环境说明见 `AGENTS.md`。

## 目录结构

```
音频项目/
├── 01.mp4, 02.mp4, ...      输入视频
├── reference_voice.wav       目标角色的参考音频样本
├── models/                   AI 模型
│   ├── funasr/               SenseVoiceSmall (ASR+情感)
│   └── pyannote/             说话人分离
├── scripts/                  全部代码
│   ├── cli.py                Typer CLI 入口(推荐)
│   ├── pipeline.py           旧接口(向后兼容)
│   ├── config.yaml           配置(在这里调参数)
│   ├── pipeline/             新架构
│   │   ├── engine.py         流水线引擎
│   │   ├── stage.py          Stage 基类
│   │   └── stages/           各阶段实现
│   │       ├── s1_extract.py     阶段1:抽音轨
│   │       ├── s1b_separate.py   阶段1.5:Demucs 去伴奏
│   │       ├── s1c_denoise.py    阶段1.7:DeepFilterNet 去噪
│   │       ├── s2_sensevoice.py  阶段2:SenseVoice 转写+情感
│   │       ├── s3_diarize.py     阶段3:说话人分离
│   │       ├── s4_match.py       阶段4:声纹比对
│   │       ├── s4b_review.py     阶段4b:审核导出
│   │       ├── s5_slice.py       阶段5:切片
│   │       ├── s6_loudness.py    阶段6:响度匹配
│   │       ├── s7_export.py      阶段7:导出训练集
│   │       └── s8_validate.py    阶段8:质量校验
│   ├── exporters/            模型导出器(插件式)
│   │   ├── base.py           BaseExporter 基类
│   │   ├── qwen.py           Qwen3-TTS 导出
│   │   └── fish.py           Fish-Speech 导出
│   └── utils.py              公共工具
├── work/                     中间产物(每视频一个子目录)
└── output/                   最终成品(TTS 训练数据)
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
$PY scripts/cli.py match 01        # 声纹比对
$PY scripts/cli.py review 01       # 导出审核文件
$PY scripts/cli.py slice 01        # 切片+响度
$PY scripts/cli.py export 01 -m qwen  # 导出训练集
$PY scripts/cli.py validate 01     # 质量校验
$PY scripts/cli.py clean 01 -s 5   # 清理产物
```

### 旧版 CLI(向后兼容,同之前用法)

```cmd
# WSL 下执行
wsl -d Ubuntu /root/miniconda3/envs/audio_extract/bin/python /mnt/c/.../scripts/pipeline.py --video 01
```

### 强制从某阶段重跑

```cmd
cli.py process -v 01 -f 4
# 阶段: 1=抽音轨 1.5=去伴奏 1.7=去噪 2=转写 3=分离 4=比对 4.5=审核导出 5=切片 6=响度 7=导出 8=校验
```

### 人工审核(重要)

pipeline 在 **s4b 导出审核文件后会停下**,等你人工确认。这是为了剔除声纹比对的误判。

支持两种审核格式(config: `review.format`,或命令行 `--format`):

#### 格式一:wav_csv(默认)— 拼接试听 + csv 清单

产出 `review.wav`(目标片段拼接,段间0.5秒静音)+ `review.csv`。

1. **听** `work/<视频>/review.wav`
2. **编辑** `work/<视频>/review.csv`,每行一个片段:
   - 误判(不是目标角色)→ `keep` 列改 `false`
   - 转写错误 → 直接改 `text` 列

#### 格式二:audacity — 完整音频 + 标签文件

产出 `review_full.wav`(完整去伴奏人声,原时间轴)+ `review_audacity.txt`(Audacity 标签)。

1. **Audacity 打开** `work/<视频>/review_full.wav`
2. **File > Import > Labels**,导入 `review_audacity.txt`(标签显示在原时间轴上)
3. **可视化编辑**:拖动标签边界修正、删错段(选中标签按删除)、改标签文字
4. **File > Export Other > Export Labels**,覆盖导出 `review_audacity.txt`

> Audacity 模式适合需要精细调整片段边界、或想看着波形判断的场景。

#### 完成审核后(两种格式通用)

创建标记告诉 pipeline 审核完毕:
```cmd
echo reviewed > "C:\Users\12459\ZCodeProject\音频项目\work\01\review.done"
```
重跑 pipeline,自动从 s5 继续(s5 优先读审核文件:review.csv > review_audacity.txt)。

> 跳过审核(不人工):直接创建 review.done,pipeline 按原始 target_segments 全切。

## 输出(TTS 训练数据)

```
output/01/
├── clips/                          s5 切的单句音频(纯人声,16kHz,已响度匹配)
├── manifest.jsonl                  通用清单(s5 生成,含 emotion/audio_events 字段)
├── quality_report.json             s8 质量校验报告
├── quality.csv                     问题样本 CSV(可 Excel 筛选)
└── datasets/                       s7 按模型格式导出(自动重采样)
    ├── qwen/                       Qwen3-TTS 格式(24kHz,模型原生)
    │   ├── clips/
    │   └── manifest.jsonl          {"audio":"clips/xx.wav","text":"...","type":"speech"}
    └── fish/                       Fish-Speech 格式(44.1kHz,模型原生)
        └── SPK1/                   按说话人分目录
            ├── 0000.wav            每句一个 wav
            ├── 0000.lab            同名 .lab(纯文本一行)
            └── ...
```

**采样率:** 上游识别(s1-s6)统一 16kHz(ASR/分离模型规格)。s7 导出时按各模型原生采样率重采样:Qwen3-TTS → 24kHz,Fish-Speech → 44.1kHz。无需手动调整。

**情感/事件标注:** s2(SenseVoice)自动检测情感(happy/sad/angry/neutral/...)和音频事件(speech/laughter/bgm/cough/...),写入 manifest。供后续 TTS 训练使用。

两种格式都从同一批 clip 生成,人工修正的文本(keep/text 编辑)会同时反映到两套。

## 常用配置调整(edit `scripts/config.yaml`)

| 参数 | 作用 | 默认 |
|------|------|------|
| `asr.engine` | ASR 引擎(sensevoice/whisper) | `sensevoice` |
| `demucs.enabled` | 是否去伴奏 | `true` |
| `denoise.enabled` | 是否去噪去混响(需 deepfilternet) | `true` |
| `output.mode` | `tts`(训练数据)/ `concat`(拼大文件试听) | `tts` |
| `output.min_duration` | 最短片段秒数(0.3 保留情绪声) | `0.3` |
| `output.trim_silence` | 裁掉片段首尾静音(whisper时间戳常含大段静音) | `true` |
| `matching.min_similarity` | 声纹比对阈值(目标角色锁定) | `0.7` |
| `matching.merge_adjacent` | 合并相邻同人短句(连续独白不切碎) | `true` |
| `matching.merge_max_gap` | 合并的最大间隔(秒) | `0.5` |
| `loudness.enabled` | 是否做响度匹配 | `true` |
| `loudness.target_lufs` | 目标响度(语音-18/广播-23/流媒体-14) | `-18.0` |
| `validate.enabled` | 是否做质量校验 | `true` |
| `export.models` | 导出哪些格式(`qwen`/`fish`,可多选) | `["qwen","fish"]` |
| `export.sample_rates` | 各模型目标采样率(自动重采样) | qwen:24000, fish:44100 |
| `review.format` | 审核文件格式(`wav_csv`/`audacity`) | `wav_csv` |

## 性能

RTX 4070 GPU 下,单条 49 分钟视频全流程约 **12 分钟**:
- 抽音轨 ~30秒 | 去伴奏 ~3分钟 | 去噪 ~1分钟 | 转写 ~3分钟 | 分离 ~5分钟 | 比对 ~1分钟 | 切片 ~1分钟

> 注:后台任务有 10 分钟限制,单条视频建议前台跑或用 `--video` 分批。

## 注意事项

- 改完 config 后,已处理的视频不会自动更新。需要 `--force-stage` 重跑对应阶段。
- 参考声纹缓存 `work/reference_embedding.npy` 换了参考音频后要删除重建。
- 模型文件(`models/`)和视频不纳入 git 版本控制。
- ASR 引擎切回 whisper: 改 `asr.engine: "whisper"`。——旧 whisper 模型(2.87GB)仍需保留在 `models/faster-whisper-large-v3/`。
