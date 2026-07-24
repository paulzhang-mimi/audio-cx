# 设计:静音切片架构重构(借鉴 audio-preprocess)

> 日期: 2026-07-24。状态: 已批准(待写实施计划)。
> 最高优先级:**得到高质量音频素材**(目标说话人纯净语音 + 准确转写)。

---

## 1. 背景与动机

当前 audio-cx 流水线转写质量差、目标段混入他人语音,根因(已逐层取证定位):

1. **转写在长音频上做**:s2 把整段 vocals.wav 按 **120s 硬切**喂给 SenseVoiceSmall。SenseVoice 是短语音模型,120s 块超出舒适区 → 注意力退化、漏识、后段乱码。对照实验:同段音频 120s 块产 38 字(后半乱码),30s 块产 97 字(通顺),**字数差 2.5 倍**。
2. **选段依赖时间戳对齐**:s4 用 transcript 句子边界 × diarization segment 算 overlap 选段。SenseVoice 给的是 120s 块级时间戳(非句子级),导致整块入选 → 混入同块里其他说话人(实测某段 SPEAKER_02 占 62%、SPEAKER_10 占 19%、SPEAKER_18 占 18%)。

上一轮已用 diarization segment 边界修了**音频纯净度**(99.9% 目标),但**文本仍是块级乱码**(转写本身错了)。

参考 `audio-preprocess`(fish-audio 官方预处理工具),它用"先静音切片成短段 → 逐段转录 → 切片级声纹筛选"的架构,根治了这两类问题。

## 2. 核心决策(用户已确认)

| 决策 | 选择 | 理由 |
|---|---|---|
| 流水线顺序 | 完全采 audio-preprocess 前端:先静音切片,再逐段转录+筛选 | 转录在短段上做,质量有保证 |
| 输出目标 | 采前端,保留 TTS 导出后端(s5-s8) | 不丢弃已有工作;audio-preprocess 只产 .lab+train.list,我们需要 manifest+Qwen/Fish 数据集 |
| 说话人筛选 | CAM++ 切片级声纹筛选(funasr) | 切片级判定,不依赖时间戳对齐;混合多人切片声纹被稀释自然丢弃 |
| 静音切片器 | 移植 OpenVPI slicer2(audio-preprocess 同款) | 已验证、参数清晰、产自然语音段 |
| review 形式 | (b) 仍拼接 review.wav 连续试听 + csv 清单 | 保留连续试听体验,数据源改为通过的 utterance 文件 concat |

## 3. 新流水线架构

```
旧: s1→s1b→s1c→s2(120s整段转录)→s3(pyannote)→s4(resemblyzer选段)→s4b→s5→s6→s7→s8
新: s1→s1b→s1c→【s1d:静音切片】→【s2:逐段转录】→【s4:CAM++筛选】→s4b→s5→s6→s7→s8
                                ✅短段转录    ✅切片级筛选
                          (s3 不装配,代码保留可回退)
```

| 阶段 | 变化 | 说明 |
|---|---|---|
| s1/s1b/s1c | 不变 | 抽音轨→去伴奏→去噪(已修好) |
| **s1d(新)** | 新增 | OpenVPI slicer2 按静音切 5~30s → `work/<v>/utterances/*.wav` + `utterances.json` |
| **s2** | 大改 | 逐个 utterance 短段转录(不再 120s 硬切);加 hotword;时间戳取自切片偏移 |
| **s3** | 不装配(保留代码) | pyannote 不再调用;文件保留以便回退("效果不好改回 pyannote") |
| **s4** | 大改 | CAM++ 每个切片提声纹→与参考比 cosine→阈值过滤;产物=通过的 utterance 列表 |
| **s4b** | 小改 | review.wav 改用"通过的 utterance 文件 concat"(而非从 vocals.wav 重切) |
| s5 | 小改 | 切片源=已筛选 utterances(不再重切) |
| s6/s7/s8 | 不变 | 响度/导出/质量校验(阶段2/6/7 工作保留) |

**utterance 是统一主键**:s1d 切的每个短 wav 文件名贯穿 s2/s4/s4b/s5——与阶段2"manifest 用 clip 文件 join"一致,天然对齐,无时间戳坑。

## 4. 阶段细节

### s1d — 静音切片(新增)
- **输入**: `work/<v>/vocals.wav`(去噪后)
- **实现**: 移植 `audio-preprocess/fish_audio_preprocess/utils/slice_audio_v2.py`(OpenVPI slicer2,基于 librosa RMS 检测静音)
- **参数(config `slice` 段)**: `min_duration=5, max_duration=30, min_silence=0.3, top_db=-40, hop_length=10, max_silence_kept=0.5, merge_short=true`
- **产物**:
  - `work/<v>/utterances/<video>_NNNNNN.wav`(16kHz mono,与流水线规格一致)
  - `work/<v>/utterances.json`:`[{name, start, end}, ...]`(start/end = 在原 vocals.wav 的秒偏移)
- **断点续传**: `utterances_done.flag`
- **order**: 1.8(s1c=1.7 之后,s2=2.0 之前)

### s2 — 逐段转录(大改)
- **输入**: `utterances/*.wav`(每个 <30s)
- **模型**: SenseVoiceSmall(不变)
- **逻辑**: **批量转录**(funasr generate 支持一次传多个文件)。对 utterances 分批 `model.generate(input=[wav列表], batch_size_s=300, language=zh, use_itn=True, hotword=PROMPT["zh"])`。hotword=一段标准中文作上下文提示(参考 audio-preprocess `PROMPT["zh"]`)。`batch_size_s=300` 控制每批总音频秒数,自动凑批。
- **产物**: `work/<v>/transcript.json`:`[{name, start, end, text, emotion, audio_events, language}, ...]`。每条对应一个 utterance,name=utterance 文件名,start/end 取自 `utterances.json`(准)
- **断点续传**: transcript.json 存在即跳过
- **批量 vs 逐段**: 用批量——48min 音频约 100-300 段,逐段逐个 generate 往返开销大;批量一次喂多文件由 funasr 内部并行,快很多。注意 generate 批量返回的顺序与输入一致(按 name 对齐)。

### s4 — CAM++ 切片级筛选(大改)
- **输入**: `utterances/*.wav` + `reference_voice.wav`
- **模型**: funasr `AutoModel(model="cam++")`(192 维声纹)
- **逻辑**:
  1. 提参考声纹(单例缓存,带 mtime/size 失效,复用现有 `_get_ref_embedding` 思路)
  2. 对每个 utterance 提声纹 → 与参考 cosine 相似度
  3. ≥ 阈值保留(默认 `matching.cam_threshold=0.6`,config 可调)
- **产物**: `work/<v>/target_segments.json`:`{target_count, threshold, passed: [utterance name list]}`
- **断点续传**: target_segments.json 存在即跳过

### s4b — review 导出(小改)
- **输入**: target_segments.json(passed 列表)
- **review.wav**: 把 passed 的 utterance 文件用 ffmpeg concat 拼接(段间插 0.5s 静音,复用现有 GAP_SECONDS)。不再从 vocals.wav 按时间重切。
- **review.csv**: `idx, utterance(name), start, end, duration, text, sim, keep`。text 从 transcript.json 按 name join,sim 从 s4 算的相似度。
- audacity 模式保持/降级(主要走 wav_csv)

### s5 — 切片(小改)
- 切片源=passed utterances(直接用,而非从 vocals.wav 按 start/end 切)
- manifest.jsonl 仍按 name 生成(阶段2 的 clip 字段对齐天然成立)

## 5. config 新增段

```yaml
slice:                          # s1d 静音切片(移植 OpenVPI slicer2)
  min_duration: 5.0
  max_duration: 30.0
  min_silence: 0.3
  top_db: -40
  merge_short: true

matching:                       # s4 已有,新增 cam 相关
  cam_model: "cam++"            # funasr 声纹模型
  cam_threshold: 0.6            # 切片级声纹筛选阈值(参考 audio-preprocess)
  # 既有字段保留(min_similarity / ref_segment_seconds 等)

asr:                            # s2 已有,新增 hotword
  hotword_zh: "人间灯火倒映湖中,她的渴望让静水泛起涟漪。若代价只是孤独,那就让这份愿望肆意流淌。"
```

## 6. 可回退策略("效果不好改回 pyannote")

- **s3 (pyannote) 文件不删**:`scripts/pipeline/stages/s3_diarize.py` 保留。
- **engine 装配是开关点**:config 加 `pipeline.mode: "slice"|"diarize"`(默认 slice)。
  - mode=slice:装配 s1d + 新 s2/s4,不装配 s3
  - mode=diarize:装配旧 s2(120s)/s3/s4(diarization 版),不装配 s1d(=回退到当前行为)
- **旧 s2/s4 代码保留**:重构时把 diarization 版逻辑保留(可放 `s2_diarize.py` / `s4_diarize.py` 或 legacy 函数),mode=diarize 时用。
- 回退=改 config 的 mode,代码不动。

## 7. 依赖

- **新增模型**: `cam++`(funasr,从 ModelScope 下,约几十 MB)。`fsmn-vad`/`ct-punc` 不需要。
- **无新 Python 依赖**: librosa 已装(s8 用),funasr 已装。
- 离线约束(AGENTS.md): cam++ 模型需提前下到 models/ 或走 MODELSCOPE_CACHE(参考 s2 本地模型修复的处理方式)。

## 8. 验证计划

每阶段改完在 video 01 真实音频上验证(AGENTS.md:不写 pytest,靠真实音频):
1. s1d: 切出 N 段,检查时长分布(5-30s)、utterances.json 的 start/end 与音频对齐
2. s2: 抽几个 utterance,听原文对照转写文本(应明显好于旧版乱码)
3. s4: passed 段数合理;随机抽听几个 passed utterance 确认是目标说话人
4. 全流程: review.wav 只含目标说话人;manifest/datasets 产出正常;s8 质量报告无异常
