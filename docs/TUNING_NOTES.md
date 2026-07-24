# 调参与踩坑笔记(给未来的自己 / 新会话)

> 这份文档记录了 audio-cx 流水线**为什么是现在这样**——每个关键参数的取值、调参经验、踩过的坑、以及被否决的方案。读完就能接手,不用重头探索。
> 维护者备忘:改了参数/遇到新坑,往这里补。日期标注方便追溯。
> 最后更新: 2026-07-24(对应 git tag v0.1.0)

---

## 0. 流水线全景(当前架构, diarize 模式)

```
视频 → s1抽音轨 → s1b去伴奏(Demucs) → s1c去噪(DeepFilterNet)
     → s2转写(SenseVoice) → s3说话人分离(pyannote)
     → s4声纹比对锁定目标(Resemblyzer) + 短段逐段转写
     → s4b导出审核文件 → [人工审核] → s5切片 → s6响度 → s7导出 → s8质量校验
```

**调用**:`$PY scripts/cli.py process -v 01`(`$PY`=`/root/miniconda3/envs/audio_extract/bin/python`)
**项目根**:`/data/github/audio-cx`(WSL Ubuntu)
**断点续传**:每阶段产物落盘即完成,重跑自动跳过已完成阶段;`--force-stage N` 可强制从某阶段重跑。

---

## 1. 关键参数 & 调参经验 ⭐(最重要,容易忘)

### 1.1 matching.merge_max_gap(s4 合并碎片)—— 调过,影响大
- **当前值: 1.5**(秒)。相邻同人片段间隔 ≤ 此值才合并。
- **默认曾是 0.5**,导致 pyannote 把一句话切碎后没合并 → review.wav 听起来"句子被截断/吞音"。
- **调参实验(video 01, SPEAKER_02)**:

  | merge_max_gap | 段数 | 总时长 | 中位时长 | 效果 |
  |---|---|---|---|---|
  | 0.5(旧) | 136 | 280s | 1.6s | 碎,句中断裂 |
  | 1.0 | 91 | 313s | 2.4s | 偏保守 |
  | **1.5(现)** | **72** | **336s** | **3.7s** | 完整自然句 ✅ |
  | 2.0 | 67 | 345s | 4.5s | 略激进,可能跨句 |

- **怎么选**:看目标说话人在视频里的说话风格。语速快/停顿短 → 1.0;正常对话 → 1.5;慢节奏 → 可试 2.0。**调完重跑 `cli.py match 01` + `review 01` 听 review.wav 验证**。
- **上限保护**:`merge_max_duration=15.0` 防合并后过长。

### 1.2 matching.min_similarity(s4 锁定阈值)
- **当前值: 0.7**。参考声纹 vs 各说话人 cosine,最高者 ≥ 此值才锁定。
- 调低(0.5)→ 更容易锁定但可能误锁;调高(0.8)→ 严格但可能找不到。
- **video 01 实测**:SPEAKER_02 sim=0.8893(远超 0.7,锁定稳)。

### 1.3 output.min_duration / max_duration(s5 切片时长过滤)
- **当前: 0.3 / 30.0**。短于 0.3s 丢(情绪声如"嗯/啊"保留),长于 30s 丢(大段独白)。
- TTS 训练数据经验:单句 3-15s 最佳。太短学不到韵律,太长显存爆。

### 1.4 loudness.target_lufs(s6 响度归一化)
- **当前: -18.0** LUFS。**顺序铁律:先 loudness 归一化,再限 peak**(反过来会削波)。
- 参考:广播 -23,流媒体 -14,语音/TTS 训练常用 -18。

### 1.5 s4 短段逐段转写(不是 config,是代码逻辑)
- **关键改动**:s4 merge 选段后,对每段切短音频用 SenseVoice 单独转写(不是用 s2 的 120s 块级 transcript)。
- **为什么**:s2 把整段 vocals.wav 按 120s 硬切喂 SenseVoice,长音频退化 → 块级时间戳 + 漏识 + 后段乱码。s4 若用这个 transcript 赋文本,会①文本和音频对不上 ②同块多段拿同句导致 54% 重复。
- **验证**:短段单独转写,重复 54%→8%,文本准确对应每段音频。
- **热词**:`asr.hotword_zh` 一段标准中文作上下文提示,提准(参考 audio-preprocess)。

---

## 2. 踩过的坑(环境 + 依赖)

### 2.1 DeepFilterNet(s1c)与 torchaudio 2.11 不兼容 ⚠️
- **现象**:`import df` 报 ModuleNotFoundError: No module named 'torchaudio.backend'。
- **根因**:deepfilterlib 0.5.6 写死 `from torchaudio.backend.common import AudioMetaData`,但 torchaudio 2.11 删了该模块。
- **解法**(已实现于 s1c_denoise.py):
  1. import df 前注入 shim(空类 AudioMetaData)
  2. `init_df(model_base_dir=<本地路径>)` 不走 GitHub 下载(国内超时)
  3. **不要调 `df_state.to(device)`**(DF 是 libdf Rust 对象不是 tensor)
  4. 音频保持 CPU(`df.analysis(audio.numpy())` 要 CPU)
  5. **分块 enhance**(60s/块,交叉淡入淡出)——整段会 CUDA OOM(48min 需 16GB,RTX4070 仅 12GB)
- **df 模型位置**:`models/DeepFilterNet3_extracted/DeepFilterNet3/`(zip 用户手动提供后解压)。

### 2.2 SenseVoice(s2)长音频退化 ⚠️
- **现象**:120s 块只转出 18-27 字(正常应 3-5 字/秒),后半段乱码。
- **根因**:SenseVoice 是短语音模型,120s 超出舒适区,注意力退化。
- **对照实验**(同段音频):120s 块 38 字(乱) vs 30s 块 97 字(通顺),字数差 2.5 倍。
- **当前处理**:s2 仍 120s 硬切(它的 transcript 只供 s4 锁定参考),**真正的转写在 s4 短段逐段做**(见 1.5)。如果将来要 s2 本身产出准确文本,需改短段(参考已回退的 slice 架构思路)。

### 2.3 s2 模型路径错配
- **现象**:funasr 忽略本地缓存,回 ModelScope 重下 model.pt 超时卡死。
- **解法**:s2 get_model 优先传本地目录路径给 `AutoModel(model=本地路径)`,不传 ModelScope id。本地缓存在 `models/funasr/hub/models/iic/SenseVoiceSmall/`。

### 2.4 pyannote 把一句话切碎
- **现象**:SPEAKER_02 的 4.6min 被切成 189 段(77 段<1s)。
- **影响**:直接用会句中断裂(见 1.1)。
- **解法**:`merge_max_gap=1.5` 合并(1.1)。

### 2.5 SenseVoice vs faster-whisper-large-v3 转写对比(已做过)
- **结论**:**短段下两者持平,SenseVoice 略优**(无 whisper 的广告水印幻觉,如"请不吝点赞订阅转发")。
- **所以保留 SenseVoice**,不换 whisper。whisper-large-v3 的长音频优势用不上(我们走短段)。
- 对比脚本曾在 `scripts/compare_transcribe.py`(已删,需要可重写)。

---

## 3. 被否决的方案(避免重复踩坑)

### 3.1 "静音切片 + CAM++ 筛选"架构(slice 模式)—— 试过,回退了
- **思路**:借鉴 audio-preprocess,先静音切 5-30s 短段 → 逐段转写 → CAM++ 切片级声纹筛选。
- **结果**:转写质量好(短段),但 **CAM++ 筛选在 video 01 上只通过 23/71 段,review 整体质量不如 pyannote 版**(用户反馈)。回退。
- **教训**:CAM++ 切片级筛选阈值 0.6 偏严,且混合多人切片声纹被稀释可能误判。pyannote + Resemblyzer 在这个视频上更稳。
- **代码保留**:`feat/silence-slice-refactor` 分支(s1d_slice / s4_cam_filter / slice_silence)。要再看:`git checkout feat/silence-slice-refactor`。设计文档在 git 历史(`git show 26dc491`)。
- **可借鉴的部分**:slice 架构里的"短段转写"逻辑是对的,当前 s4 的短段逐段转写(1.5)就是从这里提炼的最小版。

### 3.2 单纯调 s4 的 min_overlap_ratio —— 治标不治本
- 提高重叠阈值能减少混入,但会丢大量有效段。不如改用 diarization 边界(已做)。

---

## 4. 人工审核卡点(s5 前的 [待审核])

- s4b 导出 `work/<video>/review.wav`(目标段拼接试听)+ `review.csv`(清单)。
- **审核流程**:
  1. 听 `review.wav` 确认只含目标说话人
  2. 编辑 `review.csv`:改 `keep=false` 剔除坏段,或改 `text` 修正转写
  3. `echo "reviewed=$(date -Iseconds)" > work/<video>/review.done`
  4. `$PY scripts/cli.py process -v <video>` 继续跑 s5-s8
- **review.csv 列**:idx, start, end, duration, text, keep。text 现在准确(短段转写),但极少数(<10%)可能重复或需手修。
- **跳过审核开关**:`config review.required: false` → pipeline 不在 s5 前阻塞,直接跑通 s5-s8(s5 用原始 target_segments 全切,不做 keep 过滤)。默认 `true`(需审核)。批量处理或信任 s4 锁定结果时用 false。

---

## 5. 数据质量校验指标(s8)

- `output/<video>/quality_report.json` + `quality.csv`
- 检查项:silence(静音)、clipping(削波)、text_too_slow/fast(字/秒异常,转写可能错)、duplicate(重复片段)、manifest_missing(应=0)。
- **已知**:`text_too_slow` 偶有报警——SenseVoice 时间戳是估算的,字/秒比率不一定准,不一定是真错(听音频判断)。

---

## 6. 快速复跑命令速查

```bash
# 完整流程(断点续传, 跳过已完成)
$PY scripts/cli.py process -v 01

# 单阶段重跑(改了参数后验证)
$PY scripts/cli.py match 01      # s4 重选段+转写
$PY scripts/cli.py review 01     # s4b 重生成 review
$PY scripts/cli.py slice 01      # s5+s6
$PY scripts/cli.py export 01 -m qwen   # s7 单模型导出
$PY scripts/cli.py status        # 看进度

# 强制从某阶段重跑(清产物)
rm work/01/target_segments.json   # 强制 s4 重跑
rm work/01/transcript.json        # 强制 s2 重跑
rm -rf output/01                  # 强制 s5+ 全重跑

# 改了 merge_max_gap 后的验证闭环
# 1. 改 config.yaml 的 matching.merge_max_gap
# 2. rm work/01/target_segments.json work/01/review.*
# 3. $PY scripts/cli.py match 01 && $PY scripts/cli.py review 01
# 4. 听 work/01/review.wav 确认截断是否缓解
```

---

## 7. 环境/依赖备忘

- **Python**: `/root/miniconda3/envs/audio_extract/bin/python`(conda env `audio_extract`,Python 3.13)
- **关键依赖**:torch/torchaudio 2.11(cu130)、funasr 1.3.14(SenseVoice + CAM++)、pyannote、resemblyzer、demucs、deepfilternet(+deepfilterlib,Rust 编译)、faster_whisper 1.2.1、librosa、pyloudnorm
- **Rust**:已装(rustc 1.75,apt),用于编译 deepfilterlib
- **强制离线**:`HF_HUB_OFFLINE=1`(utils.py 顶部设),模型从 ModelScope/本地
- **GPU**:RTX 4070 12GB(注意 s1c enhance 需分块防 OOM)
- **AGENTS.md 铁律**:不删用户文件、不写 pytest(靠真实音频验证)、中文路径用 `__file__`、断点续传
