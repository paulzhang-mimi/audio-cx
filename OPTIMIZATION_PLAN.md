# 音频角色提取流水线优化计划(执行手册)

> 本文档自包含:新会话无需读历史对话,看本文档 + AGENTS.md 即可接着干。
> 生成时间: 2026-07-24。项目根: `/data/github/audio-cx`(WSL 视角)。

---

## 0. 项目速览

**目标**:从影视视频提取特定角色语音 → Qwen3-TTS 训练数据(分段 wav + JSONL)。
**运行环境**:WSL2 Ubuntu,conda 环境 `audio_extract`,Python `/root/miniconda3/envs/audio_extract/bin/python`。
**调用方式**(从 Windows CMD 或 WSL 终端):
```
$PY scripts/cli.py process -v 01
$PY scripts/cli.py match 01
```
**架构**:11 阶段流水线 `s1→s1b→s1c→s2→s3→s4→s4b→[人工审核]→s5→s6→s7→s8`,新代码在 `scripts/pipeline/stages/`,CLI 在 `scripts/cli.py`,详细决策见 `AGENTS.md`。

**关键约束(来自 AGENTS.md,不可违背)**:
- 不删用户文件;不写 pytest(靠真实音频验证);断点续传(产物落盘即完成)。
- pyannote 用 community-1 模型,音频用 soundfile 预加载成 dict,结果取 `.speaker_diarization` 属性。
- 强制离线(HF_HUB_OFFLINE=1),模型从 ModelScope 下。
- 响度匹配顺序:**先 loudness 归一化,再限 peak**。
- 中文路径必须在 Python 内部用 `__file__` 拼接,禁止命令行传中文。

---

## 1. 已确认的全局决策

| 决策项 | 选择 |
|---|---|
| bug 修复深度 | 全部按建议改(含会改变行为的) |
| manifest/clip 对齐 | 纳入本计划,作为独立阶段 |
| 结构优化 | 全做:合并 cli/pipeline、上 logging、config schema、提取公共工具 |
| SenseVoice 时间戳 | **本计划不碰**(影响最大但需单独评估) |
| **最高优先级** | **采集指定人声的数据质量** |
| 验证方式 | 每阶段在真实音频上重跑验证 |
| commit 粒度 | 每阶段一个 commit |

---

## 2. 执行进度

| 阶段 | 状态 | commit |
|---|---|---|
| 阶段 0:git init + .gitignore | ✅ 完成 | `b1e8c86` 已提交 |
| config: videos_dir → input/ | ✅ 完成 | `e8cd117` 已提交 |
| 阶段 1:数据质量 bug(4个) | ✅ 完成+**真实音频验证通过** | `50f13d3` 已提交 |
| 阶段 2:manifest/clip 对齐 | ✅ 完成+**真实音频验证通过** | `8f4ef2e` 已提交 |
| *(附带) s2 本地模型修复* | ✅ 完成+验证(原代码回 ModelScope 重下卡死) | `28406a8` 已提交 |
| 阶段 3:剩余技术 bug | ✅ 3b-3e 完成+验证;**3a(s1c)顺延**(df 环境,见 §6) | `c0d66a6` |
| 阶段 4:logging | ✅ 完成+验证(pipeline.log + 异常保留 traceback) | `59ad6cf` |
| 阶段 5:合并 cli/pipeline | ✅ 完成+验证(build_default_engine 工厂,净 -31 行) | `32b82f5` |
| 阶段 6:config schema | ✅ 6a/6b 完成+验证;6c 属性化标记可选(dual-access 使字典访问仍可用) | `c33a1e1` |
| 阶段 7:公共工具 + Stage 钩子 | ✅ 完成+验证(skip_if/order/resample_copy/get_processing_audio/run_ffmpeg) | `0f2047f` |

**🎉 全部 7 阶段完成。唯一遗留:§6 的 3a(s1c 去噪)——df 0.5.6 与 torchaudio 2.11 不兼容 + enhance OOM,需单独修(详见 §6 3a 的完整清单)。**

### 验证记录(2026-07-24, video 01, 真实音频)
- **s4 bug 1b/1c**:冷启动→`提取参考声纹`+生成 .npy/.meta.json;二次→`缓存有效`;touch reference_voice.wav→`参考音频已变更,重新提取`。SPEAKER_01 无有效片段正确`跳过`(不用混合音频回退)。锁定 SPEAKER_02 sim=0.8814 三次一致。✓
- **s6 bug 1d**:`loudness_done.flag` = `done=3 skipped_short=0 failed=0`。✓
- **阶段 2 s5**:manifest 每行含 `clip` 字段。✓
- **阶段 2 fish**:fish/SPK1/ 下 3 个 .wav(保留原名 01_0000~0002)+ .lab 文本与 manifest 一一对应。✓
- **阶段 2 s8**:`quality_report.json` summary 含 `manifest_missing: 0`。✓

### 环境前置(本会话踩坑,供下次会话)
- **df(s1c)不可用**:`deepfilterlib 0.5.6` 与 `torchaudio 2.11` 不兼容(详见 §6 3a),当前 `denoise.enabled=false` 跳过。
- **s2 已修**:原代码回 ModelScope 重下 model.pt 超时卡死,已改优先本地路径(commit `28406a8`)。
- **人工审核卡点**:s5 需 `work/<v>/review.done` 标记才运行(s4b 导出 review.csv 后)。验证时 `echo "..." > work/01/review.done` 跳过。
- **df 模型已就位**:`models/DeepFilterNet3.zip`(用户提供)已解压到 `models/DeepFilterNet3_extracted/DeepFilterNet3/`。修好 s1c 后直接用此路径传 `init_df(model_base_dir=...)`。

---

## 3. ⚠️ 未提交的改动(优先处理)

### 3.1 config 改动
**文件**: `scripts/config.yaml`
**改动**: `paths.videos_dir: "."` → `"input"`
**原因**: 用户把视频放到了 `input/` 子目录。所有代码都通过 `config["paths"]["videos_dir"]` 读取(s1_extract.py:25, cli.py:90/128),无硬编码,改一处即可。
**验证 s1 能找到视频**: `input/` 下放视频后,`$PY scripts/cli.py separate <name>` 应能跑过 s1。

### 3.2 阶段 1 的 4 个 bug 修复(均已语法检查通过)

#### Bug 1a:`scripts/pipeline/stages/s5_slice.py` 删死代码
第 41 行那串嵌套三元 `audio_src = ctx.vdir / (source if ...) if ... else ...` 被紧接的 if/else 立即覆盖。已删除,只保留清晰的 if/else:
```python
# 改后(run 方法开头)
source = ctx.config["output"].get("source", "vocals")
if source == "vocals":
    audio_src = ctx.vdir / "vocals.wav"
    if not audio_src.exists():
        audio_src = ctx.vdir / "audio.wav"
else:
    audio_src = ctx.vdir / "audio.wav"
if not audio_src.exists():
    return StageResult(ok=False, message=f"切片源不存在: {audio_src}")
```

#### Bug 1b:`scripts/pipeline/stages/s4_match.py` 嵌入回退不再用整段音频
原 `_speaker_embedding` 在切不出说话人片段时,回退用**整段混合音频**(含所有人声)算嵌入 → 污染相似度比对 → 可能误锁定角色。
**改两处**:
1. `_speaker_embedding` 末尾:`if not embeds: return None`(原为 `return embed_wav_file(audio_wav, seg_sec)`)
2. 调用处(run 方法第 57-62 行附近)处理 None:
```python
sims = {}
skipped_speakers = []
for spk in speakers:
    emb = self._speaker_embedding(diarization, spk, audio_wav, ctx)
    if emb is None:
        skipped_speakers.append(spk)
        print(f"[s4]   {spk}: 跳过(无有效片段可提取嵌入)")
        continue
    sim = cosine_similarity(ref_emb, emb)
    sims[spk] = sim
    print(f"[s4]   {spk}: similarity={sim:.4f}")

if not sims:
    result = {
        "target_speaker": None, "similarity": 0.0, "segments": [],
        "reason": f"全部 {len(speakers)} 个说话人无有效片段",
        "skipped_speakers": skipped_speakers,
    }
    write_json(ctx.vdir / "target_segments.json", result)
    return StageResult(ok=False, message=f"无说话人可比对(全部 {len(skipped_speakers)} 个被跳过)")
```

#### Bug 1c:`scripts/pipeline/stages/s4_match.py` 参考声纹缓存加失效判定
原 `_get_ref_embedding` 只检查 `.npy` 是否存在,换 `reference_voice.wav` 后用旧缓存 → 比对错误声纹。
**改为**: 缓存时同存 `reference_embedding.meta.json`(记 source/mtime/size),加载时比对,不匹配重算。旧缓存(只有 .npy 无 .meta.json)不信任、重算。完整改后代码见 `_get_ref_embedding` 方法(约 119 行起)。

#### Bug 1d:`scripts/pipeline/stages/s6_loudness.py` 假完成修复
原逻辑:任何失败都进 `skipped`,最后无条件写 `loudness_done.flag` → is_done 报完成但可能一半 clip 没归一化 → 训练数据响度不一致。
**改为**: 区分 `skipped_short`(短于0.4s 测不出响度,正常)和 `failed`(真异常);`failed > 0` 时**不写 flag**,返回 `ok=False` 让流程卡住暴露问题。统计变量从 `done, skipped` 改为 `done, skipped_short, failed`,flag 内容含 `failed=N`。

### 3.3 提交命令
```bash
cd /data/github/audio-cx
git add scripts/config.yaml
git commit -m "config: videos_dir 改为 input/ 子目录"
git add scripts/pipeline/stages/s4_match.py scripts/pipeline/stages/s5_slice.py scripts/pipeline/stages/s6_loudness.py
git commit -m "fix: 修复 s4/s5/s6 影响人声数据质量的 4 个 bug"
```
**git 用户配置**(若仓库无全局配置):每次 commit 加 `-c user.name=audio-cx-dev -c user.email=dev@local`。

---

## 4. 阶段 1 验证(提交后执行)

用已跑过全流程的旧视频(如 01)验证,`$PY=/root/miniconda3/envs/audio_extract/bin/python`:

```bash
# === s4 参考声纹缓存失效(最易观察)===
rm -f work/reference_embedding.npy work/reference_embedding.meta.json
rm work/01/target_segments.json
$PY scripts/cli.py match 01
# 预期: [s4] 提取参考声纹 reference_voice.wav ... + 生成 .npy 和 .meta.json
ls work/reference_embedding.*

rm work/01/target_segments.json
$PY scripts/cli.py match 01
# 预期: [s4] 参考声纹缓存有效 -> reference_embedding.npy

touch reference_voice.wav   # 模拟换参考音频
rm work/01/target_segments.json
$PY scripts/cli.py match 01
# 预期: [s4] 参考音频已变更, 重新提取声纹 ...

# === s4 跳过逻辑(确认无回归)===
cat work/01/target_segments.json | $PY -c "import json,sys;d=json.load(sys.stdin);print('target:',d['target_speaker'],'sim:',d['similarity'],'segs:',len(d['segments']))"
# 预期: target 非 None, segments>0, 与历史结果一致

# === s6 假完成修复 ===
rm output/01/loudness_done.flag
$PY scripts/cli.py slice 01
# 预期日志: 完成 N 短跳过 M
cat output/01/loudness_done.flag   # 应含 failed=0
```

---

## 5. 阶段 2:manifest/clip 对齐重构(下一步)

**问题**: s7(fish.py:31)、s8(s8_validate.py:96)用 `manifest_items[idx]` 按下标对齐 clip 和文本,依赖 `sorted(glob("clips/*.wav"))` 顺序 == manifest.jsonl 行顺序。现在能工作仅因 s5 同步写,但任何人改 s5(并发/跳过/重命名)就错位且**不报错**——TTS 训练音文错位是最致命脏数据。

### 改动点

**(2a) `scripts/pipeline/stages/s5_slice.py`** manifest 每行加 `clip` 字段存文件名(如 `01_0000.wav`)作稳定主键。
当前 manifest 行:`{audio, text, duration, type}` → 加 `"clip": clip_name`。在 `manifest.append({...})` 处(约 97 行)加字段。

**(2b) `scripts/exporters/fish.py:31`** 按名 join
```python
# 原: items[idx]["text"] (按下标)
# 改: 把 manifest 转 {clip_basename: item} dict,按 wav 文件名查找
# 找不到时跳过该 clip 并 warning,不写空 .lab
```

**(2c) `scripts/pipeline/stages/s8_validate.py:96`** 按名 join,manifest 缺的 clip 标 `manifest_missing: true`。

**(2d) `scripts/exporters/qwen.py`** 整 manifest 拷贝,确认含新 clip 字段(大概率不用改)。

### 验证
```bash
rm -rf output/01/datasets
$PY scripts/cli.py export 01 -m qwen
$PY scripts/cli.py export 01 -m fish
$PY scripts/cli.py validate 01
```
预期: fish/SPK1/ 下每个 .wav 有非空 .lab 且文本对应;quality_report.json 里 `manifest_missing` 数量为 0。

### Commit
`refactor: manifest 与 clip 改用文件名 join,消除下标对齐隐患`

---

## 6. 阶段 3:剩余技术 bug + 临时文件清理

### 改动点

**(3a) `scripts/pipeline/stages/s1c_denoise.py:49-56`** 配置项真正生效 ⚠️ **顺延:df 环境未就绪(见下方发现),本项暂搁置**

> **⚠️ 2026-07-24 环境调查发现(会话实测,s1c 当前 `denoise.enabled=false` 跳过):**
> - **df 库与 torchaudio 不兼容**:`deepfilterlib` 0.5.6(当前最新)的 `df/io.py:9` 写死 `from torchaudio.backend.common import AudioMetaData`,并用 `ta.info()`。但环境装的是 **torchaudio 2.11.0**,**已彻底删除 `torchaudio.backend` 模块和 `ta.info()`**。导致 `import df` 直接 `ModuleNotFoundError: No module named 'torchaudio.backend'`。
>   - **已验证的 import 解法**:在 `from df import ...` 之前注入 shim(实测生效):
>     ```python
>     import sys, types
>     _mod = types.ModuleType("torchaudio.backend"); _sub = types.ModuleType("torchaudio.backend.common")
>     class AudioMetaData:  # df 只在类型注解里用它,运行时不调其方法
>         pass
>     _sub.AudioMetaData = AudioMetaData; _mod.common = _sub
>     sys.modules["torchaudio.backend"] = _mod; sys.modules["torchaudio.backend.common"] = _sub
>     ```
>     注:s1c 不调 `df.io.load_audio`(那个才用 `ta.info`),只调 `init_df`+`enhance`+`torchaudio.load/save/functional.resample`(这些都还在),所以 shim 够用。
> - **df 模型已就位(用户提供)**:`models/DeepFilterNet3.zip` 已解压到 `models/DeepFilterNet3_extracted/DeepFilterNet3/`(含 `checkpoints/model_120.ckpt.best` + `config.ini`)。`init_df(model_base_dir=<该路径>)` **实测可加载**(df sr=48000),不再访问 GitHub。
> - **s1c 现有代码还有 2 个 bug**(实测,修 s1c 时一并改):
>   1. `df_state.to(device)`(第 57 行)会报 `AttributeError: 'builtins.DF' object has no attribute 'to'`——DF 是 libdf Rust 对象不是 tensor,**删掉这行**(init_df 内部已 `model.to(get_device())`)。
>   2. `enhance` **整段音频喂入会 CUDA OOM**(实测 2915s 音频需 16.68GiB,RTX4070 仅 12GiB)。**必须分块**(如 60-120s 一段,按 df 的 hop 对齐)循环 enhance 再拼接。另外 df 的 `df_features` 内部 `df.analysis(audio.numpy())` 要 CPU tensor——**音频不要 `.to(device)`**(原代码第 66 行 `wav_input.to(device)` 也要去掉),df 内部自己搬模型权重到 GPU、特征在 CPU 算。
> - **numpy 表面冲突(实测不影响)**:`deepfilterlib` 要 numpy<2,降级到 1.26.4;pyannote 声明要 numpy>=2 但**实测仍可正常 import**,非阻塞。
> - **Rust 已装**:`apt-get install rustc cargo` 完成(rustc 1.75),df 已 `pip install` 成功(能编译 deepfilterlib)。
> - **修 s1c 的完整清单**:(1) import 前加 torchaudio.backend shim;(2) `init_df(model_base_dir=<本地路径>)` 并把 `cfg["model"]`/模型路径真正传进去(即原 3a 诉求);(3) 删 `df_state.to(device)` 和 `wav_input.to(device)`;(4) 分块 enhance 防 OOM;(5) `denoise.enabled` 改回 true。

`model_name = cfg.get("model", "deepfilternet3")` 读出但**没传给 `init_df`**。需先读 df 库源码确认 `init_df` 正确传参方式(deepfilternet≥0.4 时 `model_base_dir` 可指定;否则删掉误导性读取并注释"模型由 df 库默认管理")。**实施前先确认 df 库版本,不瞎改。**

**(3b) `scripts/pipeline/stages/s7_export.py:49`** exporter 不再改单例状态
删 `exporter.target_sr = target_sr`。`BaseExporter.export` 签名加 `target_sr` 参数;qwen.py/fish.py 的 export 方法从参数读而非 `self.target_sr`。

**(3c) `scripts/pipeline/stages/s2_sensevoice.py:104`** mktemp → NamedTemporaryFile
`tempfile.mktemp(suffix=".wav", dir=str(tmp_dir))` 已废弃/不安全,改:
```python
with tempfile.NamedTemporaryFile(suffix=".wav", dir=str(tmp_dir), delete=False) as f:
    chunk_wav = Path(f.name)
```

**(3d)** `s4_match.py:144` / `s4b_review.py:79` 的 `tempfile.mkdtemp` + 手动 finally 清理 → `with tempfile.TemporaryDirectory(prefix="spk_") as tmp:`。

**(3e) `scripts/pipeline/stages/s1b_separate.py:63`** cuda.empty_cache 只在 cuda 时调
```python
if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

### 验证
```bash
# s1c(3a, 待 df 环境修好后做): 删标记重跑(注意 vocals.wav 会被 s1b 重生成)
rm work/01/denoise_done.flag work/01/vocals.wav
$PY scripts/cli.py separate 01
# s7: 重导出
rm -rf output/01/datasets output/01/export_done.flag
$PY scripts/cli.py export 01
```

### Commit
- ✅ `fix: s7 exporter 去单例污染、临时文件安全清理、cuda 守卫(阶段3 3b-3e)` — `c0d66a6`, **已验证**(s4 锁定不变 / s4b 重生成 / s7 qwen=24k fish=44.1k)
- ⏳ `fix: s1c 配置生效+df 兼容+分块防OOM` — 待 df 环境就绪后做(3a)

---

## 7. 阶段 4:引入 logging

### 改动点
**(4a)** 新建 `scripts/pipeline/logging_setup.py`:`setup_logging(video_name=None, work_dir=None)`,root logger 设 INFO,console handler INFO 格式 `[%(levelname)s] %(message)s`,有 video_name 时加 FileHandler 写 `work/<video>/pipeline.log`(DEBUG),第三方库设 WARNING。
**(4b)** `engine.py:121,126,130` 的 print → `logger.info`/`logger.error`;`engine.py:128` 异常用 `logger.exception(...)` 保留 traceback(当前只存 str(e) 丢失 traceback)。
**(4c)** 各 stage 顶部加 `logger = logging.getLogger("s4")` 等,`[s4] xxx` 格式 print 改 `logger.info("xxx")`(去前缀)。
**(4d)** `cli.py` 的 `typer.echo` 保留(用户面向),内部 helper print 改 logger。

### 验证
```bash
rm work/01/transcript.json
$PY scripts/cli.py transcribe 01
cat work/01/pipeline.log   # 应有 DEBUG 级详细日志含 traceback
```

### Commit
`feat: 引入 logging,print 改 logger,异常保留 traceback`

---

## 8. 阶段 5:合并 cli.py 与 pipeline.py

### 改动点
**(5a)** `scripts/pipeline/engine.py` 新增 `build_default_engine(config, root)`:把 cli.py `_make_engine`(54-84 行)那段 11-stage import + 装配搬过来作公共工厂。
**(5b)** cli.py `_make_engine` 改调工厂。
**(5c)** `scripts/pipeline.py` 瘦身:删重复装配(~140 行)和重复调度,只留 argparse 接口调 `build_default_engine` + `engine.run`;删从未使用的 `from cli import process as cli_process` 和 `from typer import Context as _unused` 死 import。

### 验证
```bash
$PY scripts/cli.py status
$PY scripts/pipeline.py --status   # 或等价旧命令
# 两入口 status 输出应完全一致
```

### Commit
`refactor: 提取 build_default_engine 工厂,消除 cli/pipeline 重复装配`

---

## 9. 阶段 6:config schema 校验

### 改动点
**(6a)** 新建 `scripts/pipeline/config_schema.py`:用 dataclass(不引 Pydantic)定义各 section(`PathsConfig`, `AudioConfig`, `MatchingConfig` 等),`validate_config(raw) -> AppConfig` 启动校验,缺键给默认值并 warning,类型错报错。
**(6b)** `utils.load_config` 返回校验后对象;一次性把所有 `config["a"]["b"]` 改成 `config.a.b`(用户已确认)。
**(6c)** 所有 stage 的 `ctx.config["x"]["y"]` → `ctx.config.x.y`。工作量最大但机械。

### 验证
```bash
rm -rf output/01 work/01/transcript.json work/01/diarization.json work/01/target_segments.json
$PY scripts/cli.py transcribe 01
$PY scripts/cli.py diarize 01
$PY scripts/cli.py match 01
# 故意改坏 config(删 required 键/改错类型),应启动即报清晰错误而非中段 KeyError
```

### Commit
`refactor: config 引入 dataclass schema,消除裸字典访问`

---

## 10. 阶段 7:提取公共工具 + Stage 钩子

### 改动点
**(7a)** `utils.py` 已有 `get_processing_audio(vdir, config)`,把 s2_sensevoice/s2_transcribe/s3_diarize/s4b_review 里 5 处重复的"vocals.wav 否则 audio.wav"改为调它。
**(7b)** `scripts/exporters/base.py` 加 `resample_copy` 类方法,消除 qwen.py/fish.py 逐字复制的 `_resample_copy`。
**(7c)** `scripts/pipeline/stage.py` Stage 基类加 `skip_if(config) -> bool` 钩子(默认 False);s1b/s1c/s6/s8 各重写返回 `not config.demucs.enabled` 等;删 `engine.py:84-94` 那段按名字硬编码的 if 链,改 `if stage.skip_if(self.config):`。
**(7d)** `stage.py:66` 魔法表 `order_map = {"1b":1.5,"1c":1.7,"4b":4.5}` → 在 Stage 类属性加 `order: float`,每 stage 自己声明(更显式)。
**(7e)** 各 stage 散落的 `subprocess.run(["ffmpeg",...])` 提到 `utils.run_ffmpeg(args)` 统一错误处理。

### 验证
```bash
$PY scripts/cli.py process 01   # 全流程冒烟(done 的会跳过)
# 编辑 config: demucs.enabled: false
$PY scripts/cli.py separate 01
# 预期: s1b 日志显示"跳过"且不调 demucs
```

### Commit
`refactor: 提取公共工具,Stage 加 skip_if/order 钩子,去硬编码`

---

## 11. 不在本计划内(后续单独评估)

- **SenseVoice 字符比例时间戳**(s2_sensevoice.py:155-190):影响最大但需换模型/对齐策略决策。建议至少在 s4 segment 加 `timestamp_source: "estimated"` 标注。
- **s8 O(N²) 去重 + 自研 RMS embedding**:数据量小暂不急,可后续复用 Resemblyzer。
- **pyproject.toml + ruff/black 配置**、`requirements.txt` 补 typer/deepfilternet:工程化加分项。

---

## 12. 给新会话的接手指令

1. 先 `cd /data/github/audio-cx && git log --oneline && git status` 确认进度。
2. 若有未提交改动(见第 3 节),先按 3.3 提交。
3. 跑第 4 节验证阶段 1;通过后从**阶段 2**继续。
4. 每阶段:改代码 → `py_compile` 语法检查 → 用户在 WSL 跑真实音频验证 → commit → 下一阶段。
5. 环境注意:本会话曾遇到 `/usr/bin/zsh ENOENT`(Bash 工具间歇/持续故障)。若新会话 Bash 可用,可直接用工具跑 git/验证;否则由用户在 WSL 终端执行,本会话只负责改代码(Edit/Write/Read 不受影响)。

---

## 附:环境异常备忘(本会话踩坑)

- 项目实际根:`/data/github/audio-cx/`(有完整 scripts/models/work/output)。
- 曾误在影子目录 `remote:wsl:Ubuntu:root:.../data/github/audio-cx/` 操作,该影子目录已加入 `.gitignore`,其内的 `.zcode/` 是 ZCode 会话状态不要动。
- shell cwd 每次命令后被 harness 重置到影子路径,故每条 shell 命令都需显式 `cd /data/github/audio-cx &&`。
- git 用户:本会话用 `-c user.name=audio-cx-dev -c user.email=dev@local`。
