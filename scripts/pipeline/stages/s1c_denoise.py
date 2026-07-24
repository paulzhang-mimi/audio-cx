"""阶段 s1c: DeepFilterNet 去噪/去混响。

基于 DeepFilterNet (deepfilternet 包) 对去伴奏后的人声做进一步清洗:
  - 去除环境噪声(低频嗡声、白噪声、街道噪声等)
  - 去除残余混响(房间回声)

输入: work/<video>/vocals.wav (Demucs 去伴奏后的人声)
输出: work/<video>/vocals.wav (原地覆盖)

模型: DeepFilterNet3 (deepfilternet>=0.16)
推理: GPU (CUDA) 或 CPU

环境兼容(2026-07-24 实测):
  deepfilterlib 0.5.6 写死 `from torchaudio.backend.common import AudioMetaData` 并用 ta.info(),
  但 torchaudio 2.11 已删除 torchaudio.backend 模块。本 stage 在 import df 前注入 shim 解决。
  本 stage 不调 df.io.load_audio(那个才用 ta.info), 只用 init_df/enhance + torchaudio.load/save/resample。
  df 模型是无状态的(无 reset_h0), enhance 整段会 CUDA OOM → 分块(60s)+交叉淡入淡出处理。
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torchaudio

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s1c")

# df 模型默认本地路径(相对项目根); init_df 用 model_base_dir=该目录 避免回 GitHub 下载。
# 与 config.denoise.model 配合: model="deepfilternet3" -> 这里映射到本地解压目录。
_DEFAULT_DF_MODEL_DIR = "models/DeepFilterNet3_extracted/DeepFilterNet3"


def _apply_torchaudio_backend_shim() -> None:
    """注入 torchaudio.backend.common.AudioMetaData shim, 让 df 能 import。

    torchaudio 2.11 删除了 torchaudio.backend, 而 deepfilterlib 0.5.6 的 df/io.py:9 写死
    `from torchaudio.backend.common import AudioMetaData`。本 stage 只在类型注解里用到它,
    运行时不调其方法, 故空类 shim 足够。必须在 `from df import ...` 之前调用。
    幂等: 已注入则跳过。
    """
    import sys
    import types
    if "torchaudio.backend.common" in sys.modules:
        return
    mod = types.ModuleType("torchaudio.backend")
    sub = types.ModuleType("torchaudio.backend.common")

    class AudioMetaData:
        """df.io 仅在类型注解中引用; 运行时不实例化/不调方法, 故空实现即可。"""
        pass

    sub.AudioMetaData = AudioMetaData
    mod.common = sub
    sys.modules["torchaudio.backend"] = mod
    sys.modules["torchaudio.backend.common"] = sub


def _resolve_model_dir(ctx: PipelineContext) -> str | None:
    """从 config.denoise.model 解析本地模型目录路径。

    config.denoise.model 形如 "deepfilternet3"; 本地解压目录见 _DEFAULT_DF_MODEL_DIR。
    返回绝对路径字符串; 找不到返回 None(回退让 df 用默认=可能联网, 会失败)。
    """
    cfg = ctx.config.get("denoise", {})
    name = str(cfg.get("model", "deepfilternet3"))
    # 优先: 项目根下的默认解压目录
    cand = ctx.root / _DEFAULT_DF_MODEL_DIR
    if (cand / "config.ini").exists():
        return str(cand)
    # 兼容: 用户可能把 model 直接配成本地路径
    direct = ctx.root / name
    if (direct / "config.ini").exists():
        return str(direct)
    logger.warning("未找到本地 DeepFilterNet 模型目录(期望 %s), df 可能尝试联网下载(国内会失败)",
                   cand)
    return None


def _enhance_chunked(
    df_model, df_state, audio: torch.Tensor,
    df_sr: int, chunk_seconds: int = 60, overlap_seconds: float = 1.0,
) -> torch.Tensor:
    """分块 enhance 防 CUDA OOM, 块间交叉淡入淡出消除接缝。

    df 模型无状态(DeepFilterNet3 无 reset_h0), 各块独立去噪, 故分块不影响质量。
    audio: [T] 一维 CPU tensor(df 内部自己做 df.analysis(audio.numpy()), 必须 CPU)。
    返回: [T] CPU tensor。
    """
    from df import enhance

    total = audio.shape[-1]
    cs = chunk_seconds * df_sr
    ov = int(overlap_seconds * df_sr)
    out = torch.zeros(total, dtype=audio.dtype)
    fade = torch.linspace(0.0, 1.0, ov, dtype=audio.dtype)

    pos = 0
    n_chunks = 0
    with torch.no_grad():
        while pos < total:
            end = min(pos + cs, total)
            chunk = audio[pos:end].unsqueeze(0)           # [1, T_chunk]
            enh = enhance(df_model, df_state, chunk).squeeze(0)  # [T_chunk]
            if pos == 0:
                out[pos:end] = enh
            else:
                ov_actual = min(ov, len(enh), end - pos)
                if ov_actual > 0:
                    f = fade[:ov_actual].to(enh.dtype)
                    out[pos:pos + ov_actual] = (
                        (1 - f) * out[pos:pos + ov_actual] + f * enh[:ov_actual])
                    out[pos + ov_actual:end] = enh[ov_actual:]
                else:
                    out[pos:end] = enh
            pos += cs - ov
            n_chunks += 1
    return out, n_chunks


class S1cDenoise(Stage):
    name = "s1c"
    order: float = 1.7
    description = "DeepFilterNet 去噪去混响"
    produces = ["vocals.wav"]  # 原地覆盖,不新生成文件(检查声音改善)
    requires = ["vocals.wav"]  # 依赖 s1b 的产物

    def skip_if(self, ctx: PipelineContext) -> bool:
        # denoise.enabled=false 时跳过(当前 df 环境问题临时关闭, 见 OPTIMIZATION_PLAN §6)
        return not ctx.config.get("denoise", {}).get("enabled", True)

    def is_done(self, ctx: PipelineContext) -> bool:
        """去噪后无法用文件存在性判断是否完成,用 denoise_done.flag 标记。"""
        return (ctx.vdir / "denoise_done.flag").exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        cfg = ctx.config.get("denoise", {})
        device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        # 1) torchaudio.backend shim(torchaudio 2.11 删了该模块, df 0.5.6 依赖)
        _apply_torchaudio_backend_shim()
        try:
            from df import init_df
        except ImportError:
            return StageResult(
                ok=False,
                message="deepfilternet 未安装, 请运行: pip install deepfilternet",
            )

        # 2) 用本地模型目录(init_df 的 model_base_dir), 不走 GitHub 下载
        model_dir = _resolve_model_dir(ctx)
        model_name = cfg.get("model", "deepfilternet3")
        logger.info(f"加载 {model_name} ({device}, 本地: {model_dir}) ...")
        df_model, df_state, _ = init_df(
            model_base_dir=model_dir,   # None 时 df 会尝试联网下载(国内失败)
            post_filter=False,           # DeepFilterNet3 自带后置滤波
            log_level="WARNING",
            log_file=None,
        )
        # 注: 不要调 df_state.to(device) —— DF 是 libdf Rust 对象不是 tensor;
        #     init_df 内部已 model.to(get_device()), 音频特征在 CPU 算。

        df_sr = df_state.sr()  # 通常 48000

        # 3) 读 vocals.wav(保持 CPU; df.analysis 内部要 .numpy())
        vocals_path = ctx.vdir / "vocals.wav"
        wav, sr = torchaudio.load(str(vocals_path))
        if wav.shape[0] == 2:
            wav = wav.mean(dim=0, keepdim=True)  # stereo -> mono
        wav_input = wav.squeeze(0)               # [T], CPU

        # 4) 重采样到 df 采样率(通常 48kHz)
        if sr != df_sr:
            wav_input = torchaudio.functional.resample(
                wav_input.unsqueeze(0), sr, df_sr).squeeze(0)

        # 5) 分块 enhance(整段会 CUDA OOM; 模型无状态可安全分块)
        logger.info(f"去噪中 ({len(wav_input)/df_sr:.1f}s @ {df_sr}Hz, {device}) ...")
        output, n_chunks = _enhance_chunked(df_model, df_state, wav_input, df_sr)

        # 6) 重采样回流水线采样率(16kHz)并原地覆盖 vocals.wav
        target_sr = ctx.config["audio"]["sample_rate"]
        if df_sr != target_sr:
            output = torchaudio.functional.resample(
                output.unsqueeze(0), df_sr, target_sr).squeeze(0)
        out_path = ctx.vdir / "vocals.wav"
        torchaudio.save(str(out_path), output.unsqueeze(0), target_sr)

        # 7) 写标记 + 清理 GPU
        (ctx.vdir / "denoise_done.flag").write_text(
            f"model={model_name} device={device} chunks={n_chunks}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return StageResult(
            ok=True, artifacts=[out_path, ctx.vdir / "denoise_done.flag"],
            message=f"完成 ({model_name}, {device}, {n_chunks}块)",
        )
