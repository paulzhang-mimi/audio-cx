"""阶段 s1c: DeepFilterNet 去噪/去混响。

基于 DeepFilterNet (deepfilternet 包) 对去伴奏后的人声做进一步清洗:
  - 去除环境噪声(低频嗡声、白噪声、街道噪声等)
  - 去除残余混响(房间回声)

输入: work/<video>/vocals.wav (Demucs 去伴奏后的人声)
输出: work/<video>/vocals.wav (原地覆盖,或可选输出到 cleaned.wav)

模型: DeepFilterNet3 (deepfilternet>=0.16)
推理: GPU (CUDA) 或 CPU
配置: config.yaml denoise 段
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torchaudio

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s1c")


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

        # 尝试加载 DeepFilterNet
        try:
            from df import enhance, init_df
        except ImportError:
            return StageResult(
                ok=False,
                message="deepfilternet 未安装, 请运行: pip install deepfilternet",
            )

        model_name = cfg.get("model", "deepfilternet3")
        logger.info(f"加载 {model_name} ({device}) ...")
        df_model, df_state, _ = init_df(
            model_base_dir=None,  # 用默认路径
            post_filter=False,     # DeepFilterNet3 自带后置滤波
            log_level="WARNING",
            log_file=None,
        )
        df_state = df_state.to(device)

        # 读 vocals.wav
        vocals_path = ctx.vdir / "vocals.wav"
        wav, sr = torchaudio.load(str(vocals_path))
        # DeepFilterNet 期望 (batch, time) 或 (batch, channels, time)
        # df.enhance 接受 (batch, time) 单声道
        if wav.shape[0] == 2:
            wav = wav.mean(dim=0, keepdim=True)  # stereo -> mono
        wav_input = wav.squeeze(0).to(device)  # (time,)

        # 重采样到 DeepFilterNet 的采样率(通常是 48kHz)
        target_sr = df_state.sr() if hasattr(df_state, 'sr') else 48000
        if sr != target_sr:
            wav_input = torchaudio.functional.resample(
                wav_input.unsqueeze(0), sr, target_sr).squeeze(0)

        logger.info(f"去噪中 ({len(wav_input) / target_sr:.1f}s, {device}) ...")
        with torch.no_grad():
            enhanced = enhance(df_model, df_state, wav_input.unsqueeze(0))

        # enhanced: (batch, time)
        output = enhanced.squeeze(0).cpu()

        # 重采样回目标采样率
        if target_sr != ctx.config["audio"]["sample_rate"]:
            output = torchaudio.functional.resample(
                output.unsqueeze(0), target_sr,
                ctx.config["audio"]["sample_rate"]).squeeze(0)

        # 原地覆盖 vocals.wav(后续阶段自动受益)
        out_path = ctx.vdir / "vocals.wav"
        torchaudio.save(str(out_path), output.unsqueeze(0), ctx.config["audio"]["sample_rate"])

        # 写标记文件
        (ctx.vdir / "denoise_done.flag").write_text(f"model={model_name} device={device}")

        # 清理 GPU
        torch.cuda.empty_cache()

        return StageResult(
            ok=True,
            artifacts=[out_path, ctx.vdir / "denoise_done.flag"],
            message=f"完成 ({model_name}, {device})",
        )
