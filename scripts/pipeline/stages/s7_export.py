"""阶段 s7: 导出训练集(多模型格式 + 重采样)。

输入: output/<video>/clips/*.wav + manifest.jsonl
输出: output/<video>/datasets/{qwen,fish,...}/
"""

from __future__ import annotations

import logging
from pathlib import Path

from pipeline.stage import Stage, StageResult
from pipeline.engine import PipelineContext

logger = logging.getLogger("s7")


class S7Export(Stage):
    name = "s7"
    order: float = 7.0
    description = "导出训练集"
    produces = []  # 动态: export_done.flag 在 out_dir
    requires = []

    def is_done(self, ctx: PipelineContext) -> bool:
        return (ctx.out_dir / "export_done.flag").exists()

    def run(self, ctx: PipelineContext) -> StageResult:
        from exporters.base import discover_exporters
        import json

        clips_dir = ctx.out_dir / "clips"
        manifest = ctx.out_dir / "manifest.jsonl"
        if not clips_dir.exists() or not manifest.exists():
            return StageResult(ok=False, message="无 clips/ 或 manifest.jsonl")

        exporter_models = ctx.config.get("export", {}).get("models", ["qwen"])
        sample_rates = ctx.config.get("export", {}).get("sample_rates", {})
        datasets_dir = ctx.out_dir / "datasets"

        # 自动发现导出器
        all_exporters = discover_exporters()

        results = {}
        for model_name in exporter_models:
            exporter = all_exporters.get(model_name)
            if exporter is None:
                logger.warning(f"未知模型格式: {model_name},跳过")
                continue

            # 使用 config 中的 sample_rate 覆盖默认值(作参数传入, 不再改导出器单例属性)
            target_sr = sample_rates.get(model_name, exporter.target_sr)

            out_dir = datasets_dir / model_name
            if out_dir.exists() and not (ctx.force_stage is not None and ctx.force_stage <= 7):
                # 已有产物,继续
                pass

            kwargs = {"target_sr": target_sr}
            if model_name == "fish":
                kwargs["speaker"] = ctx.config.get("export", {}).get("fish_speaker", "SPK1")

            logger.info(f"{ctx.video_name}: 导出 {exporter.label} ({target_sr}Hz) ...")
            er = exporter.export(clips_dir, manifest, out_dir, **kwargs)
            results[model_name] = er.count
            logger.info(f"{model_name}: {er.count} 个样本 ({target_sr}Hz) -> datasets/{model_name}/")

        flag_path = ctx.out_dir / "export_done.flag"
        flag_path.write_text(
            f"models={','.join(exporter_models)} " +
            " ".join(f"{k}={v}" for k, v in results.items()))
        return StageResult(
            ok=True, artifacts=[flag_path],
            message=f"导出 {', '.join(f'{k}={v}' for k, v in results.items())}",
        )
