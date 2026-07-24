"""BaseExporter — 模型导出器抽象基类 + 自动发现。

每个 TTS 模型一个子类,放到 exporters/ 目录即可被自动发现。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from abc import ABC, abstractmethod


@dataclass
class ExportResult:
    """导出结果。"""
    model: str
    count: int
    sample_rate: int
    output_dir: Path


class BaseExporter(ABC):
    """TTS 模型导出器基类。

    子类需要设置:
      - model_name: str    — 注册名 (如 "qwen", "fish")
      - target_sr: int     — 目标采样率 (如 24000, 44100)
      - label: str         — 显示名 (如 "Qwen3-TTS", "Fish-Speech")

    子类需要实现:
      - export(clips_dir, manifest, out_dir, **kwargs) -> ExportResult
    """

    model_name: str = ""
    target_sr: int = 16000
    label: str = ""

    @abstractmethod
    def export(
        self,
        clips_dir: Path,
        manifest: Path,
        out_dir: Path,
        target_sr: int | None = None,
        **kwargs,
    ) -> ExportResult:
        """导出训练集。

        Args:
            clips_dir: s5 切好、s6 响度匹配过的 clips/ 目录 (16kHz)
            manifest: s5 生成的 manifest.jsonl
            out_dir: 输出目录 (如 datasets/qwen/)
            target_sr: 目标采样率(由 s7 按配置传入); None 时用子类类属性 target_sr
            **kwargs: 额外参数 (如 speaker 名)

        Returns:
            ExportResult
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.model_name}, {self.target_sr}Hz)"

    @staticmethod
    def resample_copy(src: Path, dst: Path, target_sr: int) -> None:
        """重采样+拷贝 wav 到目标采样率(单声道 pcm_s16le)。

        公共实现, 消除 qwen/fish 各自复制的 _resample_copy。
        """
        import subprocess
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s16le",
            str(dst),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"重采样失败 {src.name}: {r.stderr[-300:]}")


def discover_exporters() -> dict[str, BaseExporter]:
    """自动发现 exporters/ 下所有 BaseExporter 子类。

    返回 {model_name: exporter_instance} 字典。
    """
    import importlib
    from pathlib import Path

    exporters: dict[str, BaseExporter] = {}
    exporters_dir = Path(__file__).parent

    for py_file in sorted(exporters_dir.glob("*.py")):
        module_name = py_file.stem
        if module_name in ("__init__", "base"):
            continue
        try:
            mod = importlib.import_module(f"exporters.{module_name}")
            for attr_name in dir(mod):
                attr = getattr(mod, attr_name)
                if (isinstance(attr, type) and
                        issubclass(attr, BaseExporter) and
                        attr is not BaseExporter):
                    instance = attr()
                    if instance.model_name:
                        exporters[instance.model_name] = instance
        except ImportError as e:
            print(f"[exporters] 加载 {module_name} 失败: {e}")
    return exporters
