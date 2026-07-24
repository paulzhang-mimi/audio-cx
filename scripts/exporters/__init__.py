"""TTS 训练集导出器 — 插件式架构。

新增模型只需:
  1. 创建 exporters/<model>.py, 继承 BaseExporter
  2. 放到这个目录下
  3. config.yaml 的 export.models 列表中加入模型名
"""

from exporters.base import BaseExporter, ExportResult, discover_exporters

__all__ = ["BaseExporter", "ExportResult", "discover_exporters"]
