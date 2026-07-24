"""Stage 基类 — 每个流水线阶段的标准接口。

所有阶段继承 Stage，实现 run() 方法。
is_done() 默认检查 produces 列表里的文件是否都存在。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.engine import PipelineContext


@dataclass
class StageResult:
    """阶段执行结果。"""
    ok: bool
    artifacts: list[Path] = field(default_factory=list)
    message: str = ""
    # 用于表示需要人工介入(非错误,正常阻塞)
    needs_review: bool = False


class Stage:
    """流水线阶段基类。

    子类需要:
      - 设置类属性 name, description, produces, requires
      - 实现 run(ctx) 方法
    """

    # 阶段标识 (如 "s1", "s1b", "s1c", "s2", ...)
    name: str = ""
    # 人类可读描述
    description: str = ""
    # 产物文件名列表 (相对于 vdir 的名字, 如 ["audio.wav"], ["vocals.wav"])
    produces: list[str] = []
    # 前置产物文件名列表 (用于 check_prerequisites)
    requires: list[str] = []

    def run(self, ctx: PipelineContext) -> StageResult:
        """执行本阶段。子类必须实现。"""
        raise NotImplementedError(f"{self.name}: run() 未实现")

    def is_done(self, ctx: PipelineContext) -> bool:
        """检查本阶段是否已完成(produces 文件都存在)。"""
        if not self.produces:
            return False
        return all((ctx.vdir / p).exists() for p in self.produces)

    def check_prerequisites(self, ctx: PipelineContext) -> list[str]:
        """检查 requires 文件是否都存在。返回缺失列表。"""
        if not self.requires:
            return []
        return [p for p in self.requires if not (ctx.vdir / p).exists()]

    # 用于排序和比较
    @property
    def stage_number(self) -> float:
        """解析阶段号用于排序。s1=1, s1b=1.5, s1c=1.7, s2=2, ..."""
        n = self.name.lstrip("s")
        # s1b → 1.5, s1c → 1.7 (在 s1b 之后)
        order_map = {"1b": 1.5, "1c": 1.7, "4b": 4.5}
        if n in order_map:
            return order_map[n]
        return float(n)

    def __repr__(self) -> str:
        return f"Stage({self.name})"
