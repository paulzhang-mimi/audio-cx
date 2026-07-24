"""统一 logging 配置。

调用 setup_logging(video_name, work_dir) 后:
  - root logger 设 INFO,控制台打印 `[INFO] xxx`(格式 `[%(levelname)s] %(message)s`)
  - 有 video_name 时额外写 `work/<video>/pipeline.log`(DEBUG 级,含完整 traceback)
  - 第三方库(funasr/pyannote/torch 等)压到 WARNING,避免刷屏
  - 幂等:重复调用不重复加 handler

设计取舍: 用标准库 logging 而非 loguru/structlog,零依赖。
各 stage 用 `logging.getLogger("s4")` 等,logger 名就是阶段名,日志天然带阶段归属。
"""

from __future__ import annotations

import logging
from pathlib import Path

_CONSOLE_FMT = "[%(levelname)s] %(name)s: %(message)s"
_FILE_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
# 第三方库刷屏的压到 WARNING(它们自己爱打 INFO/DEBUG)
_NOISY_LOGGERS = (
    "funasr", "modelscope", "modelscope_hub", "pyannote", "pyannote.audio",
    "torchaudio", "torch", "demucs", "df", "urllib3", "filelock",
    "matplotlib", "PIL", "h5py", "numba",
)

_configured = False


def setup_logging(video_name: str | None = None, work_dir: Path | None = None) -> None:
    """配置全局 logging。幂等。

    Args:
        video_name: 视频名(如 "01"); 给定时额外写 work/<video>/pipeline.log(DEBUG)
        work_dir: work/ 目录路径; 与 video_name 一起决定日志文件位置。
                  若 video_name 给出但 work_dir 缺,用默认 "work"。
    """
    global _configured
    root = logging.getLogger()

    if not _configured:
        root.setLevel(logging.DEBUG)  # root 设最低,由各 handler 各自过滤
        # 控制台: INFO
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter(_CONSOLE_FMT))
        root.addHandler(ch)
        _configured = True

    # 文件 handler(每次调用按当前 video 重新挂;幂等检查避免同一文件重复挂)
    if video_name:
        wd = work_dir if work_dir is not None else Path("work")
        log_path = wd / video_name / "pipeline.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # 避免重复挂同一文件
            already = any(
                getattr(h, "baseFilename", None) == str(log_path.resolve())
                for h in root.handlers
            )
            if not already:
                fh = logging.FileHandler(log_path, encoding="utf-8")
                fh.setLevel(logging.DEBUG)  # 文件记 DEBUG(含 traceback/细节)
                fh.setFormatter(logging.Formatter(_FILE_FMT))
                root.addHandler(fh)
        except OSError:
            # 日志目录不可写等情况:不阻断主流程,仅控制台告警
            root.warning("无法写流水线日志文件 %s,仅控制台输出", log_path)

    # 第三方库压到 WARNING
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
