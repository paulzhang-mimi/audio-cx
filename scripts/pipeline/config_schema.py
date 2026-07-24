"""config.yaml 的 dataclass schema + 启动校验。

目标(对应 OPTIMIZATION_PLAN 阶段6):
  - 启动即校验: 缺键给默认值并 warning, 类型错直接报清晰错误(而非中段 KeyError)
  - 消除裸字典访问: 校验后对象支持 config.paths.work_dir 属性式访问(更安全、可补全)
  - 向后兼容: 同时支持 config["paths"]["work_dir"] 字典式访问, 避免一次性改坏旧脚本/未迁移代码

不引 Pydantic, 用标准库 dataclass。

设计: 一个 _DictDataclass 基类提供 __getitem__/get()/__contains__, 子类用 @dataclass 定义字段。
validate_config(raw_dict) -> AppConfig 递归把嵌套 dict 转成对应 dataclass。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from typing import Any, get_args, get_origin, get_type_hints, Union

logger = logging.getLogger("config")


class _DictDataclass:
    """让 dataclass 同时支持属性访问(config.paths)和字典访问(config["paths"])。

    字典访问返回的嵌套 section 也是 _DictDataclass(链式 config["paths"]["work_dir"] 可用)。
    目的: 让旧代码 config["a"]["b"] 不破坏, 同时新代码可逐步迁到 config.a.b。
    """

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __repr__(self) -> str:
        flds = ", ".join(f"{f.name}={getattr(self, f.name)!r}" for f in fields(self))
        return f"{type(self).__name__}({flds})"


# ---- 各 section 的 dataclass(字段=默认值, 与 config.yaml 对齐) ----

@dataclass
class PathsConfig(_DictDataclass):
    videos_dir: str = "input"
    video_extensions: list = field(default_factory=lambda: [".mp4", ".mkv", ".mov", ".avi"])
    audio_extensions: list = field(default_factory=lambda: [".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"])
    reference_voice: str = "reference_voice.wav"
    work_dir: str = "work"
    output_dir: str = "output"
    models_dir: str = "models"
    diarization_config: str = "models/pyannote/speaker-diarization-community-1/config.yaml"
    whisper_model: str = "models/faster-whisper-large-v3"


@dataclass
class AudioConfig(_DictDataclass):
    sample_rate: int = 16000
    channels: int = 1


@dataclass
class DenoiseConfig(_DictDataclass):
    enabled: bool = True
    model: str = "deepfilternet3"
    device: str = "cuda"


@dataclass
class DemucsConfig(_DictDataclass):
    enabled: bool = True
    shifts: int = 1
    overlap: float = 0.25


@dataclass
class AsrConfig(_DictDataclass):
    engine: str = "sensevoice"
    language: str = "zh"
    device: str = "cuda"
    compute_type: str = "float16"
    sensevoice_local: str = "funasr/hub/models/iic/SenseVoiceSmall"
    sensevoice_model: str = "iic/SenseVoiceSmall"
    hotword_zh: str = ""


@dataclass
class DiarizationConfig(_DictDataclass):
    device: str = "cuda"
    min_speakers: Any = None   # null
    max_speakers: Any = None


@dataclass
class MatchingConfig(_DictDataclass):
    min_similarity: float = 0.7
    min_target_duration_ratio: float = 0.05
    ref_segment_seconds: int = 5
    top_n_speaker_segments: int = 5
    merge_adjacent: bool = True
    merge_max_gap: float = 0.5
    merge_max_duration: float = 15.0


@dataclass
class OutputConfig(_DictDataclass):
    mode: str = "tts"
    source: str = "vocals"
    min_duration: float = 0.3
    max_duration: float = 30.0
    trim_silence: bool = True
    nonverbal_tag: str = "[non-verbal]"


@dataclass
class ReviewConfig(_DictDataclass):
    required: bool = True
    format: str = "wav_csv"


@dataclass
class LoudnessConfig(_DictDataclass):
    enabled: bool = True
    target_lufs: float = -18.0


@dataclass
class ExportConfig(_DictDataclass):
    models: list = field(default_factory=lambda: ["qwen", "fish"])
    fish_speaker: str = "SPK1"
    sample_rates: dict = field(default_factory=lambda: {"qwen": 24000, "fish": 44100})
    concat_cross_videos: bool = False


@dataclass
class ValidateConfig(_DictDataclass):
    enabled: bool = True
    silence_threshold_rms: float = 0.02
    text_rate_min: int = 2
    text_rate_max: int = 30
    clipping_threshold_db: float = -1.0
    duplicate_similarity: float = 0.95


@dataclass
class AppConfig(_DictDataclass):
    """顶层配置。各 section 既是属性也是 dataclass(支持 . 和 [] 访问)。"""
    paths: PathsConfig = field(default_factory=PathsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    denoise: DenoiseConfig = field(default_factory=DenoiseConfig)
    demucs: DemucsConfig = field(default_factory=DemucsConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    loudness: LoudnessConfig = field(default_factory=LoudnessConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    validate: ValidateConfig = field(default_factory=ValidateConfig)


# section 名 -> dataclass 类型
_SECTION_TYPES = {
    "paths": PathsConfig, "audio": AudioConfig, "denoise": DenoiseConfig,
    "demucs": DemucsConfig, "asr": AsrConfig, "diarization": DiarizationConfig,
    "matching": MatchingConfig, "output": OutputConfig, "review": ReviewConfig,
    "loudness": LoudnessConfig, "export": ExportConfig, "validate": ValidateConfig,
}


def _coerce(value: Any, annotation: Any, path: str) -> Any:
    """把 yaml 读出的值按 dataclass 字段类型做轻量强转; 类型明显不符则报错。

    策略: bool/数字做安全转换, list/dict 要求类型匹配, None 在字段允许 None 时放行。
    """
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin is Union:  # Optional[X] 等
        annotation = next(t for t in get_args(annotation) if t is not type(None))
        origin = get_origin(annotation)
    try:
        if annotation is bool:
            return bool(value)
        if annotation is int:
            if isinstance(value, bool):
                raise TypeError("bool 传给了 int 字段")
            return int(value)
        if annotation is float:
            return float(value)
        if annotation is str:
            if not isinstance(value, str):
                raise TypeError(f"期望 str, 得到 {type(value).__name__}")
            return value
        if annotation is list:
            if not isinstance(value, list):
                raise TypeError(f"期望 list, 得到 {type(value).__name__}")
            return value
        if annotation is dict:
            if not isinstance(value, dict):
                raise TypeError(f"期望 dict, 得到 {type(value).__name__}")
            return value
        return value  # Any 或未知类型: 原样
    except (TypeError, ValueError) as e:
        raise ValueError(f"config.{path}: 值 {value!r} 无法转为 {annotation}: {e}")


def validate_config(raw: dict) -> AppConfig:
    """把 raw dict 校验+转成 AppConfig。缺键补默认并 warning, 类型错抛 ValueError。

    未知的顶层 key 保留为 AppConfig 的动态属性(不丢用户自定义配置)。
    """
    if not isinstance(raw, dict):
        raise ValueError(f"config 顶层必须是 dict, 得到 {type(raw).__name__}")

    cfg = AppConfig()
    for section_name, section_cls in _SECTION_TYPES.items():
        raw_section = raw.get(section_name, {})
        if raw_section is None:
            raw_section = {}
        if not isinstance(raw_section, dict):
            raise ValueError(
                f"config.{section_name}: 应为 dict/section, 得到 {type(raw_section).__name__}")
        # 用 get_type_hints 解析真实类型(from __future__ annotations 下 f.type 是字符串)
        hints = get_type_hints(section_cls)
        kwargs = {}
        for f in fields(section_cls):
            if f.name in raw_section:
                kwargs[f.name] = _coerce(raw_section[f.name], hints.get(f.name, Any),
                                         f"{section_name}.{f.name}")
            else:
                logger.warning("config.%s.%s 缺失, 用默认值 %r", section_name, f.name,
                               getattr(section_cls(), f.name))
        # 用户在 yaml 里多写的字段: 保留(挂到 dataclass 实例上, 不丢)
        for extra_key, extra_val in raw_section.items():
            if extra_key not in {f.name for f in fields(section_cls)}:
                kwargs[extra_key] = extra_val
        setattr(cfg, section_name, section_cls(**kwargs))

    # 未知顶层 section: 原样保留(dict), 不校验(向后兼容用户自定义段)
    for top_key, top_val in raw.items():
        if top_key not in _SECTION_TYPES and not hasattr(cfg, top_key):
            object.__setattr__(cfg, top_key, top_val)

    return cfg
